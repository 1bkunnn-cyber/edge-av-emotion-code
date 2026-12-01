"""NPU convolutional tokens + AP bidirectional cross attention, trained jointly."""
import torch
from torch import nn
from upstream.models.efficientface import LocalFeatureExtractor


def block(ci: int, co: int, stride: int = 2) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(ci, co, 3, stride, 1, bias=False),
                         nn.BatchNorm2d(co), nn.ReLU())


class Encoders(nn.Module):
    """Fixed one-window/one-frame NPU interface; no attention operators here."""
    def __init__(self, variant: str = 'tiny'):
        super().__init__()
        self.audio = nn.Sequential(block(1, 16), block(16, 32),
                                   nn.Conv2d(32, 64, 1), nn.ReLU(),
                                   nn.AvgPool2d((3, 4), stride=(1, 4)))
        self.face = nn.Sequential(block(3, 32), block(32, 64), block(64, 96),
                                  block(96, 128), nn.Conv2d(128, 64, 1), nn.ReLU(),
                                  nn.AvgPool2d(4))
        if variant in ('efficient', 'efficient112'):
            self.face = EfficientFrame(112 if variant == 'efficient112' else 224)
        elif variant != 'tiny':
            raise ValueError('Unknown encoder variant')

    def forward(self, audio: torch.Tensor, face: torch.Tensor) -> tuple:
        return self.audio(audio), self.face(face)


class ScaledLocalFeatureExtractor(LocalFeatureExtractor):
    """Keep original branch parameter names while scaling fixed spatial patches."""
    def __init__(self, patch_side: int):
        super().__init__(29, 116, 1)
        self.patch_side = patch_side

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.patch_side
        patches = [x[:, :, :s, :s], x[:, :, s:2*s, :s],
                   x[:, :, :s, s:2*s], x[:, :, s:2*s, s:2*s]]
        outputs = []
        for branch, patch in enumerate(patches, 1):
            value = self.relu(getattr(self, f'bn{branch}_1')(getattr(self, f'conv{branch}_1')(patch)))
            value = self.relu(getattr(self, f'bn{branch}_2')(getattr(self, f'conv{branch}_2')(value)))
            outputs.append(value)
        return torch.cat([torch.cat(outputs[:2], dim=2), torch.cat(outputs[2:], dim=2)], dim=3)


class EfficientFrame(nn.Module):
    """Pretrained author frame backbone without the unsupported modulator.

    Stage/local branches are retained and fine-tuned; the teacher stays intact.
    """
    def __init__(self, frame_size: int = 224):
        super().__init__()
        if frame_size not in (112, 224):
            raise ValueError('EfficientFrame requires112 or224 pixels')
        self.frame_size = frame_size
        from upstream.models.efficientface import LocalFeatureExtractor, InvertedResidual
        self.conv1 = nn.Sequential(nn.Conv2d(3,29,3,2,1,bias=False),nn.BatchNorm2d(29),nn.ReLU())
        self.maxpool = nn.MaxPool2d(3,2,1)
        ci=29
        for name,count,co in [('stage2',4,116),('stage3',8,232),('stage4',4,464)]:
            layers=[InvertedResidual(ci,co,2)]
            layers.extend(InvertedResidual(co,co,1) for _ in range(count-1))
            setattr(self,name,nn.Sequential(*layers)); ci=co
        self.local = LocalFeatureExtractor(29,116,1) if frame_size == 224 else ScaledLocalFeatureExtractor(14)
        self.conv5 = nn.Sequential(nn.Conv2d(464,1024,1,bias=False),nn.BatchNorm2d(1024),nn.ReLU())
        self.projection = nn.Sequential(nn.Conv2d(1024,64,1),nn.ReLU(),nn.AvgPool2d(7 if frame_size == 224 else 4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 3 or tuple(x.shape[-2:]) != (self.frame_size, self.frame_size):
            raise ValueError('Visual input does not match the configured BGR frame size')
        x=self.maxpool(self.conv1(x))
        x=self.stage2(x)+self.local(x)
        return self.projection(self.conv5(self.stage4(self.stage3(x))))


class CrossAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.audio_position = nn.Parameter(torch.zeros(10, 64))
        self.video_position = nn.Parameter(torch.zeros(3, 64))
        nn.init.normal_(self.audio_position, std=.02)
        nn.init.normal_(self.video_position, std=.02)
        self.aq, self.ak, self.av = nn.Linear(64, 32), nn.Linear(64, 32), nn.Linear(64, 32)
        self.vq, self.vk, self.vv = nn.Linear(64, 32), nn.Linear(64, 32), nn.Linear(64, 32)
        self.classifier = nn.Sequential(nn.Linear(192, 64), nn.ReLU(), nn.Linear(64, 8))

    def forward(self, a: torch.Tensor, v: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        if valid.ndim != 2 or valid.shape[1] != 2 or not torch.all((valid == 0) | (valid == 1)):
            raise ValueError('valid must be binary [batch, audio/video]')
        if torch.any(valid.sum(1) == 0):
            raise ValueError('No valid modality: refuse a score')
        ma, mv = valid[:, 0:1, None], valid[:, 1:2, None]
        a = (a + self.audio_position) * ma
        v = (v + self.video_position) * mv
        av = ((self.aq(a) @ self.vk(v).transpose(1, 2)) / (32 ** .5)).softmax(-1) @ self.vv(v)
        va = ((self.vq(v) @ self.ak(a).transpose(1, 2)) / (32 ** .5)).softmax(-1) @ self.av(a)
        both = (ma * mv).squeeze(-1)
        x = torch.cat([a.mean(1), v.mean(1), av.mean(1) * both, va.mean(1) * both], 1)
        return self.classifier(x)


class EdgeStudent(nn.Module):
    def __init__(self, variant: str = 'tiny'):
        super().__init__()
        self.encoders = Encoders(variant)
        self.fusion = CrossAttention()

    def features(self, audio: torch.Tensor, faces: torch.Tensor) -> tuple:
        n, t = faces.shape[:2]
        a = self.encoders.audio(audio).squeeze(2).transpose(1, 2)
        v = self.encoders.face(faces.reshape(n*t, 3, faces.shape[-2], faces.shape[-1])).reshape(n, t, 64)
        return a, v

    def forward(self, audio: torch.Tensor, faces: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return self.fusion(*self.features(audio, faces), valid)
