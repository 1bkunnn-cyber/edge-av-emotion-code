# Third-party notices

`upstream/models/efficientface.py` is the EfficientFace implementation distributed
with Kateryna Chumachenko's multimodal emotion recognition code:
https://github.com/katerynaCh/multimodal-emotion-recognition . Its original MIT
license is preserved verbatim in `upstream/LICENSE`. The file itself records
its derivation from https://github.com/zengqunzhao/EfficientFace . Original
attribution is retained. No pretrained weights are redistributed.

The original EfficientFace MIT license (Copyright 2021 Zengqun (Zeke) Zhao)
is also preserved in `upstream/LICENSE.EfficientFace`, retrieved from
https://raw.githubusercontent.com/zengqunzhao/EfficientFace/master/LICENSE .
The portable audio frontend and deterministic filter/window/DCT tables come from
this project's archived deployment source. These tables are mathematical
constants, not trained parameters or sensor data. `edge/audio_tables.py`
regenerates them with Librosa, NumPy and SciPy; their licenses apply to those
dependencies.

OGM-GE and PMR are implementations adapted to this project's small encoders,
not reproductions of the authors' full networks or published results:

- OGM-GE: https://openaccess.thecvf.com/content/CVPR2022/html/Peng_Balanced_Multimodal_Learning_via_On-the-Fly_Gradient_Modulation_CVPR_2022_paper.html
- PMR: https://openaccess.thecvf.com/content/CVPR2023/html/Fan_PMR_Prototypical_Modal_Rebalance_for_Multimodal_Learning_CVPR_2023_paper.html

PyTorch, NumPy, SciPy, scikit-learn, pandas and Matplotlib are installed as
dependencies under their respective licenses. Vendor tools are not included.
No datasets, trained weights, paper files, reviews or firmware binaries are
part of this source release. Dataset licenses are separate from code licensing.
