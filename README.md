# Edge AV Emotion — source code

视听情绪识别的模型、训练、融合、量化和评测源码。仓库只发布代码、测试、依赖和运行说明；不含论文、LaTeX、审稿材料、数据、预测结果、权重或固件二进制。

完整运行顺序、外部输入、Stage7/8/9 命令和验证范围见 [REPRODUCING.md](REPRODUCING.md)。新增实际 ONNX 删分支、独立音频抽图、厂商逐位比较、传感器缓存制作和训练后的真实 Csim 评测入口。

## 快速运行（不需要真实数据或厂商 SDK）

建议 Python 3.11，支持 Linux/Windows。使用独立虚拟环境：

```sh
git clone https://github.com/1bkunnn-cyber/edge-av-emotion-code.git
cd edge-av-emotion-code
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/check_source.py
```

此入口执行：INT8 Add 的 65,536 对输入穷举；原有 PyTorch 回归测试；实际 Efficient112 视觉编码器、32/64 通道音频编码器和 StatsBlend 的前向与反向传播。输入由固定随机种子在内存生成，不下载或保存数据。成功时最后输出 `SOURCE CHECKS PASSED`。

这验证源码逻辑和梯度通路可运行；不产生或复现真实数据集准确率、厂商 QAT 或物理板延迟。GitHub Actions 执行同一 CPU 检查。

## 源码位置

| 路径 | 内容 |
| --- | --- |
| `edge/model.py` | NPU 友好卷积编码器、双向注意力及学生网络 |
| `improve/supervised.py` | 传感器缓存接口、可训练学生、联合/辅助/冲突梯度训练 |
| `improve/balanced.py` | 相同容量 concat 模型、OGM-GE 与 PMR 适配 |
| `improve/independent_heads.py` | 零方差安全统计池化、单模态统计分类头 |
| `improve/stats_blend.py` | 实际概率组合与单模态回退 |
| `improve/train_fusion.py` | 冻结 token 上的融合头训练 |
| `improve/export_stats_blend.py`、`edge/*.c` | AP 融合导出与 C 实现模板；权重头文件由导出生成 |
| `edge/quantize.py`、`edge/evaluate_simulator.py` | 厂商量化、模型打包和 C 模拟器接口 |
| `edge/graph_optimization.py`、`edge/optimize_deployment.py` | 实际删分支、独立音频抽图、厂商 Add 穷举与 239×3 帧比较 |
| `edge/vendor_runtime.py` | 可配置 Thinker SDK 打包与原生运行接口 |
| `scripts/prepare_sensor_cache.py`、`edge/frontend/` | 从准备好的 WAV/人脸裁剪制作缓存；实际 C MFCC 前端 |
| `experiments/stage7_train.py` | 归档的 4 方法 × 3 种子、每组 100 轮训练源码 |
| `experiments/stage9_train.py` | 归档的 FP32 / 固定尺度 QAT × 3 种子源码 |
| `scripts/train_stage7.py`、`scripts/train_stage9.py` | 上述历史实验的可配置路径入口 |
| `scripts/evaluate_stage7.py`、`scripts/evaluate_stage9.py` | 训练后实际 Csim 评测；Stage9 额外编译验证 C 融合头 |
| `examples/` | 独立 NumPy 原理示例、验证与绘图源文件 |
| `tests/` | 池化、梯度、缺失模态、概率组合等回归测试 |

双模态有效时的部署融合为：

```text
p = 0.75 * softmax(attention_logits)
  + 0.125 * softmax(audio_statistics_logits)
  + 0.125 * softmax(video_statistics_logits)
```

单模态时保持 attention 模型对应的单路输出；双无效拒绝。`examples/models_edge_av.py` 是随机初始化的简化原理示例，与真实模型、训练权重和部署性能不同。

## 真实数据上的训练与评测

只有源码不能重建未发布的训练输入和冻结检查点。根据本次仅上传代码的范围，以下输入均须由使用者自行准备，并遵守原数据许可；本仓库不承诺仅凭一次 clone 就重现历史数值。

### 数据缓存格式

`improve.supervised.DirectCache` 要求：

```text
cache/
  index.json       # visual_normalization="zero_one"；rows 中包含 id/label/subset
  audio.npy        # float32 [N,1,10,160]，与训练前端一致的归一化 MFCC
  faces.npy        # uint8 [N,3,3,112,112]，BGR，模型中转换到 [0,1]
  provenance.json  # 数据准备方式、文件哈希、训练/验证清单来源
```

`id` 使用 RAVDESS 片段命名形式，末段为 actor ID；label 为 0–7；subset 为 `training` 或 `validation`。归档 Stage7 固定 936 个训练样本、239 个验证样本，演员不重叠。前端、选帧、样本排除规则和初始化不同都会改变实验结果；不要用随机数据代替真实实验。

### Stage7：真实编码器训练

需 NVIDIA CUDA GPU、兼容 GPU 的 PyTorch、上述缓存以及可信的原始初始化检查点（含 `config` 和 `model`）。准备工作目录：

```sh
python scripts/prepare_stage7_work.py --cache /path/to/cache --checkpoint /path/to/init.pth --output /path/to/stage7
python scripts/train_stage7.py --work /path/to/stage7
```

运行完整 12 组，每组 100 轮。原始代码中的模型、训练预算、优化器与超参数保持不变；入口只替换历史服务器路径。仅使用 training/validation 缓存。`prepare_stage7_work.py` 不生成或下载真实数据。

其他已有训练入口可以直接查看帮助，例如：

```sh
python -m improve.supervised --help
python -m improve.train_fusion --help
python -m improve.independent_heads --help
```

### Stage9：固定尺度 QAT

历史环境为 Linux、PyTorch 2.0.0+cpu、ListenAI Linger 3.1.0，另需 Thinker 的 tpacker/tvalidator 与原生运行库。厂商软件须从官方发行渠道自行取得；不把同名第三方 PyPI 包当成厂商实现。普通 CPU 检查不需要这些工具。

```sh
python scripts/train_stage9.py --help
python scripts/train_stage9.py --output /path/to/new-stage9 --cache /path/to/cache --quant /path/to/quant --tokens /path/to/tokens --checkpoint /path/to/selected.pth --heads /path/to/stats_linear-7 --deployed-head-checkpoint /path/to/candidate.pth
```

所需量化目录包含 `venus.yaml`、`encoders-quant.pth`；token 目录包含 `manifest.json`、`video.npy`，必须与缓存按 clip ID、标签、subset 严格对应。统计头目录需要训练产生的检查点及元数据。脚本会检查 1,175 条训练/验证记录、936/239 划分、172/239 冻结基准和量化 buffer 不变性，不适用于任意不匹配的检查点。

训练过程的 fake-quant 输出必须再经实际厂商 C 模拟器确认。可查看 `edge.quantize`、`edge.evaluate_quantized`、`edge.evaluate_simulator` 的帮助。它们需要外部 SDK、合法数据/权重和 SDK 对应的 Python 路径；本次发布没有在新环境重新训练或重新执行厂商工具链。C 导出检查推荐 Linux 与 GCC，生成的库和权重不入库。

## INT8 删除证明

```sh
python scripts/verify_int8_pruning.py
python scripts/verify_int8_pruning.py --main-multiplier 128 --local-multiplier 134217728 --output-multiplier 128
```

这里显式采用 vendor 的量化乘数约定 `q ≈ real * multiplier`，对应反量化步长 2^-7 与 2^-27，最大局部扰动为 0.0001220703125 个输出 LSB。此入口验证给定参数和 round-to-even 数学模型；不是重新执行厂商 C Add 或硬件测试。重新训练/校准后须从实际节点重新读取参数并验证，不能沿用旧证书。`examples/verify_equivalence_and_quant.py` 保留的是另一组尺度的原理例子。

## 绘图源代码

`examples/generate_paper_figures.py` 需要使用者自行提供 `examples/data/` 下的四份 CSV：`stage7_method_summary.csv`、`stage7_per_run_mode.csv`、`stage8_paired_times.csv`、`stage9_per_run.csv`。没有这些输入时不能生成真实结果图。CSV、生成图和论文均不上传。

## 依赖、来源与许可

`requirements.txt` 固定数值/绘图库与 PyTorch 2.5.1；历史厂商训练环境单独说明。本地 CPU 检查使用独立环境中的 Python 3.11.3、NumPy 1.26.4、PyTorch 2.5.1+cpu；这不保证不同 PyTorch/CUDA 版本逐位相同。

项目代码采用 MIT，保留上游版权，详见 `LICENSE`、`upstream/LICENSE` 和 `THIRD_PARTY_NOTICES.md`。`SOURCE_ORIGINS.json` 记录从冻结源码中复制的文件 SHA256。新增包装脚本、说明和 CI 与归档实验代码分开。

论文数值需以相同版本的模型、量化图和预测清单核对。代码开源不代表数据、模型权重或论文中全部主张已经独立复现。
