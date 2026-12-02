# Reproducing the experiments

Executable source covers sensor preprocessing, Stage7 training/Csim evaluation,
Stage8 graph optimization/equivalence checks, and Stage9 adaptation/Csim/C-head
evaluation. Licensed data, trained checkpoints, vendor SDK and firmware are
external inputs. Fresh training and reproduction of a frozen historical model
are different runs; the latter requires the original inclusion list and weights.

## CPU checks

Use standalone CPython 3.11 and a new virtual environment. On Windows, Anaconda
DLL search paths can interfere with ONNX. Local checks used standalone CPython
3.11.14, PyTorch 2.5.1+cpu, NumPy 1.26.4 and ONNX 1.17.0.

```sh
python -m venv .venv
# Activate .venv for your shell.
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
python -m pip install -r requirements.txt
python scripts/check_source.py
```

Checks execute the actual encoders/StatsBlend forward and backward pass, integer
reference arithmetic, ONNX transformations and rejection cases, and normalization.
Linux CI also compiles/runs the C audio frontend with GCC; GCC tests explicitly
skip when the compiler is absent. Synthetic checks produce no dataset accuracy.

## Sensor cache

Acquire RAVDESS and prepare the upstream face crops/WAVs under their original
terms. This entry starts from **prepared 3.6-second audio and 15 BGR face crops**,
not arbitrary full recordings. Detection, cropping, inclusion and actor assignment
must match the original preparation for historical reproduction. The script does
not fetch data, invent crops or select an inclusion list. Annotation format:

```text
path/01-01-01-01-01-01-01_facecroppad.npy;path/clip.wav;1;training
```

Columns: crop path, WAV path, label **1–8**, split. Paths are absolute or relative
to the annotation file. Preserve ordered inclusion: 936 training / 239 validation,
with disjoint actors. Testing rows are excluded before opening sensor files;
teacher logits are never loaded. Crops must be uint8 `[15,224,224,3]` in BGR.

```sh
python -m pip install -r requirements-preprocess.txt
python scripts/prepare_sensor_cache.py --annotations /inputs/annotations.txt --output /work/sensor-cache
```

Requires Linux/GCC. The code selects frames 2/7/12, resizes 224→112 with INTER_AREA,
passes WAVs through the archived 16 kHz PCM16 path, and calls the actual portable
C MFCC frontend. Training alone fits means/stds; normalization divides by four,
clips [-1,1], and pads 156→160. A Librosa oracle checks one validation example
per available class (maximum raw error .08). `provenance.json` appears only after
completion. Inputs and generated arrays stay outside Git. Different preprocessing
versions can change cache hashes. Deterministic Slaney/Hann/DCT tables are included;
`python -m edge.audio_tables /new/tables.inc` regenerates these mathematical tables.

## Stage7: training and actual INT8 evaluation

The CUDA experiment runs joint CE, auxiliary CE, OGM-GE and PMR adaptations with
seeds 7/17/27, 100 epochs each. Supply a trusted initialization with `config` and
`model`. The historical `selected.pth` SHA256 is
`795a55f199e4220383f03bd145383b73fd69209a05e58da3a757857d1f42b066`.
A different initialization defines a new experiment. Historical PyTorch checkpoint
formats use pickle; load only trusted files.

```sh
python scripts/prepare_stage7_work.py --cache /work/sensor-cache --checkpoint /inputs/selected.pth --output /work/stage7
python scripts/train_stage7.py --work /work/stage7
python scripts/evaluate_stage7.py --work /work/stage7 --toolchain /sdk/thinker --quant-python /env/quant/bin/python --eval-python /env/eval/bin/python --output /work/stage7-csim
```

The last command needs the Linux vendor environment: historical PyTorch 2.0.0+cpu,
ListenAI Linger 3.1.0, compatible Thinker tpacker/tvalidator and `bin/libthinker.so`.
Obtain them from the vendor; similarly named PyPI packages are not substitutes.
Quantization and token-evaluation Python environments can be separate. Default
evaluation processes all 12 runs; `--case joint-7` selects one.

`scripts/stage7_module.py` binds the old pipeline to the actual wide-audio/balanced
model factory and sensor-only cache. Calling the old generic `edge.quantize`
directly does not establish that contract. Results retain FP32 and actual Csim
metrics separately, checkpoint/report/token hashes and resource sizes. Failure
stops execution; `completed.json` contains only completed cases.

## Stage8: deletion and independent audio extraction

Use the full calibrated `encoders-int8.onnx`. The historical source SHA256 is
`ffd0cebf5305c3b4433c6011f2344ab5be9c63202d2b5f2f3d85895009b9e12a`.
Graph-only export needs no vendor SDK:

```sh
python -m edge.optimize_deployment --source /inputs/encoders-int8.onnx --output /work/stage8-graphs
```

The code reads actual QAdd attributes. Only the archived Linger Venus `floor_add`
signed INT8 contract (`scale_x=scale_o=128`, `scale_y=134217728`) is accepted.
It bypasses the inactive add then deletes nodes unreachable from **all** outputs;
shared dependencies survive. Audio slicing fails if `audio_tokens` depends on
`face`. FP32 graphs and incompatible recalibrated scales are rejected. Multiple
QAdds require a unique `--add-node`. Output directories must be new.

Exported folders: `proof`, `stage0-baseline`, `stage0-inactive`, `audio-only`,
and three unchanged visual suffix stages, using the existing four-resource visual
lowering. A graph-only report has `graph_exported=true`,
`certificate.vendor_verified=false`, `validation_verified=false`.
Here `complete=true` means only the requested graph export completed. The
mathematical nearest-rounding reference is not the vendor C proof.

```sh
python -m edge.optimize_deployment --source /inputs/encoders-int8.onnx --expected-source-sha256 ffd0cebf5305c3b4433c6011f2344ab5be9c63202d2b5f2f3d85895009b9e12a --output /work/stage8-verified --verify-vendor --toolchain /sdk/thinker --cache /work/sensor-cache
```

This packs/runs a copy of the actual QAdd over all 65,536 signed input pairs,
then compares baseline/pruned Stage0 on 239 clips × 3 frames. Both INT8 outputs
must match exactly: audio `[1,64,1,10]` and visual **Stage2 bridge**
`[1,116,14,14]`. Independent audio is compared on all 239 clips. The visual suffix
is unchanged; this is not a direct comparison of final visual/fusion outputs.
Outputs are copied before SDK memory finalization. Failures leave
`complete=false` and an error; they cannot issue successful validation receipts.

Historical mapping: `inactive-proof.json` = actual C Add proof; `dead239.json` =
inactive-branch Stage0 comparison; `audio239.json` = audio extraction.
**`full239.json` belongs to the different rejected native-local candidate.**
Do not substitute it for deletion evidence. This source release does not ship
those result files or certify a fresh run by reading old results.

## Stage9: fixed-scale adaptation and C confirmation

Required inputs: original `selected.pth`, `venus.yaml`, `encoders-quant.pth`,
real Csim tokens (`manifest.json`, `audio.npy`, `video.npy`), frozen
`stats_linear-7` heads and deployed StatsBlend candidate. Training checks the
frozen baseline and fixed quantization buffers. Random replacements are
incompatible with this protocol. Use the historical Linux vendor environment:

```sh
python scripts/train_stage9.py --output /work/stage9 --cache /work/sensor-cache --quant /inputs/quant --tokens /inputs/tokens --checkpoint /inputs/selected.pth --heads /inputs/stats_linear-7 --deployed-head-checkpoint /inputs/candidate.pth
python scripts/evaluate_stage9.py --output /work/stage9-csim --runs /work/stage9/runs --cache /work/sensor-cache --quant /inputs/quant --tokens /inputs/tokens --checkpoint /inputs/selected.pth --heads /inputs/stats_linear-7 --deployed-head-checkpoint /inputs/candidate.pth --toolchain /sdk/thinker
```

The evaluator exports/packs each selected audio checkpoint, runs actual Csim on
239 clips, joins frozen visual tokens by clip ID and checks their file hashes,
then compiles/verifies the C StatsBlend head with GCC. `--case fp32-17` evaluates
one run. Reports distinguish actual Csim metrics, fake-quant metrics, token
differences and C-head error. FP32/fake-quant improvement alone is not an INT8
deployment improvement. Outputs must go to new directories.

## External measurements and source provenance

CPU checks do not rerun training or proprietary C simulation. Vendor commands
require the actual external inputs above. No command fabricates board latency,
power or energy. `board_verified` remains false. Physical timing needs matching
firmware/resources and the paired protocol; Csim memory is not end-to-end board
memory. The existing plotting source also requires real result CSVs.

`SOURCE_ORIGINS.json` stores frozen source hashes at import. Later adaptations
(including the optional QAdd selector in `split_encoders`) are recorded in Git;
the original hashes are not current-release checksums.
