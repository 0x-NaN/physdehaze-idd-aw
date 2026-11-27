# PhysDehaze on IDD-AW

Physics-constrained single-image fog removal from IDD-AW RGB frames. The model predicts transmission `t` and airlight `A` and derives the restored image analytically as `J = (I - A(1-t))/t`. NIR is used only as an auxiliary supervision signal; there is no paired clear RGB ground truth for real fog.

## Status

Nine runs completed: V1-V3 on Kaggle T4 and 001-006 on RTX 4060. The result is a documented negative result: no run passed the validity guards, so no validated real-fog improvement is claimed. Run **005** is the human-selected qualitative checkpoint; run **006** is retained as the identity-collapse example.

## What is in this repo

- `RESEARCH_REPORT.md` - full write-up: architecture, baselines, all nine runs, failure taxonomy, conclusions, future directions.
- `REASONING.md` - human visual verdict on figures 004/005/006 and the four-step checkpoint-audit hierarchy.
- `BENCHMARK.md` - RTX 4060 measurements, architecture keyword, and published model-size/compute comparisons.
- `artifacts/physdehaze_005_256.onnx` - ONNX graph for run 005 (float32 NCHW RGB, 1x3x256x256 input; outputs `restored`, `transmission`, `airlight`). Verified against PyTorch with max abs diff 2.32e-06.
- `artifacts/export_info.json` - export metadata.
- `artifacts/rtx4060_benchmark.json` - local RTX 4060 latency/FPS/VRAM measurements for run 005.
- `code/config.py`, `code/model.py`, `code/losses.py`, `code/train.py` - editable source snapshot, currently reverted to the scaffold state.
- `results.tsv`, `CHANGES_LOG.md`, `baseline.json` - append-only experiment record and evaluation references.

Not included: the IDD-AW dataset, the clear BDD frames, the comparison figures, and the frozen harness (`common.py`, `prep.py`, `evaluate.py`, `run_exp.py`, `freeze.py`).

## Model

Architecture keyword: **physics-constrained hybrid CNN–Transformer dehazing network**. `PhysDehazeNetV3` (0.38M parameters) uses a conv encoder, two transformer blocks at 64x64, a bilinear upsample with an encoder skip, and two bounded heads: `t = 0.1 + 0.9*sigmoid(.)` and `A = 0.5 + 0.5*sigmoid(.)`. Bounding both heads prevents the saturated `t = A = 1` identity collapse seen in earlier versions. The notebook-reported T4 figures were 16.3 ms latency, 61 FPS, 133 MB peak VRAM; they were not reproduced on a T4. A local RTX 4060 benchmark of run 005 measured 10.51 ms / 95.1 FPS / 86.7 MB peak VRAM at batch 1 in FP32, 10.60 ms / 94.4 FPS / 79.6 MB peak with FP16 autocast, and 234.8-246.7 FPS at batch 4-16 with 287-1118 MB peak. Analytic complexity is about 16.0G MACs (32.0G FLOPs) per 256x256 frame, dominated by the two 4096-token attention blocks. Jetson benchmarks have not been run.

## Edge deployment context

A sub-10M parameter budget is reasonable for Jetson-class deployment but not sufficient by itself; MACs and memory traffic matter as much as parameter count. Published examples: GridDehazeNet 0.96M parameters / 21.49G FLOPs, FFA-Net 4.46M / about 287.8G FLOPs, MB-TaylorFormer-B 2.68M / 38.5G MACs, MSBDN 31.35M, TransWeather 31M, DeHamer 132M. Our 0.38M / about 16.0G MACs is small, but the attention bottleneck is the dominant cost. For Raspberry Pi, only sub-1M low-MAC models are realistic without on-device measurement; for Jetson, FP16 and TensorRT conversion still need validation.

## Data and evaluation

Prepared pairs live at `C:\dehaze\work\iddaw_organized` (3430 train / 475 val across FOG, RAIN, SNOW, LOWLIGHT). Clear BDD100K daytime frames (1764) were used to composite synthetic fog for runs 004-006.

Reference numbers on the 154-frame FOG split: identity NIQE 14.0129 / BRISQUE 34.045; classical DCP 9.7995 / 21.9719. Guards require FOG t in [0.5, 0.9] and non-fog t >= 0.9. No-reference metrics alone are not trusted because contrast stretching can game them.

## ONNX graph notes

The graph is opset 17 with a dynamic batch dimension on `hazy` (`batch x 3 x 256 x 256`) and outputs `restored`, `transmission`, and `airlight`; parameter count is 0.380M and the ONNX checker passes. Attention is exported as explicit `MatMul` and `Softmax` nodes, so Jetson TensorRT conversion must be checked with `trtexec` — this has not been tested. `restored` is clamped to [0, 1] in the graph, so the exported output cannot reveal pre-clamp highlight or shadow blowout.

## Using the ONNX artifact

```powershell
python -m pip install onnx onnxruntime
```

On Jetson, convert and compare FP16 against FP32 before trusting it:

```bash
trtexec --onnx=physdehaze_005_256.onnx --fp16 --saveEngine=physdehaze.engine \
  --minShapes=hazy:1x3x256x256 --optShapes=hazy:1x3x256x256 --maxShapes=hazy:1x3x256x256
```

`J` divides by `t >= 0.1`, so FP16 saturation is a real risk.
