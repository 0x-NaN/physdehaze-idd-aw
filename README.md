# PhysDehaze on IDD-AW

Physics-constrained single-image fog removal from IDD-AW RGB frames. The model predicts transmission `t` and airlight `A` and derives the restored image analytically as `J = (I - A(1-t))/t`. NIR is used only as an auxiliary supervision signal; there is no paired clear RGB ground truth for real fog.

## Status

Twelve runs completed: V1-V3 on Kaggle T4 and 001-012 on RTX 4060. Runs **007**, **008**, and **012** pass all validity guards and beat identity; Run **008** remains the best valid BRISQUE/SSIM checkpoint (BRISQUE 25.4033, NIQE 10.8257, FOG t 0.895, probe 19.115/0.8306; best-probe audit 19.428/0.8339). Run **007** remains the higher-probe-PSNR valid checkpoint (20.541/0.7368; best-probe audit 20.742/0.7644). Neither beats DCP BRISQUE 21.97, and neither has recorded human visual approval (`runs/007/fig_fog_compare.png`, `runs/008/fig_fog_compare.png`). Runs **009**, **010**, and **011** failed validity (identity or non-fog collapse); Run **012** fixed the silent `is_fog` tensor-collation bug and made `dcp_real` active, but its BRISQUE 30.3537 was worse than Run 008, so its source was reverted. All result rows and run folders are retained. Live root source is restored to Run **008**; prior snapshots remain under `runs/008/code/`. Human visual review of `runs/012/fig_fog_compare.png` is complete: it restored asphalt/lane/vehicle detail with plausible t geometry and faint Row-2 scanline banding, but its worse BRISQUE kept the source reverted; `runs/012/last.pth` is designated the primary ONNX/TensorRT export candidate pending parity benchmarks.

## Repository layout

- Root - kept here because `freeze.py` hashes the exact names/paths: `common.py`, `prep.py`, `evaluate.py`, `run_exp.py`, `freeze.py`, `baseline.json`, `FROZEN.sha256`, plus the editable sources `config.py`, `losses.py`, `model.py`, `train.py`, and `check.py`.
- Root records/config - `results.tsv`, `requirements.txt`, `README.md`; `AGENTS.md`, `OPENCODE_INSTRUCTIONS.txt`, and `opencode.json` remain local-only and ignored.
- `docs/` - reports and handoff notes: `RESEARCH_REPORT.md`, `REASONING.md`, `BENCHMARK.md`, `PROJECT_CONTEXT.md`, `CHANGES_LOG.md`, `WRITEUP.md`.
- `tools/` - helper scripts: `export.py`, `backup.cmd`, `setup_windows.cmd`.
- `artifacts/` - `export_info.json`, `rtx4060_benchmark.json`, `fig_proxy.json`; ONNX/engine binaries remain local-only and ignored.
- Root `config.py`, `model.py`, `losses.py`, `train.py` - single source of truth, restored to Run 008: audit-fix base plus capped/slow-ramped synthetic regularizer and a multi-scale gradient anchor; experiment routing, per-image haze synthesis, identity calibration, spatial bias/gate flags, deterministic seeding, source snapshotting, per-epoch non-FOG monitoring, and `best_probe.pth` are retained.
- `runs/` - append-only per-run folders with checkpoints, metrics, verdicts, history, figures, and code snapshots. Do not delete failed runs.
- Paths in `docs/` are written relative to the repo root unless they start with `../`.

## Engineering fixes in runs 007-008

- Per-image beta and airlight sampling, 25% haze-free identity calibration, and a mixed warm/neutral airlight prior replace batch-constant synthetic haze.
- The transformer MLP has an ONNX-safe 3x3 depthwise spatial bias; explicit model flags keep the run-005 checkpoint/ONNX shape reproducible, and `load_state_dict` maps the pre-rename `fc1`/`fc2` keys used by run 007.
- Contradictory brightness/input-tint anchors are replaced by a neutral gray-world chroma guard; CUDA and DataLoader workers are seeded together.
- Training snapshots the active root `.py` files into `runs/<tag>/code/`, logs per-epoch non-FOG `t`, and saves `best_probe.pth`.
- Run 008 caps terminal synthetic `t_loss`/`tv` regularization at 65%, stretches the ramp over 20 epochs, and adds a full/half-resolution gradient anchor to protect vehicle and foliage edges.

Not included: the IDD-AW dataset and clear BDD frames. Comparison figures are retained under `runs/`; the frozen harness (`common.py`, `prep.py`, `evaluate.py`, `run_exp.py`, `freeze.py`, `baseline.json`, `FROZEN.sha256`) is tracked at the repo root.

## Model

Architecture keyword: **physics-constrained hybrid CNN–Transformer dehazing network**. `PhysDehazeNetV3` (0.384M parameters with the new 3x3 depthwise spatial bias) uses a conv encoder, two transformer blocks at 64x64, a bilinear upsample with an encoder skip, and two bounded heads: `t = 0.1 + 0.9*sigmoid(.)` and `A = 0.5 + 0.5*sigmoid(.)`. `MODEL['spatial_bias']=False`, `MODEL['use_gate']=False`, `MODEL['soft_clamp']=False` reproduces the legacy run-005 shape; its checkpoint and ONNX graph are generated locally and are not tracked by Git. The optional `use_gate=True` path is not enabled in runs 007 or 008. Bounding both heads prevents the saturated `t = A = 1` identity collapse seen in earlier versions. The notebook-reported T4 figures were 16.3 ms latency, 61 FPS, 133 MB peak VRAM; they were not reproduced on a T4. A local RTX 4060 benchmark of run 005 measured 10.51 ms / 95.1 FPS / 86.7 MB peak VRAM at batch 1 in FP32, 10.60 ms / 94.4 FPS / 79.6 MB peak with FP16 autocast, and 234.8-246.7 FPS at batch 4-16 with 287-1118 MB peak. Analytic complexity is about 16.0G MACs (32.0G FLOPs) per 256x256 frame, dominated by the two 4096-token attention blocks. Jetson benchmarks have not been run.

## Edge deployment context

Inference is RGB-only: `model.forward(I)` takes `(B, 3, 256, 256)`, and NIR is used only as a training auxiliary in `losses.py`. A target edge device needs a standard RGB camera; no NIR sensor, co-registration, or stereo calibration is required at inference.

A sub-10M parameter budget is reasonable for Jetson-class deployment but not sufficient by itself; MACs and memory traffic matter as much as parameter count. Published examples: GridDehazeNet 0.96M parameters / 21.49G FLOPs, FFA-Net 4.46M / about 287.8G FLOPs, MB-TaylorFormer-B 2.68M / 38.5G MACs, MSBDN 31.35M, TransWeather 31M, DeHamer 132M. Our 0.38M / about 16.0G MACs is small, but the attention bottleneck is the dominant cost. For Raspberry Pi, only sub-1M low-MAC models are realistic without on-device measurement; for Jetson, FP16 and TensorRT conversion still need validation.

## Data and evaluation

Prepared pairs live at `C:\dehaze\work\iddaw_organized` (3430 train / 475 val across FOG, RAIN, SNOW, LOWLIGHT). Clear BDD100K daytime frames (1764) were used to composite synthetic fog for runs 004-012.

Reference numbers on the 154-frame FOG split: identity NIQE 14.0129 / BRISQUE 34.045; classical DCP 9.7995 / 21.9719. Guards require FOG t in [0.5, 0.9] and non-fog t >= 0.9. No-reference metrics alone are not trusted because contrast stretching can game them.

## ONNX graph notes

The graph is opset 17 with a dynamic batch dimension on `hazy` (`batch x 3 x 256 x 256`) and outputs `restored`, `transmission`, and `airlight`; parameter count is 0.380M and the ONNX checker passes. Attention is exported as explicit `MatMul` and `Softmax` nodes, so Jetson TensorRT conversion must be checked with `trtexec` — this has not been tested. `restored` is clamped to [0, 1] in the graph, so the exported output cannot reveal pre-clamp highlight or shadow blowout.

## Using the ONNX artifact

Weights, ONNX files, and TensorRT engines are generated locally and ignored by Git. Export the current candidate from its local checkpoint:

```powershell
$env:DEHAZE_DATA='C:\dehaze\work\iddaw_organized'
python tools/export.py 012
```

This writes `runs/012/export/physdehaze_012_256.onnx`, `physdehaze_012_weights.pth`, and `export_info.json`. Install the runtime dependencies with:

```powershell
python -m pip install onnx onnxruntime
```

On Jetson, run these from `runs/012/export/`, build an FP32 reference engine first, then compare FP16 against it:

```bash
trtexec --onnx=physdehaze_012_256.onnx --saveEngine=physdehaze_012_fp32.engine \
  --minShapes=hazy:1x3x256x256 --optShapes=hazy:1x3x256x256 --maxShapes=hazy:1x3x256x256
trtexec --onnx=physdehaze_012_256.onnx --fp16 --saveEngine=physdehaze_012_fp16.engine \
  --minShapes=hazy:1x3x256x256 --optShapes=hazy:1x3x256x256 --maxShapes=hazy:1x3x256x256
```

`J` divides by `t >= 0.1`, so FP16 saturation is a real risk. Run 012 is the designated export candidate; no TensorRT parity benchmark has been recorded.
