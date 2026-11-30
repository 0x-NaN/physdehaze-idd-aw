# Project Context: PhysDehazeNetV3 (`0x-NaN/physdehaze-idd-aw`)

## 1. Objective & Hardware Environment
- **Goal:** Lightweight, physics-constrained single-image fog removal on real Indian driving scenes (IDD-AW) targeting edge deployment (<10M parameters, ONNX-exportable).
- **Local Machine:** Windows PC, NVIDIA GeForce RTX 4060 Laptop GPU (8187.5 MB VRAM), PyTorch 2.12.0+cu126.
- **Paths:** Repo root `C:\Users\asmit\Desktop\HPC_Local\dehaze`; IDD-AW data supplied via `DEHAZE_DATA=C:\dehaze\work\iddaw_organized`; BDD100K clear-daytime frames (`1,764` images resized/loaded at `256x256`) at `C:\dehaze\data\bdd_clear_day`.

## 1a. Current status (2026-11-28)
- Original pushed baseline: Run 007 (`ecee573`). Later audit commits document Runs 008-012 without promoting a new source snapshot.
- Live root source: restored from `runs/008/code/`, the best valid BRISQUE/SSIM source snapshot.
- Valid runs: 007 (`BRISQUE 28.157`, probe `20.541/0.7368`), 008 (`BRISQUE 25.4033`, probe `19.115/0.8306`), and 012 (`BRISQUE 30.3537`, probe `18.218/0.7973`). None beats DCP BRISQUE `21.9719`.
- Run 012: human-reviewed `fig_fog_compare.png` is recorded in `RESEARCH_REPORT.md` section 11; `runs/012/last.pth` is the primary ONNX/TensorRT export candidate pending parity tests. Human visual review remains pending for Runs 007 and 008.

## 1b. Filesystem layout

- Paths in this handoff are repo-root-relative unless they start with `../`.
- Root - frozen harness and active sources stay here because `freeze.py` hashes exact root names/paths: `common.py`, `prep.py`, `evaluate.py`, `run_exp.py`, `freeze.py`, `baseline.json`, `FROZEN.sha256`, `config.py`, `losses.py`, `model.py`, `train.py`, `check.py`, `results.tsv`.
- `docs/` - `RESEARCH_REPORT.md`, `REASONING.md`, `BENCHMARK.md`, `PROJECT_CONTEXT.md`, `CHANGES_LOG.md`, `WRITEUP.md`.
- `tools/` - `export.py`, `backup.cmd`, `setup_windows.cmd`; helpers now `cd` to the repo root or insert the repo root on `sys.path`.
- `artifacts/` - tracked benchmark metadata and `fig_proxy.json`; ONNX/engine binaries remain local-only and ignored.
- `runs/` - append-only per-run records with code snapshots; never delete failed runs.

## 2. Model Contract (`model.py`)
- **Entrypoint:** `build() -> nn.Module` accepting `(B, 3, 256, 256)` in `[0, 1]` and returning `(J, t, A, t_logits, A_logits)`. Must use standard ONNX-exportable operators only.
- **Inference input:** RGB-only; NIR is a training auxiliary in `losses.py`. Edge deployment needs no NIR sensor, co-registration, or stereo calibration.
- **Architecture (`PhysDehazeNetV3`):** 379,924 parameters (~15.99G MACs / 31.99G FLOPs at `256x256`). Two-stage CNN encoder (`3 -> 48 -> 96` at `64x64`), two 4-head `TBlock` attention layers over 4,096 tokens (with optional `3x3` depthwise spatial bias), bilinear `4x` upsample + encoder skip (`48` ch), bounded heads `t = 0.1 + 0.9*sigmoid(lt)` and `A = 0.5 + 0.5*sigmoid(la)`, and analytic Koschmieder inversion `J = (I - A*(1 - t)) / t`.
- **Legacy Checkpoint Note:** Loading the local, gitignored Run 005 checkpoint/ONNX requires `MODEL = dict(dim=48, spatial_bias=False, use_gate=False, soft_clamp=False)`.

## 3. Evaluation Baselines & Validity Guards
- **Dataset Reality:** IDD-AW has `FOG`, `RAIN`, `SNOW`, and `LOWLIGHT` RGB + co-registered NIR frames (`154` FOG frames in `val`), but **no paired clear RGB ground truth**.
- **Reference Baselines (154 IDD-AW FOG val frames):**
  - Identity (`J = I`): `NIQE = 14.0129`, `BRISQUE = 34.0450`, `probe_psnr = 9.118 dB`, `probe_ssim = 0.5057`.
  - Classical DCP: `NIQE = 9.7995`, `BRISQUE = 21.9719`, `probe_psnr = 19.596 dB`, `probe_ssim = 0.8558` (suffers severe magenta/red sky halos: `sky_cast = 0.142` vs `0.15` limit).
- **Mandatory Validity Guards:**
  1. `FOG` median `t` must lie in `[0.50, 0.90]` (avoids identity `t -> 1` and over-darkening `t -> 0.1`).
  2. Non-fog (`RAIN`, `SNOW`, `LOWLIGHT`) median `t` must be `>= 0.90` (prevents indiscriminate contrast stretching on non-fog weather).
  3. Sky-cast guard `<= 0.15` and visual inspection of `fig_fog_compare.png` (NR metrics alone reward color halos).

## 4. Prior Runs & Documented Failure Modes
- **Phase 1 (Kaggle T4, Weak NIR):** `V1` (RGB->NIR) and `V2` (row-only haze, saturated sigmoids) collapsed to identity (`FOG t = 1.000`). `V3` (randomized haze + bounded heads) moved `FOG t` to `0.750` (`20.86 dB` probe) but crushed foliage to black with a red cast (`NIQE 14.84`).
- **Phase 2A (RTX 4060, Runs 001–003, Unpaired Weak Losses):** Proxy losses gamed without removing haze (`BRISQUE 44.29–48.34`, worse than identity; `FOG t = 0.901–0.914`).
- **Phase 2B (RTX 4060, Runs 004–006, Supervised on BDD100K Clear-Day):**
  - `004` (neutral `A`): `20.739 dB` probe (beats DCP), `BRISQUE 34.43`, `FOG t = 0.496`, `non-fog t = 0.647` (fires on rain/snow/lowlight).
  - `005` (warm/pink `A`): `BRISQUE 33.41` (beats identity), `NIQE 14.93`, `probe 17.52 dB`, `FOG t = 0.482`, `non-fog t = 0.657`. Selected by human visual review as the best qualitative checkpoint among runs 004-006 and exported locally to a gitignored ONNX (`2.32e-06` max abs diff vs PyTorch; `10.51 ms` FP32 batch-1 / `4.05 ms` FP16 batch-4 on RTX 4060).
  - `006` (real non-fog `ReLU(0.95 - t)` penalty on shared head): Collapsed to identity across all weather (`FOG t = 0.999`, `non-fog t = 0.999`, stopped at epoch 7).

## 5. Active Engineering Rules
- Never judge progress on `probe_psnr` alone; always report alongside DCP (`19.596 dB`) and real `FOG t` / `non-fog t`.
- Never apply negative non-fog `t` penalties directly to the shared transmission head; use either `id_prob` clean-frame calibration (`beta = 0, t_gt = 1`) in `synth_bdd` mode or a separate gated weather head (`MODEL['use_gate'] = True`).
- Every run automatically snapshots the active root `.py` files into `runs/<tag>/code/` and saves `last.pth` (EMA) + `best_probe.pth`.
