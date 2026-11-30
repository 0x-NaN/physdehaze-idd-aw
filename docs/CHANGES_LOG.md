# Changes log - what broke in each version, and the fix

Maintained by hand. Newest entries at the bottom. Notebook names are the uploaded file names; the first two
versions were partly pasted as cells, so their names are approximate. The agent may APPEND entries only.

## Notebook V1 - hpc-idd.ipynb (first version): RGB -> NIR translation
- Problem: target was NIR, so the model learned RGB-to-NIR translation, not dehazing. Probe scores meant nothing.
  Fix: switched to a physics model (predict t and A, derive J analytically) trained on synthetic haze from NIR.
- Problem: about 574 s per epoch. CPU resized every image on the fly, so the GPU waited.
  Fix: pre-resize to 256x256 once, before training (prep step).
- Problem: out of memory with full-resolution attention (about 65k tokens).
  Fix: patch embedding with stride 4 (4096 tokens).
- Problem: output dark and blocky. 4x4 transposed-conv heads caused grid artifacts, and the physics loss collapsed J toward dark.
  Fix: bilinear upsample plus 3x3 conv, skip connection from the encoder, dark-channel loss, brightness anchor, range penalty.
- Problem (flagged, not confirmed): pairs named only by sequence id can overwrite each other across weather folders.
  Fix: filenames now start with the weather name, e.g. FOG_<seq>_...

## Pasted cells - "V2" (PhysDehazeNetV2 first patch): bugs found in review
- Bugs: NameError on dim; a new random Conv2d created inside forward (untrained, not in optimizer); scaler.unscale_
  missing before gradient clipping; haze depth direction flipped (bottom of image was the hazy part); mean-pool
  used where a min-pool was needed for the dark channel; transformer ran on 16k tokens (OOM risk).
  Fix: all six corrected in the next version.

## V2 results - hpc-idd (T4, 50 epochs)
- Probe after patches: 24.5 dB / 0.905 SSIM. Real frames: identity (NIQE 8.9784 -> 8.9764, dark channel unchanged).
- Per-weather t: median 1.000 on every weather type, including the 98 FOG frames. The model was identity on real fog.
- Logit check: A logit mean 6.67, so the sigmoid heads were saturated. Gradients through them were about zero.
  Fix: bounded heads t = 0.1 + 0.9*sigmoid, A = 0.5 + 0.5*sigmoid, plus a small logit penalty.
- Cyclic physical error = 0 on every probe. It is an identity by construction (J is derived from I), so it is meaningless.
  Fix: removed from the report.
- Probe PSNR swung 4-6 dB between epochs at batch size 4 with constant lr.
  Fix: EMA weights plus cosine learning-rate decay. Probe settled at 24.5 dB.
- Probe shortcut: the synthetic haze depended only on image row, so the model could learn "top = hazy" without learning haze.
  Fix: randomized depth field and noise on the haze map during training.
- Domain-gap worry (grayscale NIR training vs colour real frames): tested with extra synthetic haze on real colour frames.
  Result: t dropped 1.0 -> 0.58. Model does respond to colour haze. Gap was not the cause.

## V3 - hpc-idd_1 and hpc-idd_76f21d (T4, 25 epochs, the first run where real fog moved)
- Result: FOG t median 0.75 (was 1.000). A about 0.98. Probe 20.86 dB / 0.785 (lower than before, expected with randomized haze).
- Result: FOG NIQE 13.69 -> 14.84 (worse than identity). FOG dark channel 0.556 -> 0.278, but that is the training
  target, so it is not evidence.
- Output (final_real_output.png): restored frames over-dark, red cast, trees crushed to black, sky blown.
  Cause: the dark-channel loss had no floor, so it pushed J toward black, and the loss kept falling while images got worse.
- Notebook crashes during this stage: cells 3-5 unpacked 3-4 outputs from a model returning 5, and loaded V2 checkpoints
  into the V3 class. Fix: one shared definitions cell; every cell star-unpacks; checkpoint names unified.
- Bug: warm-up airlight tensor had shape (3,) and broadcast over the wrong axis. Fix: reshape to (1,3,1,1).
- Bug: after resuming with a changed epoch count, the learning rate stayed at 0. Caught on CPU test; fixed by resetting lr on resume.

## Baseline - new Kaggle account (T4, 154 real FOG val frames)
- Identity: NIQE 14.01, BRISQUE 34.05. Classical dark channel prior: NIQE 9.80, BRISQUE 21.97.
- Probe: identity 9.12 dB / 0.506; DCP 19.60 dB / 0.856.
- Lesson: DCP beats the model on NIQE and BRISQUE, but its magenta and red sky halos are artifacts. NR metrics alone reward them.
  Rule now: a valid result needs a visual check and a sky-saturation guard, not just a better number.

## Notebook V4 - hpc-idd_ef1a27 (config copied to the local project)
- Changes: dark-channel hinge at 0.15 instead of an unbounded term; brightness anchor 0.2; colour-cast penalty; EMA 0.99;
  bs 16, lr 2e-4; 25 epochs; guards from epoch 7 (J/I luma < 0.45 or FOG t > 0.97 stops the run).
- Status: cell 4 has NO saved output. It has never run. Treat its settings as untested.

## Local project - dehaze-local (RTX 4060 laptop, 8 GB, OpenCode loop)
- Moved from Kaggle to avoid lost compute hours, lost files and connection drops.
- Built: frozen evaluation harness (hash-locked), experiment wrapper that logs results.tsv, per-epoch durable checkpoints
  (atomic writes), validity guards (so metric gaming cannot count), instruction set for the agent.
- Tested on CPU with fake data only: prep, baseline, freeze/tamper check, smoke run, 2-epoch run, resume.
- Not yet tested: real NIQE/BRISQUE (pyiqa weights), CUDA and fp16 path, memory at bs 16 on 8 GB, OpenCode itself.
- Known risk: the non-fog t guard (min 0.9) may be too strict. Check it on the first real run.
- Local-run entries (id, result, decision) go below this line, appended by the agent or the human.

## Best-PSNR reference (added 2026-11-01 by the human; read before quoting any PSNR)
- Highest probe PSNR so far: 26.76 dB / 0.939 SSIM (V2-era model, fixed row-only haze). NOT a valid result. The probe
  matched the haze the model was trained on, real fog stayed identity, and this predates the randomized-haze probe.
- 24.47 dB / 0.905 SSIM: EMA + cosine run. Identity on real fog (NIQE 8.9784 -> 8.9764).
- 20.86 dB / 0.785 SSIM: V3, randomized haze. Lower PSNR, but the only run where real fog responded (FOG t 0.75).
  Wrong direction: over-dark, red cast.
- Fair comparison on the current probe: classical DCP 19.60 / 0.856, identity 9.12 / 0.506.
- Rule: quote a probe PSNR only next to DCP's 19.60 on the same probe. Never cite it as evidence of dehazing.
- Status of hpc-idd_ef1a27 (V4): never trained. It is the current config, not a proven stable version.

### 001 - base: hpc-idd_ef1a27 params on RTX 4060  (2026-11-04)
- Result: valid=F, fog_brisque=48.3438, fog_niqe=15.6919, luma_ratio=0.8728, fog_t=0.906, sky_cast=0.0077
- Issue: FOG t 0.906 > 0.9 and non-fog t 0.869 < 0.9, i.e. t is weather-agnostic (~0.87-0.91 on FOG/RAIN/SNOW/LOWLIGHT). BRISQUE 48.3 is worse than identity 34.0. No editable file was changed.
- Decision: STOP - human review: worse than identity on real FOG BRISQUE (48.34 vs 34.05). Do not tune weights to pass guards. Code reverted.

### 002 - exp002: weather-supervised t separation (non-FOG t->1, FOG t<=0.85)  (2026-11-04)
- Result: valid=F, fog_brisque=44.288, fog_niqe=14.6832, luma_ratio=0.8973, fog_t=0.901, sky_cast=0.0004
- Issue: separation worked on non-fog (RAIN 0.944, SNOW 0.943, LOWLIGHT 0.968, all >= 0.9), but FOG t 0.901 is still 0.001 above the 0.9 ceiling; BRISQUE 44.3 remains far above identity 34.05 and DCP 21.97.
- Decision: STOP - human review: fog_brisque 44.29 is still worse than identity 34.05; do not change lam_dcp/lam_weather to pass guards. Weather-separation change reverted. Next direction (human): on FOG frames only, drop the dark-channel and brightness terms and match J's normalized local contrast to NIR; keep the sky-saturation guard; gate is beat identity BRISQUE first, then DCP.

### 003 - exp003: FOG-only normalized local-contrast match to NIR (dcp+anchor off on FOG)  (2026-11-04)
- Result: valid=F, fog_brisque=46.3188, fog_niqe=15.1222, luma_ratio=0.9121, fog_t=0.914, sky_cast=0.0077
- Issue: contrast_f fell 0.321 -> 0.031 by epoch 3 while FOG t climbed to ~0.91, i.e. the NIR-contrast target was satisfiable at a mild t and did not force real dehazing. Non-fog t 0.877 < 0.9 (fires on rain/snow/lowlight) again, FOG t 0.914 > 0.9. fog_brisque 46.32 is worse than identity 34.05 and worse than 002 (44.29).
- Design fixes applied before the run: bound FogPair to tr_ds so --smoke subsets it (an inline FogPair('train') built a fresh full dataset and bypassed the 64-frame smoke subset); anchor_nf divided by nf.sum()*3 after already averaging channels (3x underweight) -> denominator is now nf.sum(); used CFG['lam_tv_t'] instead of a hardcoded 1e-2.
- Decision: STOP - 3 consecutive invalid runs (001, 002, 003) hits the loop stop rule. Live code reverted; the contrast implementation is archived in runs/003/code/.

### Direction change after runs 001-003: supervised on clear RGB
Date: 2026-11-06
Reason: all three weakly-supervised runs failed. Root cause is the absence of a clear-sky reference in IDD-AW for real fog. See NEXT_DIRECTION.txt for full diagnosis.
New plan: synthesize fog over clear RGB (BDD100K or IDD clear split), train supervised.
First check: does IDD-AW raw download contain a clear-weather split?
Result of check: No. IDD-AW raw train has only FOG/LOWLIGHT/RAIN/SNOW; the organized clean/ folder is NIR, not clear RGB. Downloaded BDD100K val (HF dronefreak weather+period mirrors), filtered weather=clear and timeofday=daytime -> 1764 images (1280x720) in C:\dehaze\data\bdd_clear_day.

### 004 - supervised clear-RGB: synth fog over BDD100K clear-daytime, alpha=0  (2026-11-06)
- Result: valid=F, fog_brisque=34.4263, fog_niqe=15.0803, luma_ratio=0.8057, fog_t=0.496, sky_cast=0.0264, probe=20.739/0.8381
- Issue: first run of the supervised direction. BRISQUE 34.43 is essentially identity (34.05) and probe PSNR 20.74 clears DCP's 19.60, so supervised synth-fog over clear RGB does learn real dehazing (unlike 001-003). Still INVALID: FOG t median 0.496 is 0.004 below the 0.5 floor, and non-fog t median 0.647 < 0.9 (RAIN 0.647, LOWLIGHT 0.701, SNOW 0.726), i.e. it dehazes aggressively on non-fog weather too.
- Data: 1764 BDD100K val frames, weather=clear & timeofday=daytime, resized to 256x256, in C:\dehaze\data\bdd_clear_day.
- Decision: REVERT the code (invalid run); results.tsv row kept. The supervised clear-RGB direction is confirmed and BRISQUE 34.43 (identity 34.05, gap 0.38) is the closest yet, but non-fog t 0.647 fires on rain/snow/lowlight so the run cannot count.
- Root cause (004): synthetic A was neutral grey, so the model learned to remove any atmospheric effect, not fog specifically. Real IDD-AW fog is warm/pink; BDD clear frames are neutral.
- Fix for 005: warm/pink A distribution in losses.py matching IDD-AW fog colour (r in [0.85,1.0], g in [0.70,0.88], b in [0.75,0.90]). The non-fog firing still needs a fog classifier gate or IDD-AW fog-only fine-tuning with non-fog negatives (t~1); that is beyond 005.
- Human must view runs/004/fig_fog_compare.png before any claim.

### 005 - supervised clear-RGB, warm/pink synthetic A matching IDD-AW fog  (2026-11-06)
- Result: valid=F, fog_brisque=33.4103, fog_niqe=14.9261, luma_ratio=0.8123, fog_t=0.482, sky_cast=0.025, probe=17.516/0.7975
- Effect of warm A vs 004: BRISQUE 34.43 -> 33.41 (below identity 34.05); probe PSNR 20.74 -> 17.52 (below DCP 19.60); non-fog t 0.647 -> 0.657 (unchanged); FOG monitor t 0.496 -> 0.482 (per-weather FOG 0.545 is in range).
- Issue: as predicted, warm A alone did not stop the non-fog firing; it mainly moved the colour prior. Still invalid on FOG t (0.482 < 0.5) and non-fog t (0.657 < 0.9). beats_identity is False because NIQE 14.93 > 14.01 even though BRISQUE is below identity.
- Decision: REVERT (invalid). 5 consecutive invalid runs; stop and report. Next idea needs human sign-off: a fog classifier gate, or IDD-AW fog-only fine-tuning with non-fog frames as negatives so t stays ~1 on rain/snow/lowlight.
- Human must view runs/005/fig_fog_compare.png.

### 006 - non-fog negative penalty, warm A (merged onto supervised base)  (2026-11-07)
- Base note: the handoff zip's 3 files were built on the weak-supervision scaffold (IDDawPair+NIR), not the 004/005 supervised code. With human approval I ported the intended change (NonFogDataset + lam_tneg penalty + CFG warm-A) onto the supervised ClearDataset base. Also added a per-epoch val non-fog t monitor (the zip had none) to apply the epoch-10 rule.
- Result: status=stopped_early at epoch 7 (identity, FOG t > 0.97), minutes=9.1, valid=F, fog_brisque=34.3469, fog_niqe=13.8308, luma_ratio=0.9971, fog_t=0.999, sky_cast=0.0002, probe=15.871/0.7238
- Trajectory: t_neg 0.050 -> 0.005 by ep7; val nf t 0.907 -> 1.000 by ep4; FOG t 0.797 -> 0.999 by ep5. The penalty did bind, but it raised t on ALL weather.
- Issue: the non-fog penalty is not selective. Applied from step 1 at lam_tneg=0.5 to the shared t-head, it dominates the synthetic-fog recon (fit on BDD clear, a different domain), so the easiest joint optimum is t~1 everywhere. FOG t 0.999 fails [0.5,0.9]. This is the opposite failure to 004/005 (which fired on non-fog), not a fix.
- Decision: REVERT (invalid). 3rd consecutive invalid in the supervised sub-series (004, 005, 006) -> STOP and report. No further runs without human direction. The epoch-10 lam_tneg=1.0 rule did not apply (FOG t was already too high by epoch 2).
- Human must view runs/006/fig_fog_compare.png.

### 007 - audit-fix bundle: synth_bdd identity calibration + mixed airlight + spatial bias + non-FOG monitor  (2026-11-27)
- Result: valid=T, fog_brisque=28.157, fog_niqe=10.6425, luma_ratio=0.8863, fog_t=0.883, sky_cast=0.008
- Issue: first valid run; beats identity (NIQE 10.64 < 14.01, BRISQUE 28.16 < 34.05) but not DCP BRISQUE 21.97; human visual check pending.
- Decision: KEEP - all guards pass and per-weather non-FOG median t is 0.993; code, README, and handoff context updated. Human to open runs/007/fig_fog_compare.png before any final visual claim.

### Verification after 007 key-compat shim (2026-11-27)
- check.py re-run after the `load_state_dict` key mapping change: CHECK OK, RTX 4060, 0.384M params, data path present.
- evaluate.py --tag 007 re-run after the key mapping change: verdict unchanged, valid=True, BRISQUE 28.157, NIQE 10.6425, FOG t 0.883.
- Decision: KEEP - source, checkpoint loading, and published metrics agree before push.

### 008 - cap post-ramp t/tv regularizer at 65% and add multi-scale gradient anchor (2026-11-28)
- Result: valid=T, fog_brisque=25.4033, fog_niqe=10.8257, luma_ratio=0.8632, fog_t=0.895, sky_cast=0.0338, probe=19.115/0.8306.
- Audit: best_probe fog_brisque=25.8081, fog_niqe=10.8766, luma_ratio=0.8645, fog_t=0.859, sky_cast=0.0239, probe=19.428/0.8339; fog t mean/median 0.712/0.718 and non-FOG min/median 0.549/0.989.
- Issue: BRISQUE and SSIM improved over 007 and all harness guards passed, but probe PSNR remains below the user target 20.8 and best_probe mean fog t 0.712 is marginally below the requested 0.72 floor. Last-checkpoint mean fog t 0.748 is inside the target band.
- Decision: KEEP as the best valid source snapshot; live source and `code/` were restored from `runs/008/code/`. Human visual check pending on `runs/008/fig_fog_compare.png`; no visual improvement is claimed from metrics alone.

### 009 - warm-start 70/30 synth-real adaptation with NIR-guided t consistency (2026-11-28)
- Result: status=stopped_early at epoch 7 (identity), minutes=11.1, valid=F, fog_brisque=33.5504, fog_niqe=13.7804, luma_ratio=0.9906, fog_t=0.994, sky_cast=0.0004, probe=18.183/0.8114.
- Audit: last checkpoint fog t mean/median 0.978/0.995 and non-FOG min/median 0.985/0.993.
- Issue: the NIR structure/gradient t proxy drove the shared t-head toward identity on real FOG frames; luma_ratio 0.9906 confirms almost no output change.
- Decision: REVERT (invalid). Results row retained; source not promoted.

### 010 - corrected fog-only contrast-ratio NIR adaptation (2026-11-28)
- Result: status=stopped_early at epoch 7 (identity), minutes=9.3, valid=F, fog_brisque=33.6592, fog_niqe=13.8873, luma_ratio=0.9863, fog_t=0.982, sky_cast=0.0006, probe=18.118/0.8158.
- Audit: last checkpoint fog t mean/median 0.970/0.983 and non-FOG min/median 0.973/0.982.
- Issue: replacing the NIR t proxy with a fog-only contrast ratio and a low-weight DCP term still produced the identity optimum; both fog and non-FOG t stayed near 1.
- Decision: REVERT (invalid). Results row retained; source not promoted.

### 011 - warm-start 70/30 adaptation with calibrated fog-only DCP t target (2026-11-28)
- Result: status=ok, minutes=14.6, valid=F, fog_brisque=32.2806, fog_niqe=13.5114, luma_ratio=0.9102, fog_t=0.832, sky_cast=0.0108, probe=16.882/0.8019.
- Audit: last checkpoint fog t mean/median 0.814/0.814 and non-FOG min/median 0.796/0.876.
- Issue: the fog-depth target band was reached, but the real-domain t target collapsed non-FOG transmission below the harness floor; probe PSNR and luma ratio also failed the user audit criteria.
- Decision: REVERT (invalid). Three consecutive invalid runs (009, 010, 011) hit the loop stop rule; live source and `code/` restored to Run 008.

### Verification after restoring Run 008 source (2026-11-28)
- Root `config.py`, `losses.py`, `model.py`, `train.py` and `code/*.py` were restored from `runs/008/code/`.
- check.py: CHECK OK, RTX 4060, 0.384M params, data path present; freeze.py --check: frozen files intact.
- Decision: KEEP Run 008 as the current source state; no commit or push made for Runs 008-011.

### 012 - fix collated is_fog, widen fog-only DCP target, warm-start run011 last (2026-11-28)
- Root cause confirmation: WeatherPair returns a bool label that DataLoader collates to a tensor, so Run 011's `isinstance(idx_batch[2], (list, tuple))` check dropped the real-fog mask and `dcp_real` stayed 0.0 for all 12 epochs.
- Fix: accept tensor labels in `train.py`, widen `_dcp_t_target` to [0.45, 0.92] with non-fog anchored to 1.0, set `lam_real_dcp=0.03`, keep 15 epochs, and initialize from `runs/011/last.pth` instead of the epoch-1-locked `best_probe.pth`.
- Smoke: bs2, status=ok, valid=T, `dcp_real=0.050/0.099`; non-FOG t 0.916/0.920 and fog_t 0.860/0.877 after only two epochs.
- Result: status=ok, minutes=17.9, valid=T, fog_brisque=30.3537, fog_niqe=12.5633, luma_ratio=0.9086, fog_t=0.845, sky_cast=0.0237, probe=18.218/0.7973.
- Trajectory: `dcp_real` 0.210 -> 0.195, non-FOG t 0.989 -> 0.997, training FOG t 0.897 -> 0.834; evaluation per-weather FOG t 0.795 and non-FOG 0.995-0.998.
- Issue: the silent `dcp_real` bug is fixed and guards pass, but BRISQUE regresses from Run 008 (25.4033 -> 30.3537), probe PSNR stays below the 20.8 target, and the result does not beat DCP. FOG t improved toward the requested band but did not reach the <0.78 telemetry target.
- Decision: REVERT (valid but not better than the best valid run). Results row and `runs/012/` retained; live source and `code/*.py` restored from `runs/008/code/`. No commit or push made.

### Run 012 visual review and ONNX/TensorRT readiness (2026-11-28)
- Human visual audit of `runs/012/fig_fog_compare.png` (provided as `fig_fog_compare_7.jpg`) is complete; `results.tsv` `human_review` changed from `pending` to `reviewed` for row 012 only.
- Visual result: neutral overcast skies, recovered asphalt/lane/vehicle/facade detail, plausible near/mid/far t ordering, conservative far-field clearing, and faint vertical scanline banding in Row 2's t map that is not visible in FP32 RGB output.
- Checkpoint rationale: `runs/012/last.pth` (Epoch 15) is designated the primary ONNX/TensorRT candidate over `best_probe.pth` (Epoch 3): real-domain `fog_t` 0.8340 vs 0.8571 and `t_cons` 0.0473 vs 0.0590 for a 0.22 dB synthetic probe trade-off.
- Export guardrails: static input shapes for the 64x64 bottleneck, inference-only RGB `forward(I)` graph, FP32 airlight/scattering inversion, and PyTorch/ONNX/TensorRT parity on a 50-frame IDD-AW slice before rollout. No export or TensorRT benchmark has been run yet.
- New limitations logged: post-Epoch-9 `dcp_real` rebound (0.1753 -> 0.1947), subtle t banding, synthetic-to-real metric inversion, conservative horizon haze, training-time RGB-NIR calibration sensitivity, and missing FADE/detection-mAP/TensorRT benchmarks.

### Documentation consistency pass and GitHub sync (2026-11-28)
- Marked `WRITEUP.md` as a historical Runs 001-006 draft and pointed current review/deployment status to `RESEARCH_REPORT.md` sections 10-11.
- Updated `PROJECT_CONTEXT.md` with the active repo/data paths, Run 008 live source snapshot, valid Runs 007/008/012, completed Run 012 review, and pending Run 012 parity benchmarks.
- Scoped stale `RESEARCH_REPORT.md` conclusions to the original runs and corrected `human_review` wording: Run 012 is `reviewed`, other rows remain pending.
- Added untracked harness scripts, config files, and run metadata/figures/code snapshots to the repository while keeping `.pth`, `.onnx`, `.engine`, data, and caches ignored.

### Filesystem cleanup (2026-11-28)
- Created `docs/` and `tools/`; moved reports/handoff notes into `docs/` and helper scripts into `tools/`.
- Kept the frozen harness, active entrypoints, results table, and config/instruction files at the repo root because `freeze.py` validates exact root paths.
- Moved `fig_proxy.json` to `artifacts/` and updated `tools/export.py`, `tools/backup.cmd`, and `tools/setup_windows.cmd` to resolve paths from the repository root.
- Updated `README.md`, `AGENTS.md`, `OPENCODE_INSTRUCTIONS.txt`, `PROJECT_CONTEXT.md`, `RESEARCH_REPORT.md`, and `WRITEUP.md` for the new layout. No experiment code or run records changed.

### Public repository cleanup (2026-11-28)
- Kept every root `.py` script, `baseline.json`, and `FROZEN.sha256` at the repo root; moving them would break `ROOT = Path(__file__).resolve().parent`, flat top-level imports, and `python freeze.py --check`.
- Untracked `AGENTS.md`, `OPENCODE_INSTRUCTIONS.txt`, and `opencode.json` with `git rm --cached`; local copies remain for OpenCode and are ignored by the root `.gitignore`.
- Ignored and untracked heavy binaries (`runs/**/*.pth`, `runs/**/*.pt`, `*.pth`, `*.pt`, `*.onnx`, `*.engine`, `*.plan`) while keeping local model files intact.
- Verified the root `code/` files were byte-identical to the active root scripts and to `runs/008/code/`; removed the redundant root `code/` folder so the root scripts are the single source of truth. Per-run code snapshots under `runs/` remain.

### Repository bloat and documentation sync (2026-11-29)
- Replaced `.gitignore` with the deduplicated rule set and added `runs/**/real_ep*.png`, `runs/**/export/`, `runs/smoke/`, and `runs/EXP006_INSTRUCTIONS.txt` so intermediate grids, generated exports, and scratch instructions stay local.
- Untracked 71 intermediate `real_ep*.png` grids and the `runs/smoke/` folder with `git rm --cached`; local copies remain intact. Kept `fig_fog_compare.png`, metrics/verdict/history JSON, train logs, and per-run `code/` snapshots tracked.
- Updated `README.md`, `WRITEUP.md`, `PROJECT_CONTEXT.md`, and `RESEARCH_REPORT.md` so gitignored checkpoints/ONNX are described as locally generated via `python tools/export.py <tag>`, and clarified that edge inference is RGB-only with no NIR sensor or stereo calibration required.
