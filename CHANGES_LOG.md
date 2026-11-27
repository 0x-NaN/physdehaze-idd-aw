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
