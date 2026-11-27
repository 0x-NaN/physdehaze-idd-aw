# Physics-Constrained Dehazing on IDD-AW: A Negative Result with Failure-Mode Analysis

Technical report. All Phase 2 numbers are taken from `results.tsv`, the per-run `metrics.json`/`verdict.json`/`history.json`, and `baseline.json`. Phase 1 numbers are the Kaggle T4 values supplied in the write-up request; V3's NIQE and FOG t were cross-checked against the saved logs.

## 1. Project summary

This project attempted single-image fog removal on IDD-AW RGB frames with a 0.38M-parameter physics-constrained network, PhysDehazeNetV3, that predicts transmission `t` and airlight `A` and derives the restored image analytically as `J = (I - A(1-t)) / t`. IDD-AW provides FOG/LOWLIGHT/RAIN/SNOW RGB frames and co-registered NIR, but no paired foggy/clear RGB ground truth, so success was measured with no-reference metrics (NIQE, BRISQUE), a synthetic probe against NIR, and physical validity guards. Nine runs were completed across two phases: three weakly supervised Kaggle T4 runs (V1, V2, V3) and six RTX 4060 runs, the last three of which trained supervised on synthetic fog composited over 1,764 clear daytime BDD100K frames. The best synthetic probe was run 004 at 20.739 dB / 0.8381 PSNR/SSIM, comparable to classical DCP at 19.596 dB / 0.8558 on the same probe, and the fog detector responded on real IDD-AW frames (`fog_t` 0.496 in run 004). The exported primary qualitative checkpoint, run 005, reached 17.516 dB / 0.7975 on that probe, below DCP's 19.596 dB. Real-fog dehazing was nevertheless not demonstrated: no run passed the validity guards, no valid run beat identity BRISQUE (34.045), and no run beat DCP on real fog (NIQE 9.7995 / BRISQUE 21.9719).

## 2. Model architecture

`model.py` defines `PhysDehazeNetV3` with a fixed contract: `build()` returns a module whose `forward(I)` accepts `(B, 3, 256, 256)` in `[0, 1]` and returns `(J, t, A, t_logits, A_logits)`, with no custom operations so the graph remains ONNX-exportable. The physics branch does not decode `J` directly; it predicts the two physical quantities and applies the image-formation inversion `J = (I - A(1-t)) / t`.

The encoder is two convolutional layers at full resolution followed by two stride-2 downsampling convolutions, producing a 64×64×96 feature map. That map is flattened to 4,096 tokens of dimension 96 and passed through a transformer bottleneck of two `TBlock`s, each combining multi-head self-attention (four heads, batch-first) with a layer-normalised MLP (96→192→96) and residual connections. The decoder upsamples the 64×64 features by a bilinear factor of four, fuses them with a skip connection from the first encoder stage, and applies a 3×3 convolution.

Two heads sit on the fused 256×256×48 features. `head_t` is a 3×3 convolution to one channel; its logits are mapped by `t = 0.1 + 0.9 · sigmoid(·)`, bounding transmission to `[0.1, 1.0]`. `head_A` is adaptive average pooling to 1×1, a linear layer to three channels, and `A = 0.5 + 0.5 · sigmoid(·)`, bounding airlight to `[0.5, 1.0]`. The bounded heads matter: the earlier unscaled sigmoid heads saturated, gradients through them vanished, and the model collapsed to identity. The final parameter count is 0.38M. The notebook-reported T4 numbers were 16.3 ms latency, 61 FPS, and 133 MB peak VRAM; they were not reproduced on a T4. A local benchmark of the run 005 checkpoint on the RTX 4060 Laptop GPU measured 10.51 ms / 95.1 FPS / 86.7 MB peak VRAM at batch 1 in FP32, and 10.60 ms / 94.4 FPS / 79.6 MB peak VRAM with FP16 autocast; batched FP16 reached 234.8-246.7 FPS at batch 4-16 with 287-1118 MB peak VRAM. The analytic estimate is 16.0G MACs (32.0G FLOPs) per 256x256 frame, dominated by the two 4096-token attention blocks. An ONNX graph for run 005 was exported and checked against the PyTorch model (max abs diff 2.32e-06); Jetson benchmarks not yet run.

## 3. Baselines

The reference numbers below are the 154-frame IDD-AW FOG validation split recorded in `baseline.json` (`n_fog: 154`).

| method | FOG NIQE | FOG BRISQUE | probe PSNR | probe SSIM |
|---|---|---|---|---|
| identity | 14.0129 | 34.045 | 9.118 | 0.5057 |
| classical DCP | 9.7995 | 21.9719 | 19.596 | 0.8558 |

Classical DCP is the stronger baseline on both no-reference metrics, but the project log records magenta and red sky halos on dense IDD-AW fog, and `baseline.json` records `sky_cast` 0.142 against a guard limit of 0.15. NIQE and BRISQUE can therefore reward contrast artifacts rather than genuine restoration, which is why the evaluation harness applies validity guards and why a better number alone does not count as an improvement. The identity probe of 9.118 dB / 0.5057 SSIM sets the floor below DCP's 19.596 dB / 0.8558.

## 4. Phase 1: Kaggle T4 experiments (weakly supervised, NIR-guided)

These runs ran before the local RTX loop and are not in `results.tsv`. FOG BRISQUE was not recorded for any of them; V1's FOG NIQE was not recorded either.

| Run label | Probe PSNR | Probe SSIM | FOG NIQE | FOG BRISQUE | FOG t median | Notes |
|---|---|---|---|---|---|---|
| V1 (RGB->NIR) | 18.60 | 0.7175 | not recorded | not recorded | 1.000 | Identity on real fog; task was RGB->NIR translation, not dehazing |
| V2 (PhysDehazeNet, fixed haze) | 24.47 | 0.905 | 8.98 | not recorded | 1.000 | Identity on real fog; probe used fixed row-only haze pattern |
| V3 (randomized haze, EMA) | 20.86 | 0.785 | 14.84 | not recorded | 0.750 | First real-fog response; over-dark, red cast; unbounded dark-channel loss |

### V1: RGB-to-NIR translation

The first notebook trained the network to translate RGB into NIR. Its probe numbers (18.60 dB / 0.7175) look like learning, but they measure a different task: the target was NIR, so the model learned RGB-to-NIR mapping, not fog removal. On real fog frames the transmission median stayed at 1.000, which is identity. The failure is a specification failure, not an optimisation failure: no loss on that target can produce a dehazed RGB image.

### V2: PhysDehazeNet with fixed haze

Switching to the physics model and deriving `J` analytically fixed the wrong-target problem, and the probe rose to 24.47 dB / 0.905, but the probe haze depended only on image row. The network could therefore learn "top of the image is hazy" without learning haze, and on real frames the transmission median was 1.000 on every weather type, including the 98 FOG frames used at that stage. The bounded heads had not yet been introduced; the airlight logit mean was 6.67, the sigmoid heads were saturated, and gradients through them were effectively zero. V2 established that a high probe score on a structured synthetic pattern is not evidence of dehazing.

### V3: randomized haze with EMA

Randomizing the depth field and noise on the haze map removed the row shortcut, and EMA plus cosine decay stabilised the probe. V3 produced 20.86 dB / 0.785 and, for the first time, real fog moved: FOG t median fell to 0.75 and `A` was about 0.98. The direction was wrong. Restored frames were over-dark with a red cast, trees crushed to black, and the sky blown; the unbounded dark-channel loss kept falling while the image got worse. FOG NIQE moved from 13.69 to 14.84, worse than identity. V3 is the first run in which the model was not identity, and it is also the clearest demonstration that a falling loss can coincide with a worse image.

### Phase 1 summary

Phase 1 established three things. First, a fog detector trained with synthetic haze transfers to real IDD-AW frames: V3 moved the FOG transmission median from 1.000 to 0.750. Second, the analytic `J` derivation combined with bounded sigmoid heads removes the saturated `t = A = 1` solution that made V1 and V2 identity models; the derived `J` is not `I` in V3. Third, and decisively, none of the Phase 1 runs had supervision on real fog. V3 exposed the fog but pushed the image in the wrong direction, and the unbounded dark-channel term rewarded that. The remaining gap is real-fog supervision, not architecture. Because V1 and V2 were evaluated on the earlier 98-frame FOG set recorded in `CHANGES_LOG.md`, their NIQE values are not strictly comparable to the 154-frame T4 baseline of identity 14.0129 / DCP 9.7995.

## 5. Phase 2: RTX 4060 experiments (supervised on clear RGB)

Runs 001-003 predate the supervised pivot and use the weakly supervised objective in the final scaffold (`losses.py`): synthetic haze on NIR for a paired warm-up, then unpaired terms on real RGB (edge structure versus NIR, a dark-channel hinge, a brightness anchor, colour cast, a range penalty, a logit penalty, and a synthetic-haze consistency term). Runs 004-006 use the supervised objective: synthetic fog is composited over 1,764 clear daytime BDD100K frames and the network is trained against the known `t` and clean `J`.

The validity harness rejects a run whose FOG transmission median leaves `[0.5, 0.9]` or whose non-fog transmission median falls below `0.9`. All six runs below failed at least one of those conditions.

### Run 001: base configuration on RTX 4060

Hypothesis: the `hpc-idd_ef1a27` configuration, previously untested, is a stable starting point on the laptop GPU. The run produced FOG NIQE 15.6919, FOG BRISQUE 48.3438, probe 22.708 dB / 0.8042, `fog_t` 0.906, and non-fog t 0.869 (minimum over RAIN 0.869, SNOW 0.889, LOWLIGHT 0.917). It is invalid: `verdict.json` reports "FOG t median 0.906 outside [0.5,0.9]" and "non-fog t median 0.869 < 0.9 (fires on rain/snow/lowlight)". The transmission was effectively weather-agnostic at roughly 0.87-0.91 across all four conditions, and BRISQUE 48.3438 was far worse than identity 34.045. Decision: REVERT. The log records a STOP for human review and explicitly rejects tuning weights to pass guards.

### Run 002: weather-supervised transmission separation

Hypothesis: driving non-fog transmission toward 1 and FOG transmission to 0.85 or below would separate fog from the other atmospheric conditions. FOG NIQE 14.6832, FOG BRISQUE 44.288, probe 21.686 dB / 0.8072, `fog_t` 0.901, non-fog t 0.943 (SNOW 0.943, RAIN 0.944, LOWLIGHT 0.968). The separation worked on non-fog weather, which all cleared the 0.9 floor, but FOG t remained 0.901, one thousandth above the ceiling, and BRISQUE 44.288 stayed far above identity 34.045. The `verdict.json` reason is "FOG t median 0.901 outside [0.5,0.9]". Decision: REVERT. The log records a STOP and rejects changing the dark-channel or weather weights to pass the guard.

### Run 003: FOG-only normalized local-contrast match to NIR

Hypothesis: on FOG frames only, drop the dark-channel and brightness terms and match the normalized local contrast of `J` to NIR, with the sky guard retained. FOG NIQE 15.1222, FOG BRISQUE 46.3188, probe 21.861 dB / 0.8046, `fog_t` 0.914, non-fog t 0.877 (RAIN 0.877, SNOW 0.878, LOWLIGHT 0.918). The contrast term collapsed from 0.321 to 0.031 by epoch 3 while FOG t climbed to about 0.91, which shows the NIR-contrast target was satisfiable at a mild transmission and did not force real dehazing. `verdict.json` reports both "FOG t median 0.914 outside [0.5,0.9]" and "non-fog t median 0.877 < 0.9". Decision: REVERT. This was the third consecutive invalid run, which hit the loop stop rule; the live code was restored.

### Run 004: supervised clear-RGB, neutral airlight

Hypothesis: synthetic fog over clear RGB supplies a real image pair, so supervised training should learn fog removal rather than a proxy. FOG NIQE 15.0803, FOG BRISQUE 34.4263, probe 20.739 dB / 0.8381, `fog_t` 0.496, non-fog t 0.647 (RAIN 0.647, LOWLIGHT 0.701, SNOW 0.726). This was the first run with a real dehazing signal: BRISQUE 34.4263 is essentially identity 34.045, and probe PSNR 20.739 cleared DCP's 19.596. It is still invalid: `verdict.json` reports "FOG t median 0.496 outside [0.5,0.9]" and "non-fog t median 0.647 < 0.9", so the model dehazed aggressively on rain, snow, and low light as well. Decision: REVERT. The log identifies the neutral grey synthetic airlight as the cause: the model learned to remove any atmospheric effect, not fog specifically.

### Run 005: supervised clear-RGB with warm/pink airlight

Hypothesis: real IDD-AW fog is warm/pink while the BDD clear frames are neutral, so sampling synthetic airlight from `r ∈ [0.85, 1.0]`, `g ∈ [0.70, 0.88]`, `b ∈ [0.75, 0.90]` should move the colour prior toward fog. FOG NIQE 14.9261, FOG BRISQUE 33.4103, probe 17.516 dB / 0.7975, `fog_t` 0.482, non-fog t 0.657 (RAIN 0.657, LOWLIGHT 0.708, SNOW 0.743). Warm airlight lowered BRISQUE below identity (33.4103 versus 34.045) but raised NIQE above identity (14.9261 versus 14.0129), so `beats_identity` is false because both metrics must improve, and probe PSNR fell below DCP (17.516 versus 19.596). The run is invalid on "FOG t median 0.482 outside [0.5,0.9]" and "non-fog t median 0.657 < 0.9"; the non-fog firing was unchanged from run 004 (0.647 to 0.657). Decision: REVERT. Warm airlight moved the colour prior but did not fix selectivity, and it reduced synthetic fidelity.

### Run 006: non-fog negative penalty on the shared head

Hypothesis: penalizing transmission below 0.95 on real non-fog frames would teach the shared head to leave rain, snow, and low light alone. FOG NIQE 13.8308, FOG BRISQUE 34.3469, probe 15.871 dB / 0.7238, `fog_t` 0.999, non-fog t 0.999 (all four weather medians 0.999). Stopped early at epoch 7 by the fog-identity guard (FOG t > 0.97; 0.973 by epoch 2, guards activate at epoch 7); the epoch-10 `lam_tneg` rule was not reached. The `resume` flag exists in `train.py` but does not apply to this stop. The penalty did bind: the non-fog term fell from 0.0504 to 0.0046 and the monitored non-fog transmission rose from 0.9067 to 1.000 by epoch 4. It also raised FOG transmission from 0.7965 to 0.999 by epoch 5, collapsing the model to identity for every weather. `verdict.json` reports "FOG t median 0.999 outside [0.5,0.9]". Decision: REVERT. This was the third consecutive invalid run in the supervised sub-series, so the loop stopped. The log explains the mechanism: the only real-domain gradient available to the shared head was "raise `t`", while the fog-positive gradient lived in the synthetic BDD domain, so the cheapest joint optimum was identity on real IDD-AW.

### Phase 2 summary

| run | FOG NIQE | FOG BRISQUE | probe PSNR | probe SSIM | fog_t | non-fog t | valid |
|---|---|---|---|---|---|---|---|
| 001 | 15.6919 | 48.3438 | 22.708 | 0.8042 | 0.906 | 0.869 | False |
| 002 | 14.6832 | 44.288 | 21.686 | 0.8072 | 0.901 | 0.943 | False |
| 003 | 15.1222 | 46.3188 | 21.861 | 0.8046 | 0.914 | 0.877 | False |
| 004 | 15.0803 | 34.4263 | 20.739 | 0.8381 | 0.496 | 0.647 | False |
| 005 | 14.9261 | 33.4103 | 17.516 | 0.7975 | 0.482 | 0.657 | False |
| 006 | 13.8308 | 34.3469 | 15.871 | 0.7238 | 0.999 | 0.999 | False |

`non-fog t` is the minimum of the RAIN, SNOW, and LOWLIGHT medians in `per_weather_t`. `fog_t` is the run-level `fog_t` field. The per-weather FOG medians were 0.850 (001), 0.872 (002), 0.875 (003), 0.521 (004), 0.545 (005), and 0.999 (006).

### Figures

Each Phase 2 run wrote a comparison figure.

| run | figure | note |
|---|---|---|
| 001 | `runs/001/fig_fog_compare.png` | exists |
| 002 | `runs/002/fig_fog_compare.png` | exists |
| 003 | `runs/003/fig_fog_compare.png` | exists |
| 004 | `runs/004/fig_fog_compare.png` | exists |
| 005 | `runs/005/fig_fog_compare.png` | exists |
| 006 | `runs/006/fig_fog_compare.png` | exists; metrics indicate an identity output (`fog_t` 0.999, `luma_ratio` 0.9971) |

Figures exist for runs 001-006; Phase 1 figures are not in this repository. Human visual review is complete for runs 004, 005, and 006: run 005 is the best qualitative checkpoint, with run 006 retained as the identity-collapse contrast figure. Run 005 preserves more shadow and asphalt detail than run 004 while matching its haze removal and avoiding DCP's magenta sky cast; sky clipping remains. This is a human selection and does not change the recorded guard verdicts (run 005 remains `valid=False`: FOG t 0.482, non-fog t 0.657). The full reasoning is in `REASONING.md`.

## 6. Failure mode taxonomy

The nine runs fall into three failure modes. They are distinct: the first is a supervision-signal problem, the second is a domain-transfer problem, and the third is an architectural conflict.

The first mode, proxy-loss gaming, covers runs 001-003. With no clear-sky reference, every weakly supervised term had a degenerate optimum that did not require removing haze. The dark-channel hinge rewarded global dimming once the target was met; the brightness anchor opposed brightening; the normalized local-contrast term was scale-invariant; edge matching against NIR was nearly satisfied by the input; and the self-consistency term was exactly satisfied by identity. The losses therefore fell while the images got worse: BRISQUE was 48.3438, 44.288, and 46.3188 in runs 001-003, all worse than identity 34.045. Weather separation in run 002 fixed the non-fog side (RAIN 0.944, SNOW 0.943, LOWLIGHT 0.968) but left FOG t at 0.901, and the FOG-only contrast target in run 003 collapsed from 0.321 to 0.031 by epoch 3 without forcing real dehazing. This mode is a property of the objective, not of the optimiser: any loss that can be reduced by dimming or by returning the input will be.

The second mode, the synthetic-to-real domain gap, covers runs 004-005. Compositing fog over clear BDD frames supplies a genuine image pair, and the probe confirms the model learned the synthetic task: 20.739 dB / 0.8381 in run 004 and 17.516 dB / 0.7975 in run 005, against DCP's 19.596 dB / 0.8558. On real IDD-AW frames, however, the same head fired on every atmospheric condition. Non-fog transmission was 0.647 in run 004 and 0.657 in run 005, far below the 0.9 floor, while FOG transmission sat at 0.496 and 0.482, marginally below the 0.5 floor. Warm/pink airlight in run 005 lowered real-fog BRISQUE to 33.4103, below identity, but it raised NIQE to 14.9261 and dropped probe PSNR to 17.516. The model can remove fog it was trained to remove; it cannot tell fog from rain, snow, or low light, because the negative examples and the positives live in different domains.

The third mode, shared-head domain conflict, covers run 006. Adding a penalty `ReLU(0.95 - t)` on real non-fog frames to the same transmission head, from the first training step and at weight 0.5, gave the model exactly one real-domain gradient: raise `t`. The fog-positive supervision remained synthetic. The result was a monotone collapse to identity on all real frames: non-fog transmission rose from 0.9067 to 1.000 by epoch 4, FOG transmission from 0.7965 to 0.999 by epoch 5, and the run stopped at epoch 7. NIQE 13.8308 is below identity 14.0129, but `luma_ratio` 0.9971 and FOG t 0.999 show the output is the input. This mode is not a threshold-tuning problem; it is the structure of a single shared head asked to satisfy synthetic positives and real negatives at once, and it trades one guard failure for another.

## 7. Conclusions

The physics-constrained architecture is sound on synthetic data. Run 004 reached 20.739 dB / 0.8381 probe PSNR, comparable to classical DCP at 19.596 dB / 0.8558 on the same probe, using 0.38M parameters and the analytic inversion `J = (I - A(1-t)) / t`. The primary qualitative checkpoint and exported model, run 005, reached 17.516 dB / 0.7975 on the same probe, below DCP's 19.596 dB; its selection rests on human visual review rather than synthetic fidelity. The fog detector also transfers to real IDD-AW frames: transmission fell out of the identity regime in runs 004 and 005, with run-level `fog_t` 0.496 and 0.482 and FOG-only medians 0.521 and 0.545 respectively. Those values are inside or immediately below the guard band and show that the model responds to real fog rather than copying the input.

Real-fog image quality improvement was not demonstrated. No run passed the validity guards. No valid run beat identity on real fog BRISQUE (34.045); the only run below that value, run 005 at 33.4103, was invalid, had NIQE 14.9261 above identity 14.0129, and had probe PSNR 17.516 below DCP 19.596. No run came close to DCP's real-fog NIQE 9.7995 / BRISQUE 21.9719 with valid guards. The claim supported by these nine runs is a negative result: the architecture can fit synthetic fog, but the training signals available here cannot make it selective on real atmospheric weather.

The root cause has two parts. IDD-AW has no paired foggy/clear RGB ground truth, so every weakly supervised signal can be satisfied without dehazing. And the only clear RGB available for supervised compositing, BDD100K daytime clear frames, is in a different domain from IDD-AW atmospheric frames, so the model learns the synthetic fog distribution and, when pushed by a real-domain negative term, collapses to identity on real fog. The three failure modes are the observable consequences of those two constraints.

The remaining limitations are practical rather than architectural. No run passed the guards, so no result can be presented as a validated real-fog improvement, and no-reference metrics alone cannot establish one. Run 006 stopped early at epoch 7 by the identity guard, so its epoch-10 weight change was never relevant. The T4 latency, FPS, and VRAM figures remain reported notebook values and were not reproduced on a T4; the RTX 4060 numbers in section 2 are local measurements of the run 005 checkpoint. Jetson benchmarks not yet run, including the FP16-versus-FP32 output comparison. Human visual review of the comparison figures is complete for runs 004, 005, and 006, with run 005 selected as the primary qualitative checkpoint; `human_review` in `results.tsv` remains "pending" for every row because the append-only log was not modified.

## 8. Future directions

The first direction is a weather-selective transmission head. A lightweight binary fog classifier would gate the dehazing branch, applying identity to non-fog frames by construction rather than by a penalty on a shared head. This resolves the shared-head domain conflict structurally: fog positives and real non-fog negatives would update different paths, so the real-domain "raise `t`" gradient that collapsed run 006 could not leak onto real fog frames. The existing 0.38M-parameter trunk and the `J` inversion are reusable; the change is in routing, not in a loss weight.

The second direction is real-domain fog supervision. Paired foggy/clear RGB data, whether from an existing paired dataset such as RESIDE or DENSE-HAZE, or rendered from depth maps, would address the synthetic-to-real gap by putting the positive examples in the same domain as the evaluation frames. The current architecture and evaluation harness can be reused as-is, and the guards remain necessary because no-reference metrics still reward contrast artifacts. The point of this direction is not a larger synthetic set; it is supervision drawn from the real fog distribution.

The third direction is NIR-guided contrast supervision on real fog. Rather than compositing fog over clear RGB, this approach would use the real IDD-AW fog frames and treat NIR as a contrast proxy, which keeps the supervision in the real domain. It requires a contrast loss that is not invariant to global dimming, because the run 003 contrast term collapsed while transmission stayed near identity; the loss must be able to distinguish a contrast change caused by dehazing from one caused by uniformly scaling the image down. This direction addresses the proxy-gaming failure mode directly and complements the first two.

A parameter budget below 10M is reasonable for edge deployment but is not sufficient on its own. Published dehazing models under that budget can still be compute-heavy: FFA-Net has 4.46M parameters but about 287.8G FLOPs at 256x256, while GridDehazeNet has 0.96M parameters and about 21.49G FLOPs. Our model has 0.38M parameters and an estimated 16.0G MACs (32.0G FLOPs), with most of the cost in the two 4096-token attention blocks. Future edge-facing changes should therefore minimise MACs and memory traffic, not just parameter count, and should be validated with Jetson FP16-versus-FP32 output comparisons.

## 9. Experiment log (append-only table)

| phase | run_id | description | brisque | niqe | probe_psnr | fog_t | valid | decision |
|---|---|---|---|---|---|---|---|---|
| Phase 1 (Kaggle T4) | V1 | RGB->NIR translation | — | — | 18.60 | 1.000 | — | — |
| Phase 1 (Kaggle T4) | V2 | PhysDehazeNet, fixed row-only haze | — | 8.98 | 24.47 | 1.000 | — | — |
| Phase 1 (Kaggle T4) | V3 | randomized haze, EMA | — | 14.84 | 20.86 | 0.750 | — | — |
| Phase 2 (RTX 4060) | 001 | base: hpc-idd_ef1a27 params on RTX 4060 | 48.3438 | 15.6919 | 22.708 | 0.906 | False | REVERT |
| Phase 2 (RTX 4060) | 002 | weather-supervised t separation (non-FOG t->1, FOG t<=0.85) | 44.288 | 14.6832 | 21.686 | 0.901 | False | REVERT |
| Phase 2 (RTX 4060) | 003 | FOG-only normalized local-contrast match to NIR | 46.3188 | 15.1222 | 21.861 | 0.914 | False | REVERT |
| Phase 2 (RTX 4060) | 004 | supervised clear-RGB, neutral airlight | 34.4263 | 15.0803 | 20.739 | 0.496 | False | REVERT |
| Phase 2 (RTX 4060) | 005 | supervised clear-RGB, warm-pink airlight | 33.4103 | 14.9261 | 17.516 | 0.482 | False | REVERT |
| Phase 2 (RTX 4060) | 006 | non-fog negative penalty, warm airlight | 34.3469 | 13.8308 | 15.871 | 0.999 | False | REVERT |

Phase 1 decisions and validity were not recorded in the files; the "—" entries are missing values, not zeroes. Phase 1 BRISQUE was not recorded for any run. Figure files exist for Phase 2 only: `runs/001/fig_fog_compare.png` through `runs/006/fig_fog_compare.png`; Phase 1 figures are not in this repository. Human visual review is complete for runs 004, 005, and 006 (run 005 selected, run 006 retained as the identity-collapse example), and `human_review` in `results.tsv` is "pending" for every row because the append-only log was not modified.
