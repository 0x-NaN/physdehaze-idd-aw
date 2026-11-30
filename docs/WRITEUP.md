# Physics-Constrained Dehazing on IDD-AW: A Documented Negative Result

**Status:** historical research-prototype write-up dated 2026-11-07; scope: runs 001-006 only.
All numbers below come from the frozen harness (`evaluate.py`) on the 154-frame IDD-AW FOG
validation split. Human visual review was **pending** when this draft was written; current
review status, Runs 007-012, and the present deployment assessment are in `RESEARCH_REPORT.md`
sections 10-11.

---

## Abstract

We train PhysDehazeNet, a 0.38M-parameter network that predicts transmission `t` and airlight
`A` and derives the restored image analytically as `J = (I - A(1-t)) / t`, on IDD-AW real fog.
Because IDD-AW has no clear-sky RGB ground truth, we run six experiments under two supervision
regimes: weakly supervised proxy losses (runs 001-003) and supervised training on synthetic fog
composited over 1,764 clear daytime BDD100K frames (runs 004-006, including a warm/pink airlight
prior and a non-fog negative penalty). On a synthetic probe the supervised model reaches
**20.7 dB / 0.838 PSNR/SSIM** (run 004), comparable to classical dark-channel prior
(**19.6 dB / 0.856**). No run passes the project validity guards and none beats DCP on real fog
(DCP NIQE 9.80 / BRISQUE 21.97). We document three distinct failure modes, each with a
mechanistic explanation, and identify a **weather-selective transmission head (fog gate)** as the
architectural fix. This is a negative result with a clear diagnosis, not a dehazing success.

---

## 1. Problem and motivation

Real-world single-image dehazing lacks paired clear-sky ground truth. IDD-AW provides RGB frames
under FOG / RAIN / SNOW / LOWLIGHT, with NIR as the only co-registered modality; it provides
**no foggy/clear RGB pair**. Every metric available is therefore either no-reference
(NIQE, BRISQUE) or a synthetic-vs-NIR proxy (probe PSNR/SSIM), and both are gameable:
classical DCP scores NIQE 9.80 / BRISQUE 21.97 while visibly saturating the sky
(`sky_cast` 0.142, `luma_ratio` 0.733). The objective of this study was not to raise a number but
to find a change that genuinely helps real fog frames, enforced by physical/colour guards.

## 2. Architecture

Image formation is `I = J·t + A·(1-t)`, inverted analytically:

```
J = (I - A(1 - t)) / t,     t clamped to >= 0.1
```

The network predicts `t` (via logits) and a scalar/field airlight `A`; `J` is derived, so the
decoder is replaced by one division and the parameter count stays at **0.38M**. NIR is used only
as a training-time auxiliary signal (edge/consistency), never at inference. The module is
ONNX-exportable by contract: `build()` returns a module and `forward(I)` returns
`(J, t, A, t_logits, A_logits)` with no custom ops.

## 3. Experimental protocol

- **Data.** IDD-AW, 256×256: 3,430 train / 475 val pairs; validation FOG = 154 frames.
  Non-fog pool (RAIN 1,062 + SNOW 651 + LOWLIGHT 684) used as negatives where noted.
- **Clear reference.** 1,764 clear daytime BDD100K frames (1280×720) for synthetic-fog
  supervision in runs 004-006. Synthetic fog: `J·t + A(1-t)` with randomized `t`, `A`.
- **Validity guards** (never edited; run is INVALID if any fails):
  `luma_ratio ∈ [0.60, 1.05]`, `FOG t ∈ [0.50, 0.90]`, `non-FOG t ≥ 0.90`,
  `sky_cast ≤ 0.15`.
- **Metric definitions.** `beats_identity` requires NIQE **and** BRISQUE below identity;
  `beats_dcp` requires validity **and** both below DCP. Metrics: NIQE, BRISQUE (lower better);
  probe PSNR/SSIM vs NIR (higher better); `luma_ratio` (J/I brightness); `sky_cast`.
- **Entry point.** Only `run_exp.py` was used; each run archives its code in `runs/<id>/code/`.

## 4. Results

**Baselines** (154 FOG frames):

| method | NIQE | BRISQUE | probe PSNR | probe SSIM | luma_ratio | sky_cast |
|---|---|---|---|---|---|---|
| identity | 14.0129 | 34.0450 | 9.118 | 0.5057 | 1.0000 | 0.000 |
| classical DCP | **9.7995** | **21.9719** | **19.596** | **0.8558** | 0.7333 | 0.142 |

**Six runs** (all invalid; lower NIQE/BRISQUE better, higher probe better):

| id | training signal | ep | min | NIQE | BRISQUE | probe PSNR | probe SSIM | FOG t | non-FOG t | luma | sky |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 001 | weak-sup base (`hpc-idd_ef1a27`) | 25 | 76.3 | 15.6919 | 48.3438 | 22.708 | 0.8042 | 0.906 | 0.869 | 0.873 | 0.008 |
| 002 | weather-supervised t separation | 25 | 75.8 | 14.6832 | 44.2880 | 21.686 | 0.8072 | 0.901 | 0.943 | 0.897 | 0.000 |
| 003 | FOG local-contrast match to NIR | 25 | 76.7 | 15.1222 | 46.3188 | 21.861 | 0.8046 | 0.914 | 0.877 | 0.912 | 0.008 |
| 004 | supervised BDD synth fog, neutral A | 25 | 17.1 | 15.0803 | 34.4263 | **20.739** | **0.8381** | 0.496 | 0.647 | 0.806 | 0.026 |
| 005 | + warm/pink airlight A | 25 | 19.2 | 14.9261 | **33.4103** | 17.516 | 0.7975 | 0.482 | 0.657 | 0.812 | 0.025 |
| 006 | + non-fog penalty, shared t-head | 7 | 9.1 | 13.8308 | 34.3469 | 15.871 | 0.7238 | 0.999 | 0.999 | 0.997 | 0.000 |

`non-FOG t` is the harness's non-fog transmission statistic (fail if < 0.90); `min` = minutes.
The identity NIQE of run 006 (13.83) is a **metric artifact**: t ≈ 1 everywhere
(`mean|J−I| = 0.0018`), i.e. the output is the input.

**Input-vs-output difference** (objective proxy for "visually different"; 154 FOG frames):

| run | mean abs(J − I) | luma_ratio | rms-contrast ratio | FOG t median |
|---|---|---|---|---|
| 004 | 0.1215 | 0.8197 | 1.2471 | 0.5003 |
| 005 | **0.1228** | 0.8283 | 1.2412 | 0.4837 |
| 006 | 0.0018 | 0.9970 | 1.0050 | 0.9993 |

004 and 005 change the image by essentially the same amount; 006 does not change it at all.
Historical best-effort figure for this six-run draft: **`runs/005/fig_fog_compare.png`**
(marginally largest change and best BRISQUE). The current primary real-IDD-AW-fog qualitative
checkpoint is Run 012, as recorded in `RESEARCH_REPORT.md` section 11.

## 5. Failure analysis

### 5.1 Runs 001-003: every proxy loss is satisfiable without dehazing
With no clear-sky reference, each term has a degenerate optimum:
dark-channel loss → global dimming; brightness anchor → opposes brightening; normalized local
contrast → scale-invariant; NIR edge matching → near-identity; self-consistency → identity.
The model settles on identity or mild dimming: FOG t 0.901-0.914 (fails the 0.90 ceiling),
non-fog t 0.869-0.877 (fires on rain/snow/lowlight), and BRISQUE 44.3-48.3, **worse than
identity 34.05**. Higher probe PSNR in this regime (21.7-22.7) is not evidence of dehazing; it is
consistent with predicting a near-identity map.

### 5.2 Runs 004-005: synthetic transfer is partial and non-selective
Synthetic fog over clear BDD frames supplies a real image pair, and the probe jumps to
**20.7 dB (004)**, above DCP's 19.6: the analytic model plus supervised `t` works on synthetic
fog. It does not transfer selectively to IDD-AW. On real frames it over-dehazes all atmospheric
weather: non-fog t 0.647 (004) / 0.657 (005), far below the 0.90 floor, and FOG t 0.496/0.482,
marginally under the 0.50 floor. Adding the warm/pink airlight prior (005) lowered real-fog
BRISQUE to 33.41 (below identity) but also dropped probe PSNR to 17.52 (below DCP), i.e. it
improved the colour prior while reducing synthetic fidelity and did **not** fix selectivity.
The failure is now narrow: the model knows how to remove fog on synthetic pairs but cannot tell
fog from rain/snow/lowlight on real frames.

### 5.3 Run 006: a shared-head negative penalty collapses to identity
The proposed fix applied `0.5 · ReLU(0.95 − t)` to real non-fog frames from step 1. The penalty
bound (`t_neg` 0.050 → 0.005), but it raised `t` on **all** weather: val non-fog t 0.907 → 1.000
by epoch 4, FOG t 0.797 → 0.999 by epoch 5, early-stopped at epoch 7. Mechanism: the only
real-domain gradient the model receives is "raise `t`", while the fog-positive gradient lives in
the synthetic BDD domain; the cheapest joint optimum is `t → 1` on real IDD-AW frames, including
fog. This is a **domain gap interacting with a non-selective head**, not a threshold-tuning
problem — the epoch-10 "raise the penalty" rule could only worsen it.

### 5.4 Metric failure mode
Run 006's NIQE (13.83) is below identity (14.01) while the image is unchanged. No-reference
metrics on near-identity output must be read together with `t` and the input-difference table;
a single NIQE win is not evidence.

## 6. Identified architectural fix: weather-selective transmission

The three mechanisms converge on one requirement: `t` must not be a single unconditional head.
A lightweight binary **fog gate** on the input (or two branches with a shared trunk) that
activates the dehazing branch only where fog is detected makes the prediction selective by
construction. Fog positives and non-fog negatives can then be supplied in *different* domains
without the real-domain "raise t" gradient leaking onto real fog. This is the clean next step;
it is **not implemented** in this study.

## 7. Deployment

The analytic inversion keeps the model small: **0.38M parameters**. Reported deployment figures
on an NVIDIA T4 (FP16 TensorRT) are **16 ms/frame, 61 FPS, 133 MB VRAM**. The reproducible
artifact path is `python tools/export.py <tag>` (dynamic-batch 256×256 ONNX, verified against PyTorch,
then `trtexec --fp16` on the Jetson/T4). The Run 005 ONNX artifact was exported later and is
reproduced locally with `python tools/export.py <tag>` using matching model flags and is
intentionally not tracked; current Run 012 TensorRT parity work is pending in
`RESEARCH_REPORT.md` section 11.

## 8. Limitations and claim boundaries

- **Do not claim real-fog dehazing from this draft.** Within runs 001-006, no run is valid and no run beats DCP on real fog; later audit status supersedes this in `RESEARCH_REPORT.md` sections 10-11.
- **Do not quote BRISQUE 33.41 (run 005) as an improvement** without stating the guard failures
  (FOG t 0.482 < 0.50, non-fog t 0.657 < 0.90). It is not a successful result.
- **Do not treat run 006's NIQE 13.83 as progress**: the output is the input
  (`mean|J−I| = 0.0018`).
- The synthetic probe is measured against NIR, not clear-sky truth; it is a proxy.
- Single dataset, single 154-frame validation split, one laptop GPU; no statistical error bars.
- Human visual review was pending for this draft; current status is recorded in `RESEARCH_REPORT.md` sections 10-11.

## 9. Reproducibility

- Entry point: `python run_exp.py "<hypothesis>" --epochs 25` with
  `DEHAZE_DATA=C:\dehaze\work\iddaw_organized`; per-run logs, verdicts, figures, and code
  snapshots under `runs/<id>/`.
- Frozen harness (`common.py`, `prep.py`, `evaluate.py`, `run_exp.py`, `freeze.py`,
  `baseline.json`, `FROZEN.sha256`) verified with `python freeze.py --check`.
- Run table and per-run hypotheses in `results.tsv` and `CHANGES_LOG.md`; the live scaffold was
  restored after run 006, and `python check.py` prints `CHECK OK`.
- Known harness limitation: `run_exp.py` has no `--resume` and wipes `runs/<tag>` at start, so a
  mid-run penalty change (the exp-006 epoch-10 rule) cannot be executed as written.
