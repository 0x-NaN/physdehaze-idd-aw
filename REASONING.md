# Checkpoint reasoning and visual review

Context: this file records the human visual verdict on the `fig_fog_compare.png` grids for runs 004, 005, and 006, plus a four-step hierarchy proposed for auditing physics-based dehazing checkpoints when paired clear RGB ground truth does not exist. The selection rested on step 1 and the existing guards, judged by eye; steps 2 and 3 are proposed and were not computed. It is kept separate from `RESEARCH_REPORT.md` so the numerical record and the human reasoning can be reviewed independently.

## Visual verdict across runs 004, 005, and 006

**Run 005 is the best qualitative pick among the three figures, with Run 006 serving as a useful failure-mode contrast figure for the report.**

| Run | `Model t` (Row 4) | `Model J` (Row 3) | Role in report |
| --- | --- | --- | --- |
| **006** | Uniformly white ($t \approx 1.0$) across all 6 scenes; training stopped at `real_ep6`. | Identical to `Input` — zero haze removal. | **Reject as primary**; use as visual proof of **identity collapse**. |
| **004** | Smooth depth/haze gradient (low $t$ in distant sky, high $t$ on foreground road). | Removes mid-range haze without DCP's magenta sky cast, but crushes dark foliage/shadows (Cols 1, 2, 6) and shows a red-orange sky with bright clipping (Cols 3–6). | Viable runner-up, slightly over-aggressive in shadows. |
| **005** | Same coherent depth structure as 004, with slightly gentler attenuation in midtones. | Preserves better shadow and asphalt detail (Cols 1, 5) while matching 004's haze removal and avoiding DCP's magenta cast; a warm tan/orange horizon tint remains in Cols 3–5 where the input is pink-white, and sky clipping in Cols 3–6 remains. | **Best qualitative figure**: BRISQUE 33.41 vs 004's 34.43, but synthetic probe 17.516 dB vs 20.739 dB (below DCP's 19.596). |

* **Margin and trade-off:** the difference between 004 and 005 is small and rests on a six-frame judgement. The trade is real: 005 is better on real-fog BRISQUE (33.41 vs 34.43), while 004 is better on the synthetic probe (20.739 dB vs 17.516 dB, with 17.516 below DCP's 19.596).

* **Why 006 is eliminated immediately:** Because $J = \frac{I - A(1-t)}{t}$, any checkpoint whose `Model t` saturates near $1.0$ mathematically reduces to $J \approx I$. In `runs\006`, row 4 is a blank white slab across every column, confirming the shared-head penalty collapsed the physics bottleneck.

* **Why 005 edges out 004:** Both avoid Classical DCP's severe neon-magenta chromatic breakdown in the sky (Cols 3–6, Row 2). Between the two, 004 pushes $t$ slightly lower in dark regions, turning the tree canopy in Cols 1–2 and palm fronds in Col 6 nearly black, whereas 005 keeps more usable detail in the shadows and road surface while delivering the same distant contrast gain. Neither is cast-free: 005 shows a warm tan/orange horizon gradient in Cols 3–5. The `sky_cast` value of 0.025 measures saturation, not hue, so it does not flag that tint.

## How to know which checkpoint is best without RGB ground truth

When paired clear RGB ground truth does not exist and NIQE/BRISQUE can be gamed by arbitrary contrast stretching, evaluate physics-based dehazing checkpoints using a four-step hierarchy — inspecting the latent physics maps **before** judging final pixel aesthetics:

1. **Audit `Model t` for physical plausibility first.** Because $J$ is deterministically derived from $(I, t, A)$, a sharp-looking $J$ produced by a broken $t$ map will fail on unseen scenes. A valid `Model t` must show:
   * **Depth/haze monotonicity:** lower values (darker) near the horizon/vanishing point and higher values (brighter) on the foreground road, never inverted (e.g., white sky with black foreground).
   * **Coarse structural alignment:** clean edges along vehicles, poles, and tree lines without copying high-frequency road textures or checkerboard upsampling artifacts into $t$.
   * **Non-trivial dynamic range:** a collapsed 5th–95th percentile spread of $t$ on `FOG` would indicate identity. Run 006's blank-white $t$ map is consistent with that collapse, but no percentile spread was recorded anywhere, so it is inferred, not measured.

2. **Proposed, not computed — measure clamping loss (highlight blowout vs. shadow crush).** In $J = (I - A(1-t))/t$, underestimating $t$ or misestimating $A$ pushes values outside $[0, 1]$ before clamping — which is what causes the pure-white skies in Cols 3–6 and crushed trees in Run 004. Track two zero-reference tail metrics on the 154 real `FOG` frames relative to `Input`:
   * **Highlight saturation delta ($\Delta \text{Sat}_{\text{high}}$):** increase in `% of pixels >= 0.99`. Lower is better (penalises blown-out skies).
   * **Shadow crush delta ($\Delta \text{Sat}_{\text{low}}$):** increase in `% of pixels <= 0.01`. Lower is better (separates 005 from 004).

3. **Proposed, not computed — pair blind edge gain with a color-cast guard.**
   * **Hautière's blind contrast descriptors ($e$ and $\bar{r}$):** purpose-built for ground-truth-free dehazing; $e$ measures the rate of newly visible edges after dehazing, and $\bar{r}$ measures mean gradient restoration along visible edges. Unlike NIQE/BRISQUE, they directly measure visibility recovery in hazy regions.
   * **Chromaticity drift ($\Delta C_{ab}$ in CIELAB):** compare mean chroma/hue shift against `Input` (or NIR-guided luminance) so severe color distortions like Classical DCP's magenta sky are automatically flagged.

4. **Enforce cross-weather specificity (proposed tightening).** The locked guard in `evaluate.py` is FOG t ∈ [0.5, 0.9]; the stricter [0.50, 0.85] range proposed here is not the recorded criterion. A dehazer that lowers $t$ indiscriminately acts as a global gamma/contrast filter rather than a fog model. Under the proposed rule, a candidate checkpoint must simultaneously keep `FOG` mean $t \in [0.50, 0.85]$ **and** keep `RAIN` / `SNOW` / `LOWLIGHT` / clear daytime mean $t \ge 0.90$. If a checkpoint improves NIQE and $e/\bar{r}$ on `FOG` by dropping $t$ below `0.85` on `LOWLIGHT` or clear frames, reject it as a false-positive contrast booster.

## Selection

Run 005 is selected as the primary qualitative checkpoint and its figure is the main qualitative comparison. Run 006's grid is retained as the identity-collapse contrast figure. This is a human visual selection; it does not change the recorded guard verdicts in `results.tsv`, where no run is `valid=True`. The ONNX export of run 005 was performed after this selection and is not a selection criterion.
