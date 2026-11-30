# Benchmark and model comparison

Last updated: 2026-11-28

Purpose: one reference file for our measured hardware numbers and published model sizes. This is a **compute/size comparison**, not a dehazing-quality ranking. Quality metrics and experiment verdicts stay in `RESEARCH_REPORT.md` and `results.tsv`.

## 1. Our architecture keyword

- **Model:** `PhysDehazeNetV3`
- **Architecture keyword:** **physics-constrained hybrid CNN–Transformer dehazing network**
- **Concrete form:** CNN encoder → 2 transformer blocks at 64×64 (4096 tokens, dim 96, 4 heads) → bilinear upsample with encoder skip → bounded `t` and `A` heads → analytic inversion `J = (I - A(1-t)) / t`.
- **Why the keyword matters:** it is not a pure CNN and not a pure transformer. The parameter count is small (0.38M), but the 4096-token attention bottleneck dominates MACs, so parameter count alone understates its compute cost.

## 2. Local RTX 4060 benchmark

Machine-readable source: `artifacts/rtx4060_benchmark.json`.

Measurement setup: run **005** local gitignored `runs/005/last.pth`, NVIDIA GeForce RTX 4060 Laptop GPU (8187.5 MB VRAM), eager PyTorch 2.12.0+cu126, no TensorRT, random `3×256×256` input, 50 warmup iterations, 200 measured iterations. Static model memory is 1.5 MB.

| Condition | Precision | Batch | ms/image | FPS | Peak VRAM |
|---|---|---:|---:|---:|---:|
| Reported notebook T4, **not reproduced** | unspecified | not stated | 16.3 | 61 | 133 MB |
| RTX 4060, local | FP32 | 1 | 10.514 | 95.1 | 86.7 MB |
| RTX 4060, local | FP32 | 4 | 11.095 | 90.1 | 317.7 MB |
| RTX 4060, local | FP32 | 8 | 11.078 | 90.3 | 625.7 MB |
| RTX 4060, local | FP32 | 16 | 11.149 | 89.7 | 1241.7 MB |
| RTX 4060, local | FP16 autocast | 1 | 10.598 | 94.4 | 79.6 MB |
| RTX 4060, local | FP16 autocast | 4 | 4.053 | 246.7 | 287.3 MB |
| RTX 4060, local | FP16 autocast | 8 | 4.157 | 240.6 | 564.3 MB |
| RTX 4060, local | FP16 autocast | 16 | 4.259 | 234.8 | 1118.3 MB |

Observations:

- Batch-1 FP16 autocast is not faster than FP32 here; launch overhead dominates.
- Batched FP16 is the useful regime: about 4.1 ms/image and 235–247 FPS at batch 4–16.
- The reported T4 numbers are **not** RTX 4060 numbers. The RTX 4060 measurement is faster, so the documentation keeps both values instead of relabelling the T4 figure.

Analytic complexity estimate for our model at 256×256: **15.99G MACs / 31.99G FLOPs**, hand-calculated from convolution and 4096-token attention shapes; no `thop`/`fvcore` profiling tool was installed. Jetson TensorRT and FP16-vs-FP32 output comparison remain untested.

## 3. Literature model-size comparison

Counts are paper/repo-reported. Architecture keywords are taken from the paper or repo where explicit; otherwise a conservative family label is used. DeHamer has conflicting published counts, so the larger value is kept for conservative deployment planning.

| Model (year) | Architecture keyword | Params | × ours | Compute context | Source |
|---|---|---:|---:|---|---|
| **PhysDehazeNetV3** (ours) | Physics-constrained hybrid CNN–Transformer | **0.38M** | 1.0× | ~16.0G MACs est. at 256×256 | local |
| DRACO-DehazeNet (2024) | Lightweight CNN | 0.30M | 0.8× | 32.4G FLOPs | [paper](https://arxiv.org/html/2410.14595v2) |
| WaveLiteDehaze-Net (2025) | Wavelet/lightweight CNN | 0.385M | 1.0× | 1024×1024 in 0.045 s | [paper](https://dl.acm.org/doi/abs/10.1049/cit2.70011) |
| LDPC-Net (2024) | Lightweight CNN | 0.708M | 1.9× | 256×256 patches | [paper](https://www.mdpi.com/2079-9292/13/10/1867) |
| gUNet-T / S / B / D (2022) | U-Net CNN | 0.805M / 1.408M / 2.614M / 5.025M | 2.1–13.2× | 2.6–16.5G MACs | [paper](https://arxiv.org/abs/2209.11448) |
| GridDehazeNet (2019) | Grid attention CNN | 0.956M | 2.5× | 21.49G FLOPs at 256×256 | [table](https://ar5iv.labs.arxiv.org/html/2209.11448), [repo](https://github.com/proteus1991/GridDehazeNet) |
| MB-TaylorFormer-B / L (2023) | Transformer, Taylor-expansion attention | 2.68M / 7.43M | 7.1× / 19.6× | 38.5G / 88.1G MACs | [paper](http://arxiv.org/pdf/2308.14036v2) |
| MLCANet (2026) | Multi-level CNN attention | 2.73M | 7.2× | 278.6G FLOPs at 1200×1600 | [paper](https://www.mdpi.com/1424-8220/26/5/1505) |
| SAD-Net (2025) | Lightweight CNN-based dehazing network | 3.15M | 8.3× | 20.21G FLOPs at 256×256 | [paper](https://www.nature.com/articles/s41598-025-92061-1/tables/2) |
| FFA-Net (2020) | CNN with feature-fusion attention | 4.456M | 11.7× | 287.8G FLOPs at 256×256 | [AAAI](https://aaai.org/papers/11908-ffa-net-feature-fusion-attention-network-for-single-image-dehazing/), [table](https://ar5iv.labs.arxiv.org/html/2209.11448) |
| ADPCNet (2026) | CNN-based progressive dehazing | 7.25M | 19.1× | 33.62G FLOPs at 256×256 | [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13302157/) |
| MCRFS-Net (2025) | Multi-scale CNN feature fusion | 8.116M | 21.4× | 63.94G FLOPs | [paper](https://www.nature.com/articles/s41598-025-08690-z/tables/1) |
| PMNet (2022) | Parallel multi-scale CNN | 18.90M | 49.7× | 81.13G MACs at 256×256 | [table](https://ar5iv.labs.arxiv.org/html/2209.11448) |
| NAFNet-style dehazing (2022) | CNN, nonlinear-activation-free block | 29.10M | 76.6× | 256×256 MAC protocol | [dehazing table](https://arxiv.org/html/2401.07213v1), [repo](https://github.com/megvii-research/nafnet) |
| MSBDN (2020) | Multi-scale boosted CNN | 31.35M | 82.5× | 41.54G FLOPs at 256×256 | [paper](https://arxiv.org/abs/2004.13388) |
| TransWeather (2022) | Transformer, all-in-one weather | 31M | 82× | 0.14 s/image in paper | [paper](https://arxiv.org/html/2111.14813) |
| DeHamer (2022) | CNN + Transformer | 29.44M–132.45M | 77× / 349× | high, source-dependent | [ECCV table](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/06190.pdf), [alternative](https://arxiv.org/abs/2304.08444) |

## 4. How to read this for edge deployment

- A **<10M parameter** budget is reasonable for Jetson-class work, but it is not sufficient by itself. FFA-Net is only 4.46M parameters yet has about 287.8G FLOPs at 256×256.
- Our model is at the small end by parameters (0.38M) but is attention-heavy (~16.0G MACs estimated). The next complexity reductions should target the 64×64 transformer bottleneck, not just parameter pruning.
- Closest published size peers are DRACO (0.30M), WaveLiteDehaze (0.385M), LDPC-Net (0.708M), gUNet-T (0.805M), and GridDehazeNet (0.956M).
- For Raspberry Pi, only sub-1M low-MAC CNNs are realistic candidates without on-device measurement. For Jetson, FP16 and TensorRT conversion must be measured and compared against FP32 outputs.
- Never compare probe PSNR numbers without DCP's 19.596 dB on the same probe, and never treat invalid runs as quality improvements.

## 5. Checkpoint progression and deployment candidates

`t` values below are from each run's training monitor in `history.json`; the frozen evaluation values are recorded separately in `results.tsv` and `metrics.json`. For Run 012, evaluation `fog_t` is 0.845 and per-weather FOG `t` is 0.795, while the training-monitor final value is 0.8340.

| Run / checkpoint | Regime / notes | Probe PSNR (dB) | Probe SSIM | `fog_t` | `nonfog_t` | `t_cons` | `dcp_real` | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Run 007 best_probe, Ep 19** | Synthetic-focused audit checkpoint | **20.742** | 0.7644 | 0.835 | 0.993 | — | — | Synthetic upper reference; weak real transfer, human review pending |
| **Run 011 last** | `synth_real` pre-mixed-airlight adaptation | 16.882 | 0.8019 | 0.8296 | 0.888 | 0.0148 | 0.0000 | Invalid: non-FOG collapse, and the `dcp_real` label bug kept the real DCP branch inactive |
| **Run 012 best_probe, Ep 3** | `synth_real` + `mixed` airlight | 18.4358 | 0.8100 | 0.8571 | 0.9935 | 0.0590 | 0.1962 | Early synthetic probe peak |
| **Run 012 last, Ep 15** | `synth_real` + `mixed` airlight | 18.218 | 0.7973 | **0.8340** | **0.9968** | **0.0473** | 0.1947 | Primary ONNX / TensorRT export candidate; harness-valid but BRISQUE worse than Run 008 |

### Pending edge and no-reference benchmarks

- [ ] PyTorch FP32 vs ONNX Runtime vs TensorRT parity using the FP16 backbone plus FP32 scattering layer (`max_abs_diff`, PSNR delta).
- [ ] End-to-end TensorRT latency and VRAM footprint at the target edge resolution.
- [ ] No-reference real IDD-AW quality metrics (FADE, NIQE, BRISQUE) comparing Run 007, Run 011, and Run 012.
- [ ] Downstream object-detection mAP on dehazed frames, if a detector baseline is added.

## 6. Rule for future additions

When adding a new model here, record: architecture keyword, parameter count, MACs/FLOPs at a stated resolution, measured latency/FPS on the same GPU, peak VRAM, precision, source URL, and whether the number is paper-reported or locally measured.
