# InkTeX

**InkTeX** is an open-source, on-device **bimodal (online ink + rendered vision) handwritten mathematical expression recognition (HMER)** system that turns handwritten strokes or math images into clean LaTeX locally on iPadOS and desktop with zero cloud calls.

## Models

| Model | Parameters | Vision backbone | Weights |
|---|---:|---|---|
| **InkTeX v4** (`soup_bc_top3.pt`) | 190.6M (preset `inktex_v3_base_170m`) | ConvNeXt-V2 Base | Release [`v0.7.0-inktex-v4`](https://github.com/Wosca/inktex/releases/tag/v0.7.0-inktex-v4), or `python ml/download_checkpoints.py --model v4` (ONNX: `--model v4-onnx-fp16` / `v4-onnx-int8`) |
| **InkTeX v4-Mini** (`soup_s1_2way.pt`) | 84.4M (preset `v4_mini`, distilled from v4 + v3) | ConvNeXt-V2 Nano | Release [`v0.8.0-inktex-v4-mini`](https://github.com/Wosca/inktex/releases/tag/v0.8.0-inktex-v4-mini), or `python ml/download_checkpoints.py --model v4-mini` (ONNX: `--model v4-mini-onnx-fp16` / `v4-mini-onnx-int8`) |
| **InkTeX v3** (`soup_top3.pt`) | 130.5M | ConvNeXt-V2 Tiny | Release [`v0.6.0-inktex-v3`](https://github.com/Wosca/inktex/releases/tag/v0.6.0-inktex-v3), or `python ml/download_checkpoints.py --model v3` |
| **LaTeX prior** (`LM` / `Tiny LM`) | 32.5M / 8.2M (`mini`) | none (text only) | Releases [`v0.7.0-inktex-v4`](https://github.com/Wosca/inktex/releases/tag/v0.7.0-inktex-v4) (`--model v4-lm`) and [`v0.8.0-inktex-v4-mini`](https://github.com/Wosca/inktex/releases/tag/v0.8.0-inktex-v4-mini) (`--model v4-mini-lm`) |
| **Page Coordinator v2** | 30.9M | ConvNeXt Nano | Release [`v0.7.0-inktex-v4`](https://github.com/Wosca/inktex/releases/tag/v0.7.0-inktex-v4), or `python ml/download_checkpoints.py --model coordinator-v2` (ONNX: `--model coordinator-v2-onnx-fp16`) |
| **InkTeX v2** | 98.3M | ConvNeXt-V2 Tiny | Release [`v0.2.0-models`](https://github.com/Wosca/inktex/releases/tag/v0.2.0-models) |

v3 and v4 share one architecture ([`ml/v3/model_v3.py`](ml/v3/model_v3.py)): a stroke encoder over the online ink, a ConvNeXt-V2 encoder over a rendered `192 × W` strip (W up to 1536), two-way gated cross-attention between them, and one decoder that writes left-to-right and right-to-left.

## Highlights (InkTeX v2)

- **Bimodal Architecture (`InkTeXV2Model`, 98.3M params / 199 MB FP16 ONNX bundle):**
  - **Sub-Stroke Chunk Encoder (13L, `d=576`):** Encodes 20-channel glyph-normalized online ink features in overlapping 8-point chunks across static buckets `{128, 256, 512, 768}`.
  - **Vision Strip Encoder (`ConvNeXt-V2 + FPN`):** Reads a normalized 2-channel `192 × W` strip (anti-aliased ink intensity + monotonic stroke-order progress) across static width buckets `{256, 512, 768, 1024}`.
  - **Bimodal Cross-Attention Fusion & Shared Bidirectional Decoder (6L ALiBi):** Single decoder handles both L2R KV-cached beam search and parallel R2L bidirectional reranking with zero extra R2L weights.
- **On-Device 3-Tier Handwriting Personalization:**
  - **Tier 1 (Zero-Shot FiLM):** `WriterStyleEncoder` extracts a 64-d writer vector from 5–20 calibration strokes (`<0.5 ms` on iPad) with guaranteed bit-for-bit invariance when uncalibrated.
  - **Tier 2 (Hot-Swappable Ink-Only LoRA):** Adapts only `q/v/o` projections in stroke blocks `9–12` (`r=8`, `alpha=16`, **288 KB** `.inktexlora`) with zero model reload and zero vision/decoder drift.
  - **Tier 3 (Correction Capture & Export):** Save corrections directly on iPad, optionally enable instant exact-geometry caching, and export `corrections.jsonl` for fast `<60s` personal LoRA fine-tuning.

- **InkForge v3 (75.3M Handwritten Math Stroke Generator, GitHub Release [`v0.4.0-inkforge`](https://github.com/Wosca/inktex/releases/tag/v0.4.0-inkforge)):** turns LaTeX into realistic pen strokes in one of 658 real writers' styles. It writes short 2D structures (`\frac{a}{b}`, `x^2`, `\sum_{i=1}^n`) natively, and a recursive composer lays out large fractions, nested and nth roots, binomials, matrices, cases, and aligned derivations from separately written pieces. [Details below](#inkforge-v3-handwriting-generator).
- **InkForge v2 (62.7M, GitHub Release [`v0.3.0-inkforge`](https://github.com/Wosca/inktex/releases/tag/v0.3.0-inkforge)):** the previous generator, with a single reading-order attention cursor. Still loadable by every InkForge script.

## Benchmark Results

### InkTeX v4 and v3

All rows below use the same decoding: one checkpoint proposes candidates by beam search (bimodal, vision-only and right-to-left), then scores each candidate from its bimodal, vision-only and stroke-only views in both directions, together with the LaTeX prior (`+ LM`). The input is the online ink only; the image is rendered from it. `+ rules` adds `--crohme-rules`, explained [below](#how-to-read-these-numbers).

ExpRate is the share of expressions whose symbols and structure are all correct in SymLG. We report two scorers: **Adapter** is the organisers' 2019 LgEval tools with our LaTeX-to-SymLG adapter, used for every earlier InkTeX score. **Fork** is the organisers' own 2023 LgEval, with none of our normalisation.

**CROHME 2023 test** (2,299 scorable expressions of 2,300)

| System | ExpRate, Adapter | ExpRate, Fork | ≤1 error, Adapter | Exact LaTeX¹ | Token CER¹ |
|---|---:|---:|---:|---:|---:|
| **InkTeX v4 + LM + rules** | **85.91%** (1,975) | **85.52%** (1,966) | 91.47% | 83.13% | 2.92% |
| InkTeX v3 + LM + rules | 85.78% (1,972) | 85.38% (1,963) | 91.95% | 82.96% | 2.91% |
| **InkTeX v4-Mini + Tiny LM + rules** | **84.91%** (1,952) | **84.52%** (1,943) | 91.26% | 82.04% | 2.94% |
| **InkTeX v4 + LM** | 84.25% (1,937) | 83.86% (1,928) | 90.39% | 81.70% | 3.16% |
| InkTeX v3 + LM | 83.86% (1,928) | 83.47% (1,919) | 90.56% | 81.17% | 3.25% |
| InkTeX v4-Mini + Tiny LM | 83.30% (1,915) | 82.91% (1,906) | 90.26% | 80.57% | 3.21% |
| Sunia, Task 3 (ink + image), closed commercial² | – | 84.12% | – | – | – |
| Sunia, Task 1 (ink), closed commercial² | – | 82.34% | – | – | – |
| YP_OCR, Task 1 (ink)² | – | 72.55% | – | – | – |

**CROHME 2019 test** (1,197 scorable expressions of 1,199)

| System | ExpRate, Adapter | ExpRate, Fork | ≤1 error, Adapter | Exact LaTeX¹ | Token CER¹ |
|---|---:|---:|---:|---:|---:|
| **InkTeX v3 + LM + rules** | **88.72%** (1,062) | **88.47%** (1,059) | 93.82% | 89.57% | 1.37% |
| InkTeX v4 + LM + rules | 88.05% (1,054) | 87.89% (1,052) | 93.07% | 88.91% | 1.58% |
| InkTeX v4-Mini + Tiny LM + rules | 87.72% (1,050) | 87.47% (1,047) | 92.73% | 88.57% | 1.86% |
| InkTeX v3 + LM | 86.55% (1,036) | 86.30% (1,033) | 91.73% | 87.16% | 1.87% |
| InkTeX v4 + LM | 85.63% (1,025) | 85.46% (1,023) | 91.06% | 86.32% | 2.08% |
| InkTeX v4-Mini + Tiny LM | 85.13% (1,019) | 84.88% (1,016) | 90.56% | 85.82% | 2.34% |
| Sunia, closed commercial² | – | 88.24% | – | – | – |

**MathWriting test** (7,644 expressions, never with rules)

| System | Input | Parameters | Reference CER³ | Exact LaTeX¹ | Token CER¹ |
|---|---|---:|---:|---:|---:|
| **InkTeX v3 + LM** | ink | 130.5M + 32.5M LM | **5.34%** | **73.61%** | **3.66%** |
| InkTeX v4 + LM | ink | 190.6M + 32.5M LM | 5.45% | 73.19% | 3.76% |
| InkTeX v4-Mini + Tiny LM | ink | 84.4M + 8.2M LM | 5.67% | 71.40% | 3.99% |
| Google CTC Transformer⁴ | ink | 35M | 5.49% | – | – |
| Google PaLI⁴ | ink + image | 700M | 5.95% | – | – |
| Google PaLIGemma⁴ | ink + image | 3B | 5.97% | – | – |
| Google Cloud OCR⁴ | image | – | 7.17% | – | – |

¹ After Standardizer v3 on both prediction and label (over all 2,300 and 1,199 CROHME expressions). ² As reported by the [CROHME 2023 organisers](https://doi.org/10.1007/978-3-031-41679-8_33) with their own scoring, listed under Fork because it is the closest scorer. ³ Against the raw labels, with Google's token definition. ⁴ From the [MathWriting paper](https://arxiv.org/abs/2404.10690) (v2, Table 1).

#### How to read these numbers

- **What the comparison with Sunia shows.** On CROHME 2023, both models beat Sunia's ink-only entry with or without rules, on both scorers. Sunia's stronger ink + image entry (84.12%) is clearly beaten only with the rules. Without them, v4 is level with it: slightly above on Adapter, slightly below on Fork. On CROHME 2019, only v3 with rules is above Sunia, by 6 (Adapter) or 3 (Fork) expressions, which is too few to call a real difference.
- **Training data.** InkTeX trains on public datasets: CROHME, MathWriting (human and synthetic), HME100K, HWRT, and printed formulas from UniMER. We add expressions recombined from real handwriting and, for v4, about 35,000 synthetic expressions written by InkForge (handwritten mathematical expression generation, HMEG). The packer drops training samples that match a test expression's ink or image. Sunia is a closed commercial system, and its training data is not public.
- **What `--crohme-rules` does.** CROHME labels follow a closed convention that a model trained on several datasets does not always use. The frozen adapter in [`ml/v4/crohme_rules.py`](ml/v4/crohme_rules.py) writes function names as one symbol (`s i n` → `\sin`), uses one spelling per symbol (`\cdots` → `\ldots`, `\varphi` → `\phi`), and takes the best-ranked candidate that uses only CROHME's 101 symbol classes. The class list comes from the CROHME train labels, the spelling rules were chosen on validation errors, and no test label was used.
- **Why both numbers are reported.** The rows without rules show what the recogniser does on its own. The rows with rules show the score once the output follows CROHME's notation, which is information about the benchmark, not better reading. The rules are off by default and refuse to run on MathWriting, where they would lower accuracy.
- **Limits of the scorers.** On our CROHME validation set, the ground-truth LaTeX itself scores 1,345 (Adapter) and 1,329 (Fork) out of 1,358.

Reproduce with `python -m v4.eval_test_b5c_lm --crohme-rules …`, then `python -m v4.eval_symlg_dual …` (run from `ml/`; both files document their options).

### Page Coordinator v2

The coordinator ([`ml/v4/coordinator/`](ml/v4/coordinator)) takes all strokes of a page, groups them into equations, words, boxes, arrows and drawings, and finds how they relate. InkTeX then reads each equation. Results are for `final_ema_step20000.pt` on validation pages. "Exact" means a group contains exactly the right strokes.

Median time on an RTX 4070 Ti is **44 ms** per full page (about 315 strokes) and **20 ms** per flowchart (about 97 strokes), excluding reading. It was measured on another checkpoint of the same model.

**Zero-shot diagrams.** The coordinator never trains on these two datasets. Relations are F1, end to end from raw strokes.

| Dataset | Arrows exact | Boxes exact | Formulas exact | … and called a formula | Label → arrow/box | Arrow from | Arrow to | Box contents |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **FA** finite automata (84 pages) | 95.7% | 96.8% | 94.8% | 85.2% | 89.1 | 88.7 | 89.6 | 91.3 |
| **FC_B** flowcharts (196 pages) | 95.2% | 96.0% | 82.5% | 55.3% | 70.9 | 85.7 | 86.0 | 78.6 |

**Reading formulas end to end** with InkTeX v4 (`soup_bc_top3.pt`). "Oracle" gives InkTeX the true groups.

| Pages | Equations | Grouped exactly | Read exactly, oracle | Read exactly, coordinator | Cost of the coordinator (95% CI) |
|---|---:|---:|---:|---:|---:|
| Synthetic multi-equation pages (150, human ink) | 1,616 | 97.34% | 82.74% | **81.25%** | −1.49 pp (−2.20 to −0.84) |
| FC_B flowcharts (196, zero-shot) | 434 | 55.30% | 73.73% | **41.94%** | −31.80 pp (−38.19 to −25.58) |

Flowchart formulas are the main weakness: about a third are missed, mostly because short formulas inside boxes are taken for words.

**Real IAMonDo pages** (200 pages of mixed notes and drawings, writers held out)

| Group type | Groups | Exact recall | Exact precision |
|---|---:|---:|---:|
| Marks (underlines, strikes) | 833 | 91.2% | 94.3% |
| Text | 5,437 | 88.0% | 90.1% |
| Equations | 107 | 86.9% | 86.1% |
| Boxes | 644 | 80.0% | 80.3% |
| Arrows and connectors | 464 | 55.8% | 60.1% |
| Drawings | 292 | 34.9% | 32.8% |

Drawing strokes are usually recognised as drawing (stroke F1 93.7), but where one drawing ends and the next begins is often ambiguous. IAMonDo has no LaTeX labels; for 80.8% of its 120 formulas, InkTeX reads the coordinator's group the same way as the true group.

### InkTeX v2 (Stage C Soup, GitHub Release [`v0.2.0-models`](https://github.com/Wosca/inktex/releases/tag/v0.2.0-models), Beam-5 + R2L `α=0.4`, Unmodified Ground Truth)

| Benchmark | Metric | Score |
|---|---|---:|
| **CROHME 2019** (1,197) | Official SymLG/LgEval ExpRate (`D_B=0`) | **82.21%** (`≤1 err: 87.89%`) |
| **CROHME 2023** (2,299) | Official SymLG/LgEval ExpRate (`D_B=0`) | **78.56%** (`≤1 err: 86.43%`) |
| **MathWriting Test** (7,644) | Std v2 Exact / Google Ref CER | **68.03%** / **5.96% CER** |
| **Held-Out Personal Handwriting** (500 disjoint eqs) | Base → **150-eq Personal LoRA (288 KB)** | **71.80% → 78.80%** (`+7.00 pp`, CER `3.67% → 2.90%`) |

### InkTeX v1 (`inktex-75m-stage26-best.pt`, GitHub Release [`v0.1.0-models`](https://github.com/Wosca/inktex/releases/tag/v0.1.0-models))

| Benchmark (Beam-5 + R2L) | ExpRate / Exact |
|---|---:|
| **CROHME 2019** (SymLG/LgEval, 1,197) | **82.62%** (`≤1 err: 88.81%`) |
| **CROHME 2023** (SymLG/LgEval, 2,299) | **80.47%** (`≤1 err: 87.86%`) |
| **MathWriting Test** (7,644) | **69.71% exact / 5.952% CER** |

## Repository Layout

```text
inktex/
├── apps/
│   └── ipad/         # Native SwiftUI + PencilKit + offline KaTeX iPadOS app (ONNX Runtime + Core ML)
│       └── Packages/InkTeXCAS/  # The maths checker: a Swift package without dependencies
├── export/           # v1 PyTorch (.pt) -> split KV-cached ONNX exporter & parity tests
└── ml/               # Training, evaluation, ONNX export, and personalization pipelines
    ├── configs/      # YAML configs for all training stages
    ├── inkforge/     # InkForge math handwriting generator (v2 + v3/), 2D composer, STaR+DPO & VLM auditor
    ├── v2/           # InkTeX v2 model, training, eval, ONNX/LoRA exporter, personalization
    ├── v3/           # InkTeX v3/v4 model, training, eval, reranking, ONNX export
    ├── v4/           # v4 data, LaTeX prior, CROHME rules, SymLG scoring, page coordinator
    └── tests/        # Unit tests
```

## Quick Start (iPad App in Xcode)

1. **Open [`apps/ipad/InkTeX.xcodeproj`](apps/ipad/InkTeX.xcodeproj)** in Xcode on macOS and wait for Swift Package Manager to resolve `onnxruntime`.
2. Select the **InkTeX** target → **Signing & Capabilities** → choose your Apple ID team. To keep your team out of git, put `DEVELOPMENT_TEAM = <your team id>` in `apps/ipad/Config/Local.xcconfig` instead.
3. Set the scheme's Build Configuration to **Release** for full speed, select your iPad, and press **⌘R**.
4. **Get a model.** On first launch the app offers InkTeX v4-Mini FP16 (170 MB). Every download is checked against its SHA-256. The model manager in Settings has the others, and imports a bundle `.zip` or folder from Files:

   | Model | Download | Use it for |
   |---|---:|---|
   | v4-Mini FP16 | 170 MB | Most iPads (default) |
   | v4-Mini INT8 | 131 MB | Less memory; reads a few formulas differently from FP16 |
   | v4 Base FP16 | 401 MB | The full-size model: slower, more memory |
   | Page Coordinator v2 FP16 | 59 MB | Needed for Full page, and for the Notebook to handle more than one column |

The app has three ways to write. **Examples** plays twelve recorded pieces of handwriting, so you can try them without a pen.

- **Full page** (the start screen) finds the equations, text, boxes and arrows on a page, reads each equation, and exports the page as LaTeX or Markdown. Handwritten words are found but not transcribed.
- **Notebook** is dotted paper that marks your working while you write. The page coordinator finds the exercises, also side by side, InkTeX reads each line, and the checker puts a tick beside a correct line and underlines a slip. Each tap on a mark shows a little more, from where to look up to the corrected line. Hints are typeset. **Handwritten explanations** in the page's menu lets InkForge write them by hand instead; that needs a separate model.
- **Single equation** shows a fast greedy reading first, then refines it with beam search, R2L rescoring and the LaTeX prior once the pen rests. Its **Check** button looks at the working with the same checker. With your own Gemini API key it can also ask Gemini about lines the checker has no opinion on; without a key your writing never leaves the iPad.

[`apps/ipad/TUTOR.md`](apps/ipad/TUTOR.md) describes the marks, the hints and the set-up in detail.

**The maths checker** looks for mistakes on the iPad itself, without a language model or a network connection. It compares each line of working with the ones above, from arithmetic and algebra to equations, inequalities, systems, calculus, matrices, complex numbers, chances and units. Tap a mark to see what kind of mistake it is, what to look at, and the corrected step. If a later line goes on correctly from a slip, only the slip is marked as wrong. If another reading of the handwriting would make the line right, it says so. For a sketched graph it finds the axes and the curve, compares the shape with the equation beside it, and draws the labelled function as a dashed line. It gives no mark to steps it cannot decide, so no mark does not mean correct. Tap such a line in the Notebook to see how it was read and what the checker can say about it.

The checker is a Swift package of its own, [`apps/ipad/Packages/InkTeXCAS`](apps/ipad/Packages/InkTeXCAS), written for this project without other libraries. `swift test` in that folder runs its tests without a simulator.

To export the page coordinator yourself:

```bash
cd ml
python download_checkpoints.py --model coordinator-v2
python -m v4.coordinator.export_onnx_coordinator \
  --checkpoint ../checkpoints/inktex_v4_page_coordinator.pt \
  --output ./coordinator-onnx --fp16 --zip
```

**InkTeX v2 and personalization.** Style calibration and personal LoRA adapters work with v2 bundles only. Get one from [`v0.2.0-models`](https://github.com/Wosca/inktex/releases/tag/v0.2.0-models) (`inktex-v2-ipad-bundle-fp16.zip`, or `python ml/download_checkpoints.py --model ipad-v2`) and import it in the model manager. Then AirDrop your `.inktexlora` file to the iPad, open the **Profile** sheet (top-left), and tap **Import `.inktexlora` Adapter…**.

## Quick Start (Python ML & Personal LoRA)

See [`ml/README.md`](ml/README.md) for training, evaluation, ONNX bundle verification, and personal LoRA fine-tuning commands.

## ONNX Export (InkTeX v3 / v4)

[`ml/v3/export_onnx_v3.py`](ml/v3/export_onnx_v3.py) exports any v3-family checkpoint (v3 Tiny, v4 Base, or a smaller student). It reads all sizes from the checkpoint:

```bash
cd ml
python -m v3.export_onnx_v3 \
  --checkpoint ../checkpoints/inktex_v3_release.pt \
  --output ./inktex-v3-onnx \
  --fp16 --verify
```

- `encoder.onnx` reads the ink and image once, and also computes the decoder's cross-attention keys and values. `decoder_step.onnx` then writes token by token with a self-attention cache.
- FP32 graphs are always written. `--fp16` and `--int8` add smaller copies, and `--lm-checkpoint` adds the LaTeX prior as `lm.onnx`.
- `--verify` decodes with PyTorch and ONNX Runtime on the CPU, and fails if FP32 or FP16 gives any different token. Add `--verify-shards <shards folder>` to use real handwriting.
- `manifest.json` holds the model config, vocabulary, preprocessing settings, SHA-256 checksums and verification results. `OnnxRecognizerV3` in the same file is a small ready-made decoder.

Measured on a Ryzen 7 7800X3D CPU (greedy decoding; median time over 5 validation expressions; parity checked on 60 validation expressions of up to 107 tokens for v4 Base and 5 validation expressions for v4-Mini):

| Precision | Encoder | Decoder step | LaTeX prior | Same tokens as PyTorch | Largest logit difference | Time per expression |
|---|---:|---:|---:|---:|---:|---:|
| **v4 Base** FP32 | 665.4 MB | 95.6 MB | 110.1 MB | 60 / 60 | 1.4e-5 | 226 ms |
| **v4 Base** FP16 | 333.2 MB | 47.9 MB | 55.1 MB | 60 / 60 | 4.0e-3 | 241 ms |
| **v4 Base** INT8 | 182.8 MB | 25.0 MB | 28.6 MB | 58 / 60 | 1.9 | 142 ms |
| **v4-Mini** FP32 | 272.9 MB | 64.0 MB | 32.8 MB | 5 / 5 | 6.7e-6 | 86.5 ms |
| **v4-Mini** FP16 | 136.7 MB | 32.1 MB | 16.5 MB | 5 / 5 | 3.1e-3 | 105.7 ms |
| **v4-Mini** INT8 | 115.9 MB | 17.0 MB | 8.9 MB | 5 / 5 | 0.18 | **56.9 ms** |

ONNX Runtime's x64 CPU provider runs most FP16 operations in FP32, so FP16 saves space here, not time, and this check does not replace one on a device with native FP16.

### Core ML and memory on the iPad

FP16 graphs hold only finite values that FP16 hardware can represent: attention masks are -1e4 instead of -inf, and the exporter fails if a constant is infinite or if `--verify` finds a tensor near the limit of 65,504. The largest value over 24 real expressions was 10,064.

Two graphs also have a native Core ML version, which needs iPadOS 18. The converters run on Linux or macOS and need `coremltools` 9:

```bash
cd ml
python -m v3.export_coreml_v3 --checkpoint soup.pt --output encoder.mlpackage --bundle ./inktex-v4-mini-onnx
python -m v4.coordinator.export_coreml_coordinator --checkpoint coordinator.pt --output vision.mlpackage --bundle ./coordinator-onnx --zip fp16
```

`--bundle` adds the package to an ONNX bundle of the same checkpoint. The published downloads do not contain it yet; they work as before, on the CPU. The package also holds test inputs with PyTorch's results. The app compares them before it trusts the GPU or Neural Engine, and checks every later output for zeros and NaN. If anything is wrong, ONNX Runtime does the work.

| Median time, Apple M5 (Mac) | ONNX Runtime, CPU | Core ML | Same result as the FP32 ONNX graphs |
|---|---:|---:|---|
| v4-Mini encoder, by input size | 47-348 ms | 8-30 ms (GPU) | 196 of 197 expressions give the same tokens |
| Page coordinator, vision graph | 111-149 ms | 9-11 ms (Neural Engine) | 90 of 90 pages give the same groups and classes |

- **Single equations** use the GPU encoder: about 0.13 s instead of 0.25 s for a reading on that Mac. ONNX Runtime reads until the GPU is ready, which takes a few seconds the first time.
- **Full pages** use the Neural Engine for vision and ONNX Runtime for the encoder. On the GPU, a page was at most 0.2 s faster but needed more memory.
- **The decoder** stays on the CPU, where a step takes about 2 ms. Core ML was not faster.

ONNX models are opened file-backed: the app optimises each one once and stores the result in its Caches folder (0.9 GB for v4-Mini FP16 with the coordinator, 0.5 GB for INT8). iPadOS can drop those pages at any time, so they do not count as the app's memory. Peak RAM for the flowchart demo in Full page mode, in the iPad simulator:

| Models | Before | First launch | Later launches |
|---|---:|---:|---:|
| Published v4-Mini FP16 and coordinator | 716-794 MB | 425-436 MB | 410-452 MB |
| New v4-Mini FP16 export with Core ML | - | 426 MB | 221-271 MB |
| New v4-Mini INT8 export with Core ML | - | 241 MB | 206 MB |

These numbers are not from a physical iPad. A Mac Catalyst build of the same page peaked at 512-519 MB instead of 1328-1380 MB. The app itself starts 75 MB higher there, and macOS keeps over 100 MB of freed memory.

## InkForge v3 Handwriting Generator

InkForge goes the other way from InkTeX: give it LaTeX and it writes the formula by hand, as online pen strokes (`x, y, time` points grouped into strokes). We use it to make synthetic training ink for formulas that no human has written for us, in the styles of real writers.

![InkForge v3 writing fractions, nested roots, an nth root, and a binomial](assets/inkforge/v3_roots_fractions.png)

### Try it

```bash
cd ml
python download_checkpoints.py --model inkforge-v3          # -> ../checkpoints/inkforge_v3_release.pt (287 MB)
python download_checkpoints.py --model inkforge-v3-styles   # -> ../checkpoints/inkforge_v3_writer_styles.npz

# Write one or more formulas; saves a PNG contact sheet and (optionally) the strokes
python -m inkforge.write "x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}" "\sqrt[3]{\frac{x+1}{x-1}}" \
  --checkpoint ../checkpoints/inkforge_v3_release.pt \
  --style-bank ../checkpoints/inkforge_v3_writer_styles.npz \
  --samples 3 --out formulas.png --jsonl formulas.jsonl
```

Add `--judge-ckpt ../checkpoints/inktex_v2_release.pt` (from `--model v2`) to have InkTeX v2 read back every piece and rewrite any piece it misreads. A GPU is recommended; on an RTX 4070 Ti a six-formula sheet takes about 20 seconds. The strokes are written in the repo's `stroke-latex-v1` JSONL format. For bulk dataset generation with verification and sharding, use `python -m inkforge.generate_overnight` (see [`ml/README.md`](ml/README.md)).

### The model

| | InkForge v3 |
|---|---|
| Parameters | 75.3M (warm-started from v2's 62.4M weights) |
| Text encoder | 6 layers, `d=512`, LaTeX tokens (600-token vocabulary, up to 160 tokens) |
| Stroke decoder | 13 causal layers, `d=512`, RoPE, KV-cached sampling |
| Output | 20-component Gaussian mixture over the next pen offset `(Δx, Δy)` plus a pen-state head (draw / lift / end) |
| Writer style | 64-d latent from a VAE style encoder, applied in every decoder block through FiLM. The release ships 658 real writers' latents |
| Guidance | Classifier-free guidance on the text (`cfg_scale=1.5`) |
| Training data | 934k ink samples: MathWriting (real and synthetic), CROHME, IAMonDo, HWRT, Detexify, plus 130k composed multi-part expressions. Validation uses real human writing only, with no named writer or duplicate sample in both splits |
| Training | 60k steps (batch 48), then InkTeX-judged STaR + DPO: 3 rounds, then 2 polish rounds aimed at roots and on-time stopping. The release is the best polish checkpoint |

**What changed from v2: split 2D attention.** v2's cross-attention followed a single cursor that moves left to right through the LaTeX. That suits `a + b = c`, but `\frac{a+b}{c}` isn't written in token order: people write the numerator, draw the bar, then go back under it. v3 ([`ml/inkforge/v3/model_v3.py`](ml/inkforge/v3/model_v3.py)) splits each decoder layer's cross-attention heads in half:

- **Reading-order heads** keep v2's monotonic cursor. The cursor's speed is learned per pen step. On prompts with spatial tokens its pull is weakened 4x, so these heads can still look back.
- **Spatial heads** compare where the pen is now with a learned 2D anchor for each LaTeX token. Before each step the model computes an 8-number *canvas* summary: the bounding box of the ink written so far, the pen's offset from the start of the current stroke, and its position relative to the box center. A pen sitting below a bar it just drew can then attend to the denominator.
- Every token also gets a **role embedding**: plain, script (`^ _`), 2D structure (`\frac \sqrt \binom \overset …`), big operator (`\sum \int \lim …`), or accent (`\hat \vec \overline …`).
- The diagonal attention loss that teaches reading order is applied only to prompts with no spatial tokens, because there the left-to-right order is actually right.

### How fractions and roots are made

InkForge uses two levels. **Small structures are written by the model in one go.** For example, `\frac{x+1}{x-1}` or `\sqrt{2\pi n}` is generated as a single sequence of strokes, so the pen order, bar length, and spacing come from real handwriting. **Large or nested structures are planned as a tree.** Each leaf is written separately in the same writer style, and the pieces are laid out in 2D with hand-drawn bars and radicals. All of this is in [`ml/inkforge/composer.py`](ml/inkforge/composer.py).

**1. Planning (`_decompose_big_frac_tree`).** The formula is scanned at brace depth 0 and split recursively, at most 4 levels deep:

| Construct | Split into a tree when… | Node |
|---|---|---|
| Long equation | ≥ 14 tokens with a top-level `=` (short left sides such as `f(x) =` stay attached) | `hcat` |
| `\frac{N}{D}` | either side has ≥ 6 tokens, or contains `\frac` / `\sqrt` | `frac(num, den)` |
| `\binom{n}{k}` | always | stacked `binom` inside tall `( )` |
| `\sqrt{B}`, `\sqrt[n]{B}` | an index `[n]` is present, `B` contains `\frac` / `\sqrt` / `\binom`, or `B` has ≥ 5 tokens (≥ 4 when other terms surround the root) | `sqrt(body, index)` |
| `( … )` | ≥ 16 tokens with a fraction inside, or ≥ 20 tokens (never split away from a trailing `^`/`_`) | `delim` |
| Long sum | ≥ 16 tokens with a top-level `+` / `-` | `hcat` |

So `x = \frac{-b \pm \sqrt{b^2-4ac}}{2a}` becomes `hcat[ "x =", frac( hcat["-b \pm", sqrt("b^2 - 4ac")], "2a" ) ]`, which has four leaves for the model to write.

**2. Writing the leaves.** Every leaf of one formula is generated with the same style latent, in a single batch. Each leaf must finish (end-of-ink token) and pass a geometry check on its size and stroke extents. Optionally, InkTeX v2 must also read it back correctly. Failed leaves are rewritten with a slightly lower temperature. Before layout, all leaves are rescaled to a shared x-height (the median of the upright glyph heights), so a denominator doesn't come out twice the size of its numerator.

**3. Layout (`_assemble_ink_node`).** Each node returns its strokes, bounding box, and *math axis*, the height that neighbors line up on. For a fraction that is the bar, so `x =` sits level with it.

- **Fractions:** the numerator and denominator are scaled to 0.94 (0.84 when nested) and centered with a little jitter. The bar is a hand-drawn line `0.24–0.46` wider than the wider side at each end, following the writer's slant. The gap under the bar grows when the denominator has a radical, so the radical's roof clears the bar. The stroke order is numerator, bar, denominator 70% of the time, and numerator, denominator, bar otherwise.
- **Roots (`_draw_human_sqrt_with_anchor`):** the radical is drawn procedurally around the body's bounding box in one of three styles people commonly use. ~68% are a classic tick, valley, and diagonal flowing into the roof. ~32% are a quick V-check with no lead-in tick. When splitting is allowed, ~22% lift the pen and draw the roof as a second stroke. The roof sits 0.16–0.30 above the body with a slight wobble, the valley dips just below the baseline, and ~25% get a small down-tick at the right end. The radical is written before the body 78% of the time.
- **nth roots:** the radical also returns a "pocket" anchor where the diagonal meets the tick. The index, for example the `3` in `\sqrt[3]{…}`, is written as its own leaf, scaled to 0.50–0.62, and tucked into that pocket. It is written before or after the radical, 50/50.
- **Nested roots and fractions** need no extra rules. A `sqrt` node wraps whatever bounding box its body returns, so `\sqrt{1+\sqrt{a^2+b^2}}` draws the outer radical around an already-assembled inner one.
- **Binomials** stack the two leaves with no bar, inside hand-drawn parentheses sized to the stack.

The same composer also handles `bmatrix` / `pmatrix` / `vmatrix` (including augmented matrices), `cases`, multi-line derivations, and `aligned` equations aligned on `=`. Every node adds a little positional noise, and each line gets a slight tilt.

**4. Output.** The assembled ink is smoothed with centripetal Catmull-Rom splines. It gets synthetic timestamps proportional to arc length plus pen-lift travel time, then passes a final geometry check.

### Results

24-prompt stress test (rare symbols, Maxwell, Bayes, Taylor series, the 2D wave equation, matrix products, systems, cases), checked by both InkTeX v2 and a blind Gemini vision model. InkTeX v2 accepted **18 / 24**, and Gemini, reading them blind, confirmed all 18:

![InkForge v3 stress test samples](assets/inkforge/v3_stress_test.png)

During the final STaR + DPO polish, the share of a fixed set of 128 held-out hard prompts that InkTeX v2 read back exactly rose from **52.3% to 57.8%**.

### Pen timing

InkForge only generates the *shape* of the strokes. A separate 1.9M-parameter timing model ([`ml/inkforge/timing.py`](ml/inkforge/timing.py)) adds realistic timestamps, so playback looks like someone actually writing. The pen speeds up on straight lines, slows into curves and corners, and pauses between strokes according to how far it has to travel.

It was trained on 120k MathWriting samples that were recorded with real millisecond timestamps. The ink is normalized the same way InkForge sees it and resampled at even spacing along each stroke, so the time between two points directly measures pen speed. A small bidirectional transformer reads the whole drawing and predicts a log-normal duration for every pen step and every pen lift. When sampling, it picks one overall speed per drawing (real writers vary by about ±25%) and adds correlated per-point variation. Both are calibrated on held-out writers.

Compared with the previous heuristic timer, which used a constant speed, on held-out MathWriting samples:

| | Learned | Old heuristic |
|---|---|---|
| Pen speed at each point, ignoring overall speed | **~30% off** | ~74% off |
| Length of each pause between strokes | **~1.7x off** | ~1.9x off |
| Total writing time | **~32% off** | ~54% off |

Pauses remain the hardest part: real people sometimes stop to think, and nothing in the ink predicts that.

```bash
python download_checkpoints.py --model inkforge-timing        # -> ../checkpoints/inkforge_timing.pt

# Generate formulas with learned timing
python -m inkforge.write "\frac{d}{dx}\sin(x^2)" --checkpoint ../checkpoints/inkforge_v3_release.pt \
  --style-bank ../checkpoints/inkforge_v3_writer_styles.npz \
  --timing-model ../checkpoints/inkforge_timing.pt --jsonl out.jsonl

# Re-time any existing stroke-latex-v1 JSONL (use --speed 1.5 for a fixed faster pace, --noise 0.4 for smoother playback)
python -m inkforge.timing retime in.jsonl out.jsonl --model ../checkpoints/inkforge_timing.pt

# Retrain (about 10 minutes on an RTX 4070 Ti)
python -m inkforge.timing build --out ./inkforge_timing
python -m inkforge.timing train --data ./inkforge_timing
```

### Known limitations

- **Spelled function names take many pen steps.** `\sin` is one token but six or more strokes, so the bulk generator's step budget (~18 points per token) can cut them off. Those samples are discarded there. `inkforge.write` uses the full 512-step budget instead.
- **Repeated letters.** The model sometimes doubles a letter (for example `4aac` for `4ac`). Pass `--judge-ckpt` to catch and rewrite these.
- **Rare symbols need real examples.** InkForge can only write tokens in its 600-token vocabulary, and tokens that were seen rarely in training look less natural.
- Each leaf is capped at 512 points, which is why long formulas are always split.

Release assets: [`v0.4.0-inkforge`](https://github.com/Wosca/inktex/releases/tag/v0.4.0-inkforge). The checkpoint is FP32 EMA weights only, with no optimizer state. Load it with `inkforge.v3.load_inkforge_checkpoint`, which also loads v2 checkpoints.

## License

**Source code:** everything in this repository is under the [MIT License](LICENSE).

**iPad demo and test ink is the exception:** the handwriting in [`apps/ipad/InkTeX/Resources/Demos`](apps/ipad/InkTeX/Resources/Demos/ATTRIBUTION.md) and [`apps/ipad/InkTeXTests/Fixtures`](apps/ipad/InkTeXTests/Fixtures/ATTRIBUTION.md) comes from [MathWriting](https://arxiv.org/abs/2404.10690) (CC BY-NC-SA 4.0), [DiDi](https://arxiv.org/abs/2002.09303) (CC BY 4.0) and our own InkForge v3 (CC BY-NC-SA 4.0). It is not covered by the MIT License, and may only be used non-commercially and shared alike.

**InkTeX v3, v4 and v4-Mini model weights: non-commercial only**, under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). This also covers exported copies such as ONNX bundles. The MIT License does not apply to them, because of what they are built from:

| Source | License |
|---|---|
| Meta's pretrained [ConvNeXt-V2](https://huggingface.co/timm/convnextv2_base.fcmae_ft_in22k_in1k_384) weights, which InkTeX fine-tunes | CC BY-NC 4.0 |
| CROHME training data | CC BY-NC-SA 3.0 |
| [MathWriting](https://arxiv.org/abs/2404.10690) training data | CC BY-NC-SA 4.0 |

**Earlier weights** (InkTeX v1 and v2, InkForge, writer styles, pen timing) were released under MIT. They also use some of the sources above, so check those terms before any commercial use.
