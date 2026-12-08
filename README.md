# InkTeX

**InkTeX** is an open-source, on-device **bimodal (online ink + rendered vision) handwritten mathematical expression recognition (HMER)** system that turns handwritten strokes or math images into clean LaTeX locally on iPadOS and desktop with zero cloud calls.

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
│   └── ipad/         # Native SwiftUI + PencilKit + offline KaTeX iPadOS app (ONNX Runtime)
├── export/           # v1 PyTorch (.pt) -> split KV-cached ONNX exporter & parity tests
└── ml/               # Training, evaluation, ONNX v2 export, and personalization pipelines
    ├── configs/      # YAML configs for v1 and v2 training stages
    ├── inkforge/     # InkForge math handwriting generator (v2 + v3/), 2D composer, STaR+DPO & VLM auditor
    ├── v2/           # InkTeX v2 model, training, eval, ONNX/LoRA exporter, personalization
    └── tests/        # Unit tests
```

## Quick Start (iPad App in Xcode)

1. **Download the pre-exported FP16 iPad bundle** from GitHub Release [`v0.2.0-models`](https://github.com/Wosca/inktex/releases/tag/v0.2.0-models) (`inktex-v2-ipad-bundle-fp16.zip`, or via `python ml/download_checkpoints.py --model ipad-v2`), or export from a PyTorch checkpoint:
   ```bash
   cd ml
   python -m v2.export_onnx_v2 \
     --checkpoint ../checkpoints/inktex_v2_release.pt \
     --output ./ipad-bundle-v2 \
     --name "InkTeX v2 (Stage C)" \
     --quantize fp16 --stage 3
   ```
2. **Open [`apps/ipad/InkTeX.xcodeproj`](apps/ipad/InkTeX.xcodeproj)** in Xcode on macOS and wait for Swift Package Manager to resolve `onnxruntime`.
3. Select the **InkTeX** target → **Signing & Capabilities** → choose your Apple ID team.
4. **Add the model bundle:**
   - **Bundled in app:** Drag `ipad-bundle-v2/` into the `InkTeX` folder in Xcode's sidebar, choosing **Copy files to destination** + **Create folder references** (blue folder icon) and target **InkTeX**.
   - **Or hot-swappable via Files/AirDrop:** Build without bundling, AirDrop `ipad-bundle-v2/` to your iPad, then tap **Settings → Import `model-bundle` Folder from Files…**.
5. Set the scheme Build Configuration to **Release** for full M1/M-series speed, select your iPad, and press **⌘R**.
6. *(Optional)* **Load a Personal LoRA (`.inktexlora`):** AirDrop your `.inktexlora` file to iPad, open the **Profile** sheet (top-left), and tap **Import `.inktexlora` Adapter…** for instant hot-swapping.

## Quick Start (Python ML & Personal LoRA)

See [`ml/README.md`](ml/README.md) for training, evaluation, ONNX bundle verification, and personal LoRA fine-tuning commands.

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

Both the code in this repository and the released model weights (InkTeX, InkForge, writer style banks, and the pen timing model) are licensed under the [MIT License](LICENSE).
