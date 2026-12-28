# Demo ink: sources and licences

The `.json` files in this folder contain real handwriting from two public datasets, handwriting written by a model, and graphs drawn by code. They are not covered by this repository's MIT License.
The demos were picked by hand among samples the app reads correctly, so they do not measure its accuracy.

## Pages with mistakes: InkForge

- Source: written by InkForge v3, this project's handwriting model, trained on MathWriting (Google). One writer style per page; no real person's page.
- Licence: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial, share alike)
- The mistakes in the working and in the graph labels are there on purpose, for the app's checker to find.
- Graphs (axes and curves): drawn by code in `ml/export_ipad_demos.py`
- `notebook-exercises` reuses the ink of `algebra-mistakes`, `calculus-mistakes` and `carried-slip`, scaled, moved and sped up.

| Demo | Equation |
|---|---|
| `algebra-mistakes` | `2(x+3)=14` |
| `algebra-mistakes` | `2x+3=14` |
| `algebra-mistakes` | `2x=11` |
| `algebra-mistakes` | `x=\frac{11}{2}` |
| `algebra-mistakes` | `x^{2}=9` |
| `algebra-mistakes` | `x=3` |
| `notebook-exercises` | `2(x+3)=14` |
| `notebook-exercises` | `2x+3=14` |
| `notebook-exercises` | `2x=11` |
| `notebook-exercises` | `x=\frac{11}{2}` |
| `notebook-exercises` | `f(x)=x^{3}-4x` |
| `notebook-exercises` | `f^{\prime}(x)=3x^{2}-4x` |
| `notebook-exercises` | `x^{2}=9` |
| `notebook-exercises` | `x=3` |
| `notebook-exercises` | `3x-2=2x+5` |
| `notebook-exercises` | `x-2=5` |
| `notebook-exercises` | `x=7` |
| `calculus-mistakes` | `(x+2)^{2}=x^{2}+4` |
| `calculus-mistakes` | `\frac{x^{2}-9}{x-3}=x+3` |
| `calculus-mistakes` | `f(x)=x^{3}-4x` |
| `calculus-mistakes` | `f^{\prime}(x)=3x^{2}-4x` |
| `graph-labels` | `y=x^{2}` |
| `graph-labels` | `y=2x+1` |
| `graph-labels` | `y=\cos x` |
| `derivative-rules` | `y=(3x+1)^{5}` |
| `derivative-rules` | `y^{\prime}=5(3x+1)^{4}` |
| `derivative-rules` | `f(x)=x^{2}e^{x}` |
| `derivative-rules` | `f^{\prime}(x)=2xe^{x}` |
| `derivative-rules` | `\int(2x+3)dx=x^{2}+3x` |
| `carried-slip` | `3(x-2)=2x+5` |
| `carried-slip` | `3x-2=2x+5` |
| `carried-slip` | `x-2=5` |
| `carried-slip` | `x=7` |
| `carried-slip` | `x^{2}=4x` |
| `carried-slip` | `x=4` |
| `fractions-logs` | `\frac{1}{2}+\frac{1}{3}=\frac{2}{5}` |
| `fractions-logs` | `\ln(xy)=\ln x\cdot\ln y` |
| `fractions-logs` | `x^{2}\cdot x^{3}=x^{6}` |
| `fractions-logs` | `-2x>6` |
| `fractions-logs` | `x>-3` |

## Equations: MathWriting

- Source: MathWriting, a dataset for handwritten mathematical expression recognition (Philippe Gervais, Asya Fadeeva, Andrii Maksai; Google Research), https://arxiv.org/abs/2404.10690, validation split
- Licence: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial, share alike)
- Changes: scaled and moved; coordinates rounded to 0.1; pen-up gaps kept between 60 and 400 ms; whole demo sped up where it would last too long; several equations combined on the page demos

| Demo | MathWriting sample |
|---|---|
| `nested-fractions` | `5ab163930ace66a7` |
| `fourier-integral` | `5989b5b1e647f5f3` |
| `matrix` | `0f784669779f8f1c` |
| `relativity-notes` | `dcd4c0c1ad8bc501` |
| `relativity-notes` | `eb05c50d9755c263` |
| `relativity-notes` | `6b4cb52da10a2776` |
| `relativity-notes` | `40ee8cec9b5df0cb` |
| `relativity-notes` | `ee0a68064ee6d304` |
| `integral-flowchart` | `2538cee5f3076bcd` |
| `integral-flowchart` | `e90edc9c04fabfef` |
| `integral-flowchart` | `48d315741a2f07fc` |
| `integral-flowchart` | `769ca4850c4c9731` |
| `integral-flowchart` | `3224f086b456e697` |

## Boxes, arrows and words: DiDi

- Source: The Digital Ink Diagram data (DiDi) dataset (Philippe Gervais, Thomas Deselaers, Emre Aksan, Otmar Hilliges; Google), https://arxiv.org/abs/2002.09303, validation split
- Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Changes: single elements taken from several drawings and arranged into a new flowchart; boxes stretched; arrows scaled and turned; resampled to 64 points per stroke; pen timing added

| Demo | DiDi drawing | Element |
|---|---|---|
| `integral-flowchart` | `e3f062cb0f45c482` | 2 |
| `integral-flowchart` | `8ef52eb2be3615b3` | 10 |
| `integral-flowchart` | `da0537f28369a5ee` | 5 |
| `integral-flowchart` | `3aa1ff33e4dc25d9` | 2 |
| `integral-flowchart` | `0dcbecc11e931370` | 4 |
| `integral-flowchart` | `2514f8c20683e57f` | 2 |
| `integral-flowchart` | `f9dac2fe41c693d2` | 6 |
| `integral-flowchart` | `33f09178c50d02a4` | 18 |
| `integral-flowchart` | `9ec6a60df79641b7` | 0 |
| `integral-flowchart` | `ad3997f39c7a558f` | 17 |
| `integral-flowchart` | `3b74d84d3a2cb5ce` | 2 |

Because they contain MathWriting or InkForge ink, all demos as a whole, including the flowchart, may only be shared under CC BY-NC-SA 4.0.
