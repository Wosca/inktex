# Test ink: sources and licences

`recognizer_fixtures.json` and `page_fixture.json` contain real handwriting from two public datasets, and numbers computed from it. They are not covered
by this repository's MIT License. The samples were picked by hand among ones the app reads correctly, so they do not measure its accuracy.
`raster_cases.json`, `linkage_cases.json`, `coreml_functions.zip` and the `.onnx` files are made up and contain nobody's handwriting.

Written by `ml/export_ipad_fixtures.py`.

## Equations: MathWriting

- Source: MathWriting, a dataset for handwritten mathematical expression recognition (Philippe Gervais, Asya Fadeeva, Andrii Maksai; Google Research), https://arxiv.org/abs/2404.10690, validation split
- Licence: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial, share alike)

| File | MathWriting sample | Changes |
|---|---|---|
| `recognizer_fixtures.json` | `80aec72d69f19ac8` | timing left out |
| `recognizer_fixtures.json` | `dcecb058b8cb0de3` | none |
| `recognizer_fixtures.json` | `ee85047718693402` | none |
| `page_fixture.json` | `62962a60b5563d0c` | scaled and moved into a box, rounded to 0.01, timing left out |
| `page_fixture.json` | `f04a953c756e3578` | scaled and moved into a box, rounded to 0.01, timing left out |

## Flowchart: DiDi

- Source: The Digital Ink Diagram data (DiDi) dataset (Philippe Gervais, Thomas Deselaers, Emre Aksan, Otmar Hilliges; Google), https://arxiv.org/abs/2002.09303, validation split
- Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Drawing `aa12b87f1c1d3f7a` in `page_fixture.json`. Changes: the words in 2 boxes replaced by equations; resampled to 64 points per stroke; rounded to 0.01

Because it also contains MathWriting ink, `page_fixture.json` as a whole may only be shared under CC BY-NC-SA 4.0.
