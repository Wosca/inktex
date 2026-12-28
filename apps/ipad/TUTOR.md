# AI tutor feedback (iPad)

When you tap **Check** (or after a 2 s pause, if auto-check is on), the app runs this pipeline:

1. **Lines.** Page strokes are split into lines (`Tutor/LineSegmenter.swift`), and InkTeX reads each line on device.
2. **Check.** Gemini gets the line LaTeX and returns a JSON verdict plus a short Socratic hint (`Tutor/GeminiTutorClient.swift`). The default model is `gemini-3.1-flash-lite`. If a model is rate-limited, the client falls back to the next one in the chain.
3. **Handwriting.** The hint is written in neat handwriting:
   - Words come from `Resources/tutor_word_ink.json`. This is a vocabulary pre-written offline by InkForge v3 and read back by InkTeX v2 to check quality. Gemini may only use these words.
   - Hint maths, and any missing word, is generated live on device by the InkForge ONNX bundle (`Tutor/InkForgeEngine.swift`).
4. **Playback.** The overlay plays the ink back using the learned pen-timing model (`Tutor/TutorOverlayView.swift`). Touching the page with the pen un-writes it.

## Setup on the iPad

1. Build and run as usual. No new packages are needed; it reuses `onnxruntime`.
2. Tap **🎓 Tutor settings** and paste a Gemini API key. It is stored in the iPad Keychain only.
3. Copy the `inkforge-ipad-bundle` folder to the iPad (AirDrop or Files), then use **Import InkForge bundle folder…** in Tutor settings. The folder holds:
   - `inkforge_manifest.json`
   - `inkforge_text.onnx`
   - `inkforge_step.onnx`
   - `ink_timing.onnx`

   You can also drop the folder into the app's Documents/models.

   Without the bundle the tutor still works, but it can only write pre-written words and leaves out the maths.

The ONNX files are about 155 MB and are not in git.

## Rebuilding the assets (Windows/Linux, CPU only)

```
# ONNX bundle (fp16 weights, parity-checked against PyTorch)
python apps/ipad/tools/export_inkforge_bundle.py --out <dir>/inkforge-ipad-bundle --fp16-weights

# pre-written word cache (~20 min CPU)
python apps/ipad/tools/build_word_ink.py --out apps/ipad/InkTeX/Resources/tutor_word_ink.json
```

Both scripts force `CUDA_VISIBLE_DEVICES=-1`. Run `--help` to see the checkpoint paths.

## Speed

- On a desktop CPU, one generation step takes about 21 ms for 3 candidates plus CFG rows.
- A typical hint expression is 250–350 steps, so about 2–7 s on device, depending on the chip.
- Cached words cost nothing.
- Gemini Flash-Lite answers in about 1–5 s.
