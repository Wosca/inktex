# AI tutor feedback (iPad)

Tap **Check** to start immediately. With auto-check on, the app starts recognition and the on-device check 250 ms after pen lift. At Balanced sensitivity, complete work gets its marks at 550 ms for a correct step or 850 ms for a mistake. Work that needs Gemini goes to it at 950 ms. These times are measured from pen lift, and the tutor stays quiet on unfinished work. Quick and Relaxed scale the settle times by 0.75× and 1.5×. Putting the pen down again cancels the pending check.

The check uses this pipeline:

1. **Lines.** Page strokes are split into lines (`Tutor/LineSegmenter.swift`), and InkTeX reads each line on device.
2. **Check, tier 1 (on device).** If **Check on this iPad first** is on (the default), `Tutor/TutorCASDiagnoser.swift` gives the lines to `StepChecker` from the `Packages/InkTeXCAS` package. This is the same checker that marks Full page mode. It is written in Swift, works offline and needs no API key.
   - The checker marks each line as correct, wrong, incomplete or probably misread, or leaves it without a mark. The first wrong line becomes the verdict. Lines that carry on an earlier slip are not called wrong again.
   - A line that was probably misread, or read with a confidence of 0.4 or less, is never called a mistake. The reader's other readings go to the checker too.
   - The work is correct only if every line below the first has a mark that says so. The first line is usually the exercise.
   - If some line has no mark, tier 2 takes over when there is an API key. Without a key the chip shows **No mistakes found**: nothing is wrong as far as the checker can tell, but not every line is confirmed.
   - Each kind of slip has a short question that the pre-written vocabulary can write. The hint maths is a piece of the student's own work, never the answer. The corrected line only appears with **Explain**.
   - The status chip shows `CAS · N ms` or `Gemini`. **Last check** in Tutor settings lists the mark of every line.
3. **Check, tier 2.** Gemini gets the line LaTeX and returns a JSON verdict plus a short Socratic hint (`Tutor/GeminiTutorClient.swift`). The default model is `gemini-3.1-flash-lite`. If a model is rate-limited, the client falls back to the next one in the chain.
4. **Handwriting.** The hint is written in neat handwriting:
   - Words come from `Resources/tutor_word_ink.json`. This is a vocabulary pre-written offline by InkForge v3 and read back by InkTeX v2 to check quality. Gemini may only use these words.
   - Hint maths, and any missing word, is generated live on device by the InkForge ONNX bundle (`Tutor/InkForgeEngine.swift`).
5. **Playback.** The overlay plays the ink back using the learned pen-timing model (`Tutor/TutorOverlayView.swift`). Touching the page with the pen un-writes it.

## Setup on the iPad

1. Build and run as usual. To sign with your own team, create `Config/Local.xcconfig` with `DEVELOPMENT_TEAM = <your team id>`. Git ignores that file, so the project itself never holds a team.
2. Tap **🎓 Tutor settings** and paste a Gemini API key. It is stored in the iPad Keychain only. The key is optional: without one, only the on-device check works.
3. Copy the `inkforge-ipad-bundle` folder to the iPad (AirDrop or Files), then use **Import InkForge bundle folder…** in Tutor settings. The folder holds:
   - `inkforge_manifest.json`
   - `inkforge_text.onnx`
   - `inkforge_step.onnx`
   - `ink_timing.onnx`

   You can also drop the folder into the app's Documents/models.

   Without the bundle the tutor still works, but it can only write pre-written words and leaves out the maths.

The ONNX files are about 155 MB and are not in git.

## Notebook page

The switcher at the top left changes between **InkTeX** and **Notebook**. Both pages share the reader, the settings and the tutor. On the Notebook page the feedback comes in steps (`Notebook/`), and each tap on the underline, or squeeze of Apple Pencil Pro, shows one more: **Underline**, **Visual**, **Nudge**, **Explain**. Only Explain shows the corrected line.

## Tests

- `InkTeXTests/TutorCASDiagnoserTests.swift` has 147 pieces of work with the expected status and line, and the list of those where the checker answers something else, with the reason.
- `InkTeXTests/TutorPlaybackTests.swift` covers playback, cancellation and when an automatic check starts.
- `tools/peel_harness/run.sh` checks the Notebook's hint steps on the Mac, without a simulator.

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
