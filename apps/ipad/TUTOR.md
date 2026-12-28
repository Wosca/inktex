# AI tutor feedback (iPad)

There are three places that check your working. All of them use the same on-device checker, `StepChecker` from the `Packages/InkTeXCAS` package:

- **Full page** and the **Notebook** find every exercise on the page and mark it by themselves, a moment after the pen lifts. They never use Gemini.
- **Single equation** has the tutor described in the next section. It can ask Gemini when the checker has no opinion.

## Single equation

Tap **Check** to start immediately. With auto-check on, the app starts recognition and the on-device check 250 ms after pen lift. At Balanced sensitivity, complete work gets its marks at 550 ms for a correct step or 850 ms for a mistake. Work that needs Gemini goes to it at 950 ms. These times are measured from pen lift, and the tutor stays quiet on unfinished work. Quick and Relaxed scale the settle times by 0.75× and 1.5×. Putting the pen down again cancels the pending check.

The check uses this pipeline:

1. **Lines.** Page strokes are split into lines (`Tutor/LineSegmenter.swift`), and InkTeX reads each line on device.
2. **Check, tier 1 (on device).** If **Check on this iPad first** is on (the default), `Tutor/TutorCASDiagnoser.swift` gives the lines to `StepChecker` from the `Packages/InkTeXCAS` package. The checker is written in Swift, works offline and needs no API key.
   - The checker marks each line as correct, wrong, incomplete or probably misread, or leaves it without a mark. The first wrong line becomes the verdict. Lines that carry on an earlier slip are not called wrong again.
   - A line that was probably misread, or read with a confidence of 0.4 or less, is never called a mistake. The reader's other readings go to the checker too.
   - The work is correct only if every line below the first has a mark that says so. The first line is usually the exercise.
   - If some line has no mark, tier 2 takes over when there is an API key. Without a key the tutor says how it read that line and what the checker can say about it (`Tutor/TutorRemark.swift`), for example "This is an equation for x. Write the next step below it." It never says that all is well when a line is open.
   - **Check** always gets an answer. The automatic check stays quiet about a line that only starts an exercise.
   - A correct line can carry a note, such as a better way to write a derivative. The tutor shows it too.
   - Each kind of slip has a short question that the pre-written vocabulary can write. The hint maths is a piece of the student's own work, never the answer. The corrected line only appears with **Explain**.
   - The status chip shows `CAS · N ms` or `Gemini`. **Last check** in Tutor settings lists the mark of every line.
3. **Check, tier 2.** Gemini gets the line LaTeX and returns a JSON verdict plus a short Socratic hint (`Tutor/GeminiTutorClient.swift`). The default model is `gemini-3.1-flash-lite`. If a model is rate-limited, the client falls back to the next one in the chain.
4. **Hint.** It is typeset at once. With **Handwritten explanations** on, it is written in neat handwriting instead:
   - Words come from `Resources/tutor_word_ink.json`. This is a vocabulary pre-written offline by InkForge v3 and read back by InkTeX v2 to check quality. Gemini may only use these words.
   - Hint maths, and any missing word, is generated live on device by the InkForge ONNX bundle (`Tutor/InkForgeEngine.swift`).
5. **Playback.** For handwritten hints, the overlay plays the ink back using the learned pen-timing model (`Tutor/TutorOverlayView.swift`). Touching the page with the pen un-writes it.

## Setup on the iPad

1. Build and run as usual. To sign with your own team, create `Config/Local.xcconfig` with `DEVELOPMENT_TEAM = <your team id>`. Git ignores that file, so the project itself never holds a team.
2. Tap **🎓 Tutor settings** and paste a Gemini API key. It is stored in the iPad Keychain only. The key is optional: without one, only the on-device check works.
3. Only for handwritten explanations: copy the `inkforge-ipad-bundle` folder to the iPad (AirDrop or Files), then use **Import InkForge bundle folder…** in Tutor settings. The folder holds:
   - `inkforge_manifest.json`
   - `inkforge_text.onnx`
   - `inkforge_step.onnx`
   - `ink_timing.onnx`

   You can also drop the folder into the app's Documents/models.

   Without the bundle, or with the switch off (the default), explanations are typeset and InkForge takes no memory.

The ONNX files are about 155 MB and are not in git.

## Notebook page

The switcher at the top left changes between **InkTeX** and **Notebook**. Each page keeps its own drawing. Both share the reader, the page coordinator (`Inference/Page/SharedCoordinator.swift`) and the settings, so only one set of models is in memory.

- **Reading and marks.** The Notebook uses the same `PageSession` and `PageReview` as Full page. The page coordinator finds the lines, boxes and arrows, InkTeX v4 reads each line, and the checker follows each exercise. Exercises may stand side by side. A line that is still being written gets no mark.
- **Signs.** A tick is a correct line, and a faint tick is a line that only carries on an earlier slip. An underline shows where a slip is. Dots mean that something is missing, and a question mark means that the line was probably misread.
- **Hints.** Each tap on a mark, or squeeze of Apple Pencil Pro, shows one more step: **Underline**, **Visual**, **Nudge**, **Explain**. Only Explain shows the corrected line. For unfinished work the first tap only says that something is missing.
- **Readings.** The small formula next to a line is what the reader read. Tap it to see the other readings, to correct it, and to see what the checker says about a line without a mark.
- **Without the page coordinator** the Notebook splits the page into lines itself (`LineAnalyzer` in the same file), which only works for one column, and offers the download.
- **Handwritten explanations** is a switch in the page's menu. If InkForge is not installed, it offers the import.

## Tests

- `InkTeXTests/TutorCASDiagnoserTests.swift` has 147 pieces of work with the expected status and line, and the list of those where the checker answers something else, with the reason.
- `InkTeXTests/TutorPlaybackTests.swift` covers playback, cancellation, when an automatic check starts, and what **Check** says about lines without a mark.
- `InkTeXTests/HonestResultsTests.swift` covers the verdict of a whole page, the Notebook's signs and its hints.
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
