# InkTeXCAS

The maths engine of the InkTeX iPad app. It reads LaTeX as students write it, checks each line of working against the ones above, and names the slip. Pure Swift on Foundation, with no dependencies, under the MIT licence of this repository.

```swift
import InkTeXCAS

let checker = StepChecker()
let marks = checker.check([MathLine(latex: "3(x-2)=2x+5"), MathLine(latex: "3x-2=2x+5")])
marks[1]?.level       // .wrong
marks[1]?.hint        // what to look at, with maths between dollar signs
marks[1]?.correction  // LaTeX of the line as it should be
```

A line without a mark (`nil`) was not judged: it stands on its own, or the engine is not sure. It never calls a line wrong because it could not read or finish it. `checker.about(line)` says in a sentence what such a line is, for example "This is an equation for $x$. Write the next step below it."

Keep one `StepChecker` for a page. It remembers what it has worked out, so only lines that changed, and those below them, are checked again. Call `StepChecker.prepare()` once in the background when the app starts: the first page is then as fast as the others.

## Where things are

| Folder | What it does |
|---|---|
| `Parsing` | LaTeX to expressions, with the readings a notation allows |
| `Number`, `Expression`, `Algebra` | Exact numbers, expressions, polynomials, simplification |
| `Calculus`, `Solving` | Derivatives, integrals, limits; equations, inequalities, systems |
| `Numeric` | Fast comparison of two expressions at many points |
| `Diagnosis` | Common slips as rewrites of a line, with their explanations |
| `Checking` | Which line follows from which, one topic per file |
| `Graph` | Labels and features of sketched graphs |

## Tests

```bash
swift test                            # everything, takes several minutes in a debug build
swift test --skip RobustnessTests     # without the damaged and random pages
swift test -c release --filter Speed  # the time limits are only checked in a release build
```

Most cases are plain text in [`Tests/InkTeXCASTests/Pages`](Tests/InkTeXCASTests/Pages). Each row is one page, with the marks it should get and words that must appear in the text next to them:

```
-w :: 2(x+3)=14 ;; 2x+3=14
```

`-` is no mark, `c` correct, `w` wrong, `i` incomplete, `m` probably misread. `;;` separates lines, and `|` separates readings of the same handwriting.

To try a page by hand:

```bash
echo '2(x+3)=14 ;; 2x+3=14' | swift run -c release casprobe --all --time
```

Every line has a time limit. When it runs out the engine says nothing, because a guess may be wrong. A debug build can count looks at the clock instead of real time, so the time runs out at the same place in every run:

```bash
swift run casprobe --pace 20 --budget 2 < pages.txt   # 100 looks for each line
```

When you add a rule, add rows for the slip and also for correct working that looks like it. A correct line marked as wrong is the worst thing this engine can do.
