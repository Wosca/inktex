import SwiftUI
import XCTest
@testable import InkTeX

/// A deterministic MDN head: two strokes, then EOS. It can also interrupt a decoder step.
private final class ScriptedBackend: InkForgeStepBackend {
    let pens = [0, 0, 1, 0, 1, 2]
    var steps = 0
    var ends = 0
    var onStep: ((Int) -> Void)?
    var liftJump: Float = 0.45

    func begin(tokenRows: [[Int64]], style: [Float], maxSteps: Int) throws {
        expect(tokenRows == [[1, 4, 2], [1, 2, 0]], "stream must use a single CFG pair")
    }

    func step(features: [[Float]], offset: Int, cfgScale: Float) throws -> [Float] {
        expect(cfgScale == 1.5 && offset == steps && features.count == 1, "wrong streaming decoder input")
        steps += 1
        onStep?(offset)
        let dx: Float = offset == 3 ? liftJump : 0.45
        var head: [Float] = [0, dx, Float(offset % 2) * 0.55, -20, -20, 0, -100, -100, -100]
        head[6 + pens[offset]] = 100
        return head
    }

    func end() { ends += 1 }

    func generator(maxSteps: Int = 480) -> InkForgeGenerator {
        InkForgeGenerator(tokenizer: InkForgeTokenizer(tokens: ["pad", "bos", "eos", "unk", "x"], spellFunctions: nil),
                          sampling: InkForgeSamplingConfig(temperature: 0.9, cfgScale: 3, mdnComponents: 1),
                          style: [], backend: self, maxStepsCap: maxSteps)
    }
}

private func expect(_ condition: @autoclosure () -> Bool, _ message: String, file: StaticString = #filePath, line: UInt = #line) {
    XCTAssertTrue(condition(), message, file: file, line: line)
}

/// How the tutor's ink is laid out and played back, and when a check starts by itself.
final class TutorPlaybackTests: XCTestCase {
    static let start = Date(timeIntervalSinceReferenceDate: 0)
    static let page: [TStroke] = [[TPoint(35, 70), TPoint(53, 100)], [TPoint(70, 100), TPoint(90, 70)]]
    static let lines = [TutorLine(index: 1, latex: "x=2", strokeIndices: [0, 1], box: InkGeometry.bbox(page))]
    static let verdict = TutorVerdict(status: .error, errorLine: 1, errorRegion: .right,
                                      hintMath: "x", hintWords: "what?", explanation: "")

    private func words() throws -> [(String, WordInk)] {
        let cache = try XCTUnwrap(WordInkCache.loadBundled())
        return try ["what", "?"].map { ($0, try XCTUnwrap(cache.words[$0])) }
    }

    func testBothPacesDrawTheSame() throws {
        let words = try words()
        Self.compare(human: try Self.stream(mode: .streamHuman, words: words), fast: try Self.stream(mode: .streamMaxSpeed, words: words))
    }

    func testMarksAndWordsWithoutMath() throws { Self.marksAndWordsOnly(words: try words()) }

    func testPreferences() {
        let suite = "TutorPlaybackTests.\(UUID())"
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }
        let picker = AppStorage(wrappedValue: TutorPreferences.playbackModeDefault,
                                TutorPreferences.playbackModeKey, store: defaults)
        expect(picker.wrappedValue == .streamHuman && TutorPreferences.playbackMode(in: defaults) == .streamHuman,
               "Human pace must be the default")
        picker.wrappedValue = .streamMaxSpeed
        expect(TutorPlaybackMode.streamMaxSpeed.label == "Fast"
               && defaults.string(forKey: TutorPreferences.playbackModeKey) == "streamMaxSpeed"
               && TutorPreferences.playbackMode(in: UserDefaults(suiteName: suite)!) == .streamMaxSpeed,
               "Fast must retain the existing stored value")
        picker.wrappedValue = .streamHuman
        expect(TutorPreferences.playbackMode(in: defaults) == .streamHuman, "Human pace must persist")
        defaults.set("invalid", forKey: TutorPreferences.playbackModeKey)
        expect(TutorPreferences.playbackMode(in: defaults) == .streamHuman, "unknown stored values must fall back")

        let pacePicker = AppStorage(wrappedValue: TutorPreferences.autoCheckPaceDefault,
                                    TutorPreferences.autoCheckPaceKey, store: defaults)
        expect(pacePicker.wrappedValue == .balanced && TutorPreferences.autoCheckPace(in: defaults) == .balanced,
               "Balanced must be the default sensitivity")
        for pace in TutorAutoCheckPace.allCases {
            pacePicker.wrappedValue = pace
            expect(TutorPreferences.autoCheckPace(in: UserDefaults(suiteName: suite)!) == pace,
                   "\(pace.label) sensitivity must persist")
        }
        defaults.set("invalid", forKey: TutorPreferences.autoCheckPaceKey)
        expect(TutorPreferences.autoCheckPace(in: defaults) == .balanced, "unknown sensitivity must fall back to Balanced")
    }

    func testUnfinishedLines() {
        let dangling = [
            "1+1=", "2x+", #"\sin(x"#, #"\frac{d}{dx}"#, "x^", #"\frac{\partial z}{\partial y}"#,
            "x<", "x>", "x,", "x/", "x-", #"x\times"#, #"x\cdot\,"#, #"x\div"#, #"x\pm"#, #"x\mp"#,
            #"x\leq"#, #"x\geq"#, "[x+1", #"\left\{ x"#, #"x_{}"#, #"x^{2+}"#,
            #"\sin"#, #"\cos"#, #"\tan"#, #"\ln"#, #"\log"#, #"\sqrt"#, ""
        ]
        let complete = [
            "1+1=5", "1+1=2", #"\frac{\partial z}{\partial y}=2y"#, #"\frac{d}{dx}\sin(x^2)=\cos(x^2)"#,
            #"x^{2}+\sqrt{3}"#, #"\left\{ [1,2], 3 \right\}"#, #"\sin x"#, #"\frac{distance}{dx}"#,
            #"\frac{d}{dx}(x^2)"#, "2x-3", "z = x^2 - y^2"
        ]
        for latex in dangling {
            expect(TutorCompletionDetector.isDangling(latex), "should flag dangling LaTeX \(latex.debugDescription)")
        }
        for latex in complete {
            expect(!TutorCompletionDetector.isDangling(latex), "should accept complete LaTeX \(latex.debugDescription)")
        }
    }

    func testDelays() {
        let cases: [(TutorAutoCheckPace, Double, Double, Double)] = [
            (.quick, 412.5, 637.5, 712.5), (.balanced, 550, 850, 950), (.relaxed, 825, 1275, 1425)
        ]
        for (pace, correct, error, fallback) in cases {
            let schedule = TutorAutoCheckSchedule(liftedAt: .now, pace: pace)
            expect(schedule.delay(for: .init(lastLatex: "1+1=2", casStatus: .correct)) == .milliseconds(correct),
                   "\(pace.label) correct delay")
            expect(schedule.delay(for: .init(lastLatex: "1+1=5", casStatus: .error)) == .milliseconds(error),
                   "\(pace.label) error delay")
            expect(schedule.delay(for: .init(lastLatex: #"y'+y=0"#, casStatus: nil)) == .milliseconds(fallback),
                   "\(pace.label) Gemini fallback delay")
            expect(schedule.delay(for: .init(lastLatex: "z=x^2-y^2", casStatus: .incomplete)) == nil,
                   "\(pace.label) should stay quiet for CAS incomplete")
            for status: TutorVerdict.Status? in [nil, .incomplete, .error, .correct] {
                expect(schedule.delay(for: .init(lastLatex: "2x+", casStatus: status)) == nil,
                       "\(pace.label) dangling work must stay quiet regardless of CAS")
            }
        }

        let target = Duration.milliseconds(550)
        for (elapsed, remaining) in [(400, 150), (550, 0), (620, 0)] {
            expect(TutorAutoCheckSchedule.remainingWait(target: target, elapsed: .milliseconds(elapsed)) == .milliseconds(remaining),
                   "\(elapsed) ms of speculation must leave \(remaining) ms to settle")
        }
    }

    // MARK: Checks that start by themselves

    private static func ink(shiftedBy dx: Double = 0, lines: Int = 1) -> [RawStroke] {
        (0..<lines).flatMap { row in
            page.map { stroke in RawStroke(points: stroke.map { RawStrokePoint(x: $0.x + dx, y: $0.y + 160 * Double(row), timeMs: nil) }) }
        }
    }

    private static let bounds = CGSize(width: 800, height: 500)

    @MainActor
    private func waitUntil(_ what: String, _ condition: () -> Bool, file: StaticString = #filePath, line: UInt = #line) async throws {
        for _ in 0..<500 where !condition() { try await Task.sleep(for: .milliseconds(10)) }
        XCTAssertTrue(condition(), what, file: file, line: line)
    }

    @MainActor
    func testPenDownStopsACheck() async throws {
        let tutor = TutorCoordinator()
        var read = 0, keyReads = 0
        let key: () -> String? = { keyReads += 1; return nil }

        let early = TutorAutoCheckSchedule(liftedAt: .now, pace: .balanced)
        tutor.check(page: Self.ink(), canvasSize: Self.bounds, apiKey: key, automatic: early) { _ in
            read += 1
            return TutorReading(latex: "1+1=2")
        }
        tutor.dismiss()
        try await Task.sleep(until: early.liftedAt.advanced(by: .milliseconds(300)), clock: .continuous)
        XCTAssertEqual(read, 0, "pen-down before 250 ms must stop the reading")
        XCTAssertEqual(tutor.phase, .idle)

        // The reading only comes back after the pen is down again.
        tutor.clearPage()
        let late = TutorAutoCheckSchedule(liftedAt: .now, pace: .quick)
        var resume: CheckedContinuation<TutorReading, Never>?
        await withCheckedContinuation { (started: CheckedContinuation<Void, Never>) in
            tutor.check(page: Self.ink(), canvasSize: Self.bounds, apiKey: key, automatic: late) { _ in
                await withCheckedContinuation { continuation in
                    resume = continuation
                    started.resume()
                }
            }
        }
        tutor.dismiss()
        resume?.resume(returning: TutorReading(latex: "1+1=5"))
        try await Task.sleep(until: late.liftedAt.advanced(by: .milliseconds(1000)), clock: .continuous)
        XCTAssertEqual(tutor.phase, .idle)
        XCTAssertTrue(tutor.lineLatex.isEmpty && !tutor.canvasInk.hasInk && keyReads == 0, "a stale reading must not show up")
    }

    @MainActor
    func testAutomaticChecks() async throws {
        let tutor = TutorCoordinator()
        var read = 0, keyReads = 0
        let key: () -> String? = { keyReads += 1; return nil }
        // Unfinished work and an exercise without working stay quiet.
        for latex in ["1+1=", "z=x^2-y^2", "y'+y=0", #"x^2=9"#] {
            tutor.clearPage()
            let schedule = TutorAutoCheckSchedule(liftedAt: .now, pace: .quick), before = read
            for _ in 0..<2 {
                tutor.check(page: Self.ink(), canvasSize: Self.bounds, apiKey: key, automatic: schedule) { _ in
                    read += 1
                    return TutorReading(latex: latex)
                }
            }
            try await Task.sleep(until: schedule.liftedAt.advanced(by: .milliseconds(1000)), clock: .continuous)
            XCTAssertEqual(read, before + 1, "the same ink is read once")
            XCTAssertTrue(tutor.phase == .idle && tutor.verdict == nil && !tutor.canvasInk.hasInk && keyReads == 0, latex)
        }

        func check(_ lines: [String], dx: Double) {
            var next = 0
            tutor.check(page: Self.ink(shiftedBy: dx, lines: lines.count), canvasSize: Self.bounds, apiKey: key,
                        automatic: TutorAutoCheckSchedule(liftedAt: .now, pace: .quick)) { _ in
                next += 1
                return TutorReading(latex: lines[next - 1])
            }
        }
        check(["1+1=2"], dx: 1)
        try await waitUntil("a checkmark") { tutor.phase == .showing }
        XCTAssertEqual(tutor.canvasInk.playback.strokes.map(\.role), [.check])

        check(["1+1=5"], dx: 2)
        try await waitUntil("a verdict") { tutor.verdict?.status == .error && tutor.phase != .writing }
        XCTAssertEqual(tutor.canvasInk.playback.strokes.first?.role, .underline)
        XCTAssertTrue(tutor.canvasInk.playback.strokes.contains { $0.role == .arrow })
        XCTAssertTrue(tutor.canvasInk.playback.strokes.contains { $0.role == .hintWords }, "words are written without the handwriting model")
        XCTAssertNotNil(tutor.canvasInk.hintFocus)
        XCTAssertNil(tutor.canvasInk.hintFocus?.reference)
        XCTAssertEqual(tutor.phase, .showing)
        tutor.dismiss()
        XCTAssertNil(tutor.canvasInk.hintFocus)
        XCTAssertFalse(tutor.isShowingFeedback)

        // Nothing certain to say about the second line, and no key: neither a failure nor a checkmark.
        XCTAssertEqual(keyReads, 0)
        check(["z=x^2-y^2", "w=x+y"], dx: 3)
        try await waitUntil("the end of the check") { tutor.phase == .undecided }
        XCTAssertEqual(keyReads, 1)
        XCTAssertEqual(tutor.note(explains: false)?.hasPrefix("Line 2 was read as $w=x+y$. "), true, tutor.remark ?? "")
        XCTAssertNil(tutor.verdict)
        XCTAssertFalse(tutor.canvasInk.hasInk)
    }

    @MainActor
    func testCheckButton() async throws {
        let tutor = TutorCoordinator()
        for (latex, phase) in [("1+1=2", TutorCoordinator.Phase.showing), ("y'+y=0", TutorCoordinator.Phase.undecided)] {
            tutor.check(page: Self.ink(), canvasSize: Self.bounds, apiKey: { nil }) { _ in TutorReading(latex: latex) }
            XCTAssertEqual(tutor.phase, .reading, "starts at once, also on ink that was checked before")
            try await waitUntil(latex) { tutor.phase == phase }
        }
        // Ink that was hardly read is nobody's mistake.
        tutor.check(page: Self.ink(), canvasSize: Self.bounds, apiKey: { nil }) { _ in TutorReading(latex: "1+1=5", confidence: 0.2) }
        try await waitUntil("a doubtful reading") { tutor.phase == .undecided }
        XCTAssertNil(tutor.verdict)
        XCTAssertEqual(tutor.note(explains: false), "Read as $1+1=5$. I'm not sure of this reading. Try writing it more clearly.")
        tutor.check(page: Self.ink(), canvasSize: Self.bounds, apiKey: { nil }) { _ in TutorReading(latex: "") }
        try await waitUntil("no reading") { tutor.phase == .undecided }
        XCTAssertEqual(tutor.note(explains: false), "I couldn't read this.")
    }

    /// Check never ends in silence, and never praises what it did not check.
    @MainActor
    func testCheckAlwaysAnswers() async throws {
        let tutor = TutorCoordinator()
        func check(_ lines: [String]) async throws {
            var next = 0
            tutor.check(page: Self.ink(lines: lines.count), canvasSize: Self.bounds, apiKey: { nil }) { _ in
                next += 1
                return TutorReading(latex: lines[next - 1])
            }
            try await waitUntil(lines.joined(separator: " | ")) { [.showing, .undecided].contains(tutor.phase) }
        }
        try await check([#"\frac{dy}{dx}4\cos(x)=4\sin(x)"#])
        XCTAssertEqual(tutor.verdict?.status, .error)
        XCTAssertEqual(tutor.note(explains: true)?.hasPrefix(#"The derivative of $\cos x$ is $-\sin x$, with a minus."#), true, tutor.verdict?.explanation ?? "")
        XCTAssertTrue(tutor.canvasInk.playback.strokes.contains { $0.role == .underline })

        try await check(["(x-2)^2=x^2-4"])
        XCTAssertEqual(tutor.verdict?.status, .error)
        XCTAssertNotNil(tutor.note(explains: true))

        try await check([#"\sin(2x)=2\sin(x)"#])
        XCTAssertNil(tutor.verdict)
        XCTAssertEqual(tutor.note(explains: false), #"Read as $\sin(2x)=2\sin(x)$. This is only true for some $x$. As a rule, it would be $\sin(2x)=2\sin x\cos x$."#)

        try await check(["x^2-5x+6=0"])
        XCTAssertNil(tutor.verdict)
        XCTAssertEqual(tutor.note(explains: false), "Read as $x^2-5x+6=0$. This is an equation for $x$. Write the next step below it.")

        // Right, with something worth knowing.
        try await check([#"\frac{dy}{dx}4\cos(x)=-4\sin(x)"#])
        XCTAssertEqual(tutor.verdict?.status, .correct)
        XCTAssertEqual(tutor.note(explains: false)?.contains(#"$\frac{d}{dx}$"#), true)

        // Right so far. The first answer says that something is missing, not what.
        try await check(["x^2=9", "x=3"])
        XCTAssertEqual(tutor.verdict?.status, .incomplete)
        let nudge = try XCTUnwrap(tutor.note(explains: false))
        XCTAssertTrue(nudge.hasPrefix("Right so far, but something is missing"), nudge)
        XCTAssertFalse(nudge.contains("-3"), nudge)
        XCTAssertEqual(tutor.note(explains: true)?.contains("-3"), true)
        XCTAssertEqual(tutor.readout, "1  $x^2=9$\n2  … $x=3$")
    }

    // MARK: Playback

    static func opening(_ mode: TutorPlaybackMode, verdict: TutorVerdict = verdict) -> FeedbackComposer.Opening {
        FeedbackComposer.begin(page: page, lines: lines, verdict: verdict,
                               canvasWidth: 800, canvasHeight: 500, mode: mode, seed: 42)
    }

    static func stream(mode: TutorPlaybackMode, words: [(String, WordInk)]) throws -> TutorInkPlayback {
        let markStart = ContinuousClock.now
        let opening = opening(mode)
        let markTime = markStart.duration(to: .now)
        expect(markTime < .milliseconds(50), "marks took more than 50 ms to lay out")
        let margin = opening.margin!
        expect(abs(margin.glyphHeight - 0.60 * InkGeometry.glyphScale(page)) < 0.001, "wrong math scale")
        expect(opening.footprint.map { $0.x0 == margin.origin.x && $0.y0 == margin.origin.y && $0.width > 0 && $0.height > 0 } == true,
               "an error opening reports the hint footprint (the Notebook page's sticky note sits there)")
        expect(margin.mathPoint(TPoint(0, 0)) == margin.origin, "math must be anchored at its origin")
        expect(opening.strokes.map(\.role) == [.underline, .arrow, .arrow, .arrow], "marks must precede math")
        var playback = TutorInkPlayback()
        playback.begin(with: opening.strokes, mode: mode, at: start)
        let marks = playback.strokes
        expect(marks[0].startMs == 0, "marks must play immediately")
        expect(matches(marks[1].startMs - marks[0].endMs, mode.markLiftMs), "underline-to-arrow lift")
        expect(matches(marks[2].startMs - marks[1].endMs, mode.strokeLiftMs)
               && matches(marks[3].startMs - marks[2].endMs, mode.strokeLiftMs), "arrowhead lifts")

        let backend = ScriptedBackend()
        var timed = 0
        var offsets: [Int] = []
        try backend.generator().stream(verdict.hintMath, seed: 11) { raw in
            offsets.append(backend.steps)
            var baselineDuration = 0.0
            let ink = margin.mathInk(raw, mode: mode) { points in
                timed += 1
                let times = InkTiming.heuristicTimes([points], glyphHeight: margin.glyphHeight)[0]
                baselineDuration = times.last!
                return times
            }
            if mode == .streamHuman {
                expect(matches(ink.endMs, baselineDuration * 0.62), "Human math draw duration must scale by 0.62")
            }
            let now = start.addingTimeInterval(Double(backend.steps) * 0.030)
            playback.appendMath(ink, at: now)
            if offsets.count == 1 {
                let first = playback.strokes[4]
                let arrival = playback.playheadMs(at: now)
                expect(backend.steps < backend.pens.count && arrival < marks.last!.endMs,
                       "first math stroke must buffer while the marks are drawing, before EOS")
                expect(matches(first.startMs, marks.last!.endMs + mode.markLiftMs),
                       "buffered math must wait for the arrow and its lift")
                expect(first.visiblePoints(at: arrival).isEmpty && !first.visiblePoints(at: first.startMs).isEmpty,
                       "buffered math must first become visible exactly when scheduled")
            }
        }
        expect(backend.steps == 6 && backend.ends == 1, "the completed stream must release the backend")
        let math = playback.strokes.filter { $0.role == .hintMath }
        expect(offsets == [3, 5], "both modes must stream two complete strokes at pen lifts")
        expect(math.map { $0.points.count } == [10, 2], "both modes must split and smooth the pen strokes")
        expect(matches(math[1].startMs - math[0].endMs, mode.strokeLiftMs), "math stroke lift")
        switch mode {
        case .streamHuman:
            expect(timed == 2, "Human pace must call learned timing once per stroke")
            let legacyTimes = InkTiming.heuristicTimes(marks.map(\.points), glyphHeight: InkGeometry.glyphScale(page))
            let legacyFactor = min(1, 700 / legacyTimes.last!.last!)
            for (stroke, ticks) in zip(marks, legacyTimes) {
                expect(matches(stroke.endMs - stroke.startMs, (ticks.last! - ticks.first!) * legacyFactor * 0.62),
                       "Human mark draw duration must scale by 0.62")
            }
        case .streamMaxSpeed:
            expect(timed == 0, "Fast must bypass learned timing")
            expect(matches(marks[0].endMs, 100) && matches(marks[3].endMs - marks[1].startMs, 140),
                   "Fast must draw a 100 ms underline and a 140 ms arrow")
            expect(math.allSatisfy { (44.999...85.001).contains($0.endMs - $0.startMs) },
                   "Fast math strokes must take 45–85 ms")
        }
        expect(math.flatMap(\.points).allSatisfy {
            (margin.canvas.x0...margin.canvas.x1).contains($0.x) && (margin.canvas.y0...margin.mathBottom).contains($0.y)
        }, "math escaped the canvas")

        let mathBounds = playback.mathBounds!
        let hint = FeedbackComposer.words(words, below: mathBounds, in: margin, mode: mode)
        let box = InkGeometry.bbox(hint.map(\.points))
        expect(box.y0 > mathBounds.y1 + 2 && box.y1 <= margin.canvas.y1, "words must sit below actual math")
        playback.appendWords(hint, at: start.addingTimeInterval(0.180))
        let firstWord = playback.strokes.first { $0.role == .hintWords }!
        expect(matches(firstWord.startMs - math.last!.endMs, mode.lineReturnMs), "line return before words")
        assertSinglePen(playback)
        return playback
    }

    static func matches(_ actual: Double, _ expected: Double) -> Bool {
        abs(actual - expected) < 0.001
    }

    static func assertSinglePen(_ playback: TutorInkPlayback) {
        let strokes = playback.strokes
        for (i, stroke) in strokes.enumerated() {
            expect(stroke.points.count == stroke.times.count, "each ink point needs a timestamp")
            for later in strokes.dropFirst(i + 1) {
                expect(stroke.endMs <= later.startMs, "strokes \(i) and \(later.role) overlap")
            }
            if stroke.endMs > stroke.startMs {
                let middle = (stroke.startMs + stroke.endMs) / 2
                expect(playback.activeStrokeIndex(at: middle) == i, "tip must track the active stroke")
            }
            if i + 1 < strokes.count {
                let middle = (stroke.endMs + strokes[i + 1].startMs) / 2
                expect(playback.activeStrokeIndex(at: middle) == nil, "tip must disappear during a lift")
            }
        }
        expect(playback.activeStrokeIndex(at: strokes.last!.endMs) == nil, "tip must disappear after playback")
    }

    static func compare(human: TutorInkPlayback, fast: TutorInkPlayback) {
        expect(human.strokes.map(\.points) == fast.strokes.map(\.points),
               "Fast must produce exactly the same smoothed geometry as Human pace")
        // Measured on this fixture before the retiming change, with the three old phase durations summed.
        let legacySerialMs = 4_377.886007512419
        let legacyOverlappingMs = 3_767.886007512419
        let humanMs = human.strokes.last!.endMs
        let speedup = legacySerialMs / humanMs
        expect((1.5...1.7).contains(speedup) && humanMs < legacyOverlappingMs,
               "Human pace total must be about 1.6 times faster for the same amount of writing")
    }

    func testLateMathAndPenLift() throws { try Self.lateMathAndPenLift() }

    func testCancellation() async throws { try await Self.cancellation() }

    static func lateMathAndPenLift() throws {
        let mode = TutorPlaybackMode.streamMaxSpeed
        let opening = opening(mode)
        let margin = opening.margin!
        var playback = TutorInkPlayback()
        playback.begin(with: opening.strokes, mode: mode, at: start)
        let backend = ScriptedBackend()
        backend.liftJump = 4
        let arrival = start.addingTimeInterval(1)
        try backend.generator().stream(verdict.hintMath, seed: 11) { raw in
            let ink = margin.mathInk(raw, mode: mode) { _ in
                expect(false, "Fast must never ask for learned timing")
                return []
            }
            playback.appendMath(ink, at: arrival)
        }
        let math = playback.strokes.suffix(2)
        expect(matches(math.first!.startMs, 1000), "late math must start at the current playhead")
        let gap = (math.last!.points[0] - math.first!.points.last!).length
        let second = math.last!.points
        expect(gap > 3 * margin.glyphHeight && second.count == 2 && (second[1] - second[0]).length < margin.glyphHeight,
               "pen-up travel must never enter either drawn path")
        let dot = margin.mathInk([TPoint(0, 0)], mode: mode) { _ in [] }
        playback.appendMath(dot, at: arrival)
        let scheduledDot = playback.strokes.last!
        expect(scheduledDot.points.count == 1 && matches(scheduledDot.endMs - scheduledDot.startMs, 45),
               "a Fast decimal point must keep its geometry and get its own pen time")
        assertSinglePen(playback)
    }

    static func marksAndWordsOnly(words: [(String, WordInk)]) {
        var noMathVerdict = verdict
        noMathVerdict.hintMath = ""
        let human = opening(.streamHuman, verdict: noMathVerdict)
        let fast = opening(.streamMaxSpeed, verdict: noMathVerdict)
        let natural = FeedbackComposer.words(words, below: nil, in: human.margin!, mode: .streamHuman)
        let accelerated = FeedbackComposer.words(words, below: nil, in: fast.margin!, mode: .streamMaxSpeed)
        var playback = TutorInkPlayback()
        playback.begin(with: fast.strokes, mode: .streamMaxSpeed, at: start)
        let marksEnd = playback.strokes.last!.endMs
        playback.appendWords(accelerated, at: start)
        let humanMs = natural.last!.endMs, fastMs = accelerated.last!.endMs
        expect(humanMs / fastMs >= 4.5 && matches(fastMs, 320), "Fast cached words must cap at 320 ms")
        let short = [("x", WordInk(strokes: [[TPoint(0, 0), TPoint(1, 1)]], times: [[0, 900]], body: 1))]
        let humanShort = FeedbackComposer.words(short, below: nil, in: human.margin!, mode: .streamHuman)
        let fastShort = FeedbackComposer.words(short, below: nil, in: fast.margin!, mode: .streamMaxSpeed)
        expect(matches(humanShort.last!.endMs, 900 * 0.62) && matches(fastShort.last!.endMs, 900 * 0.62 / 4.5),
               "cached stroke draw durations must scale by 0.62 in Human pace and by 1/4.5 again in Fast")
        let wordWithLifts = WordInk(strokes: short[0].1.strokes + short[0].1.strokes + short[0].1.strokes,
                                   times: [[0, 100], [110, 210], [610, 710]], body: 1)
        let humanLifts = FeedbackComposer.words([("x", wordWithLifts)], below: nil, in: human.margin!, mode: .streamHuman)
        expect(matches(humanLifts[1].startMs - humanLifts[0].endMs, 35)
               && matches(humanLifts[2].startMs - humanLifts[1].endMs, 105), "Human lifts must clamp to 35–105 ms")
        expect(matches(playback.strokes.first { $0.role == .hintWords }!.startMs, marksEnd + 20),
               "words-only feedback must follow the arrow lift")
        assertSinglePen(playback)
        let extreme = fast.margin!.mathPoint(TPoint(1e6, 1e6))
        let afterClamp = FeedbackComposer.words(words, below: InkGeometry.bbox([extreme]), in: fast.margin!, mode: .streamMaxSpeed)
        let box = InkGeometry.bbox(afterClamp.map(\.points))
        expect(extreme.x == fast.margin!.canvas.x1 && extreme.y == fast.margin!.mathBottom
               && box.y0 > extreme.y && box.y1 <= fast.margin!.canvas.y1, "outliers must leave room for words")

        var correct = verdict
        correct.status = .correct
        let normalCheck = opening(.streamHuman, verdict: correct).strokes
        let fastCheck = opening(.streamMaxSpeed, verdict: correct).strokes
        expect(normalCheck.map(\.role) == [.check] && fastCheck.map(\.role) == [.check], "correct verdict must draw a check")
        expect(opening(.streamHuman, verdict: correct).footprint == nil, "a correct verdict has no hint footprint (no sticky note)")
        expect(normalCheck[0].endMs > fastCheck[0].endMs && abs(fastCheck[0].endMs - 150) < 0.001,
               "correct verdict must respect playback speed")
    }

    static func cancellation() async throws {
        let backend = ScriptedBackend()
        let opening = opening(.streamHuman)
        var playback = TutorInkPlayback()
        playback.begin(with: opening.strokes, mode: .streamHuman, at: start)
        do {
            try backend.generator().stream(verdict.hintMath, seed: 11,
                                           isCancelled: { backend.steps >= 4 }) { raw in
                let ink = opening.margin!.mathInk(raw, mode: .streamHuman) { InkTiming.heuristicTimes([$0])[0] }
                playback.appendMath(ink, at: start.addingTimeInterval(0.090))
            }
            expect(false, "cancelled generation returned normally")
        } catch is CancellationError {
            expect(backend.steps == 4 && backend.ends == 1, "cancellation must stop at the active decoder step")
        }
        let math = playback.strokes.filter { $0.role == .hintMath }
        expect(math.count == 1, "cancelled generation published future math")
        let earlyWipe = TutorInkRubOut(playback: playback, at: start.addingTimeInterval(0.150))!
        expect(earlyWipe.strokes.allSatisfy { $0.role != .hintMath }, "rub-out must skip buffered math")
        let instant = start.addingTimeInterval((math[0].startMs + 20) / 1000)
        let wipe = TutorInkRubOut(playback: playback, at: instant)!
        let visibleMath = math[0].visiblePoints(at: playback.playheadMs(at: instant))
        expect(wipe.strokes.last?.points == visibleMath && visibleMath.count < math[0].points.count,
               "rub-out must start from the visible prefix")
        expect(wipe.strokes[0].visiblePoints(at: wipe.playheadMs(at: instant.addingTimeInterval(1))).isEmpty,
               "rub-out must erase all visible ink")

        let taskCancelled = await Task {
            let backend = ScriptedBackend()
            backend.onStep = { step in
                if step == 2 { withUnsafeCurrentTask { $0?.cancel() } }
            }
            var emissions = 0
            do {
                try backend.generator().stream(verdict.hintMath, seed: 11) { _ in emissions += 1 }
                return false
            } catch is CancellationError {
                return backend.steps == 3 && backend.ends == 1 && emissions == 0
            } catch {
                return false
            }
        }.value
        expect(taskCancelled, "Task cancellation must drop the stroke interrupted before its lift")

        let capped = ScriptedBackend()
        var strokes = 0
        try capped.generator(maxSteps: 1).stream(verdict.hintMath, seed: 11) { stroke in
            if stroke.count == 2 { strokes += 1 }
        }
        expect(strokes == 1 && capped.ends == 1, "a capped rollout must flush its final stroke")
    }
}
