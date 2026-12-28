import Foundation
import InkTeXCAS

enum TutorPlaybackMode: String, CaseIterable, Sendable {
    case streamHuman
    case streamMaxSpeed

    var label: String {
        switch self {
        case .streamHuman: "Human pace"
        case .streamMaxSpeed: "Fast"
        }
    }

    static let humanDrawScale = 0.62

    var strokeLiftMs: Double { self == .streamHuman ? 35 : 15 }
    var markLiftMs: Double { self == .streamHuman ? 60 : 20 }
    var lineReturnMs: Double { self == .streamHuman ? 80 : 25 }
}

enum TutorAutoCheckPace: String, CaseIterable, Sendable {
    case quick, balanced, relaxed

    var label: String { rawValue.capitalized }

    var multiplier: Double {
        switch self {
        case .quick: 0.75
        case .balanced: 1
        case .relaxed: 1.5
        }
    }
}

enum TutorPreferences {
    static let autoCheckKey = "tutor.autoCheck"
    static let autoCheckPaceKey = "tutor.autoCheckPace"
    static let autoCheckPaceDefault = TutorAutoCheckPace.balanced
    /// InkForge writes explanations by hand, which takes memory and some seconds. Otherwise they are typeset at once.
    static let handwrittenKey = "tutor.handwritten"
    static let casFirstKey = "tutor.casFirst"
    static let casFirstDefault = true
    static let playbackModeKey = "tutor.playbackMode"
    static let playbackModeDefault = TutorPlaybackMode.streamHuman

    static func handwritten(in defaults: UserDefaults = .standard) -> Bool { defaults.bool(forKey: handwrittenKey) }

    static func casFirst(in defaults: UserDefaults = .standard) -> Bool {
        defaults.object(forKey: casFirstKey) as? Bool ?? casFirstDefault
    }

    static func playbackMode(in defaults: UserDefaults = .standard) -> TutorPlaybackMode {
        defaults.string(forKey: playbackModeKey).flatMap(TutorPlaybackMode.init(rawValue:)) ?? playbackModeDefault
    }

    static func autoCheckPace(in defaults: UserDefaults = .standard) -> TutorAutoCheckPace {
        defaults.string(forKey: autoCheckPaceKey).flatMap(TutorAutoCheckPace.init(rawValue:)) ?? autoCheckPaceDefault
    }
}

enum TutorCompletionDetector {
    private static let tokens = try! NSRegularExpression(pattern: #"\\[A-Za-z]+|\\[^\s]|[^\s]"#)
    private static let differentialVariable = #"(?:[A-Za-z]|\\[A-Za-z]+)(?:\s*_\s*(?:[A-Za-z0-9]|\{[^{}]+\}))?"#
    private static let bareDifferential = try! NSRegularExpression(
        pattern: #"^\\[dt]?frac\s*\{\s*(d|\\partial)\s*(?:"# + differentialVariable
            + #")?\s*\}\s*\{\s*\1\s*"# + differentialVariable + #"\s*\}$"#
    )
    private static let spacing: Set<String> = [#"\,"#, #"\;"#, #"\:"#, #"\!"#, #"\quad"#, #"\qquad"#]
    private static let needsOperand: Set<String> = [
        "=", "+", "-", "−", "*", "/", "<", ">", ",", "^", "_",
        "×", "·", "÷", "±", "∓", "≤", "≥",
        #"\times"#, #"\cdot"#, #"\div"#, #"\pm"#, #"\mp"#, #"\leq"#, #"\geq"#, #"\le"#, #"\ge"#,
        #"\sin"#, #"\cos"#, #"\tan"#, #"\ln"#, #"\log"#, #"\sqrt"#, #"\frac"#, #"\dfrac"#, #"\tfrac"#,
        #"\left"#, #"\right"#, "\\",
    ]
    private static let delimiters = ["(": ")", "[": "]", "{": "}", #"\{"#: #"\}"#]
    private static let closingDelimiters = Set(delimiters.values)

    static func isDangling(_ latex: String) -> Bool {
        let line = latex.trimmingCharacters(in: .whitespacesAndNewlines)
        let range = NSRange(line.startIndex..<line.endIndex, in: line)
        var expectedClosers: [String] = []
        var last: String?
        for match in tokens.matches(in: line, range: range) {
            guard let tokenRange = Range(match.range, in: line) else { continue }
            let token = String(line[tokenRange])
            if spacing.contains(token) { continue }
            if let closer = delimiters[token] {
                expectedClosers.append(closer)
            } else if closingDelimiters.contains(token), expectedClosers.popLast() != token {
                return true
            }
            // TeX grouping braces don't supply an operand for a bare function, operator or script.
            if token != "{" && token != "}" { last = token }
        }
        guard expectedClosers.isEmpty, let last, !needsOperand.contains(last) else { return true }
        return bareDifferential.firstMatch(in: line, range: range) != nil
    }
}

struct TutorAutoCheckSchedule {
    enum Candidate {
        case correct, error, incomplete, dangling, geminiFallback

        /// - Parameter isAlone: Nothing stands above the line. If the checker has nothing to say about it, it is the
        ///   exercise, and there is no working yet.
        init(lastLatex: String, casStatus: TutorVerdict.Status?, isAlone: Bool = false) {
            if TutorCompletionDetector.isDangling(lastLatex) {
                self = .dangling
                return
            }
            switch casStatus {
            case .correct: self = .correct
            case .error: self = .error
            case .incomplete: self = .incomplete
            case nil: self = isAlone ? .incomplete : .geminiFallback
            }
        }
    }

    static let speculationDelay = Duration.milliseconds(250)

    let liftedAt: ContinuousClock.Instant
    let pace: TutorAutoCheckPace

    func delay(for candidate: Candidate) -> Duration? {
        let milliseconds: Double
        switch candidate {
        case .correct: milliseconds = 550
        case .error: milliseconds = 850
        case .geminiFallback: milliseconds = 950
        case .incomplete, .dangling: return nil
        }
        return .milliseconds(milliseconds * pace.multiplier)
    }

    static func remainingWait(target: Duration, elapsed: Duration) -> Duration {
        max(.zero, target - elapsed)
    }

    func wait(until target: Duration) async throws {
        let remaining = Self.remainingWait(target: target, elapsed: liftedAt.duration(to: .now))
        if remaining > .zero { try await Task.sleep(for: remaining) }
        try Task.checkCancellation()
    }
}

/// What the recogniser made of one line.
struct TutorReading: Equatable, Sendable {
    var latex: String
    /// Other readings that are nearly as likely, best first.
    var alternatives: [String] = []
    var confidence: Float = 1

    /// Below this the ink was hardly read, and a mistake found in it would be the reader's. Full page mode uses the same limit.
    static let leastConfidence: Float = 0.4
}

extension TutorReading {
    init(_ result: RecognitionResult) {
        self.init(latex: result.latex, alternatives: RecognitionResult.alternatives(result.beams), confidence: result.overallConfidence)
    }

    /// What the checker gets. `nil` stands for a line that could not be read.
    var checked: MathLine? {
        latex.isEmpty || confidence <= Self.leastConfidence ? nil : MathLine(latex: latex, alternatives: alternatives)
    }
}

/// One recognised line of the student's work.
struct TutorLine: Sendable {
    var index: Int            // 1-based, top to bottom
    var latex: String
    var strokeIndices: [Int]  // into the page's stroke array
    var box: TBox
}

struct TutorVerdict: Codable, Equatable, Sendable {
    enum Status: String, Codable, Sendable { case correct, error, incomplete }
    enum Region: String, Codable, Sendable { case right, left, whole }

    var status: Status
    var errorLine: Int
    var errorRegion: Region
    var hintMath: String
    var hintWords: String
    /// One or two sentences. Maths stands between dollar signs.
    var explanation: String
    /// LaTeX of the line, or of its right side, as it should be. Only the last hint may show it.
    var correction = ""

    /// Says only that something is missing. The explanation of unfinished work often holds the answer, and so may a
    /// question such as "what about the minus root?".
    static let unfinished = "Right so far, but something is missing. Can you find it?"

    /// What to show before the student asks for more.
    var nudge: String? { status == .incomplete ? Self.unfinished : nil }

    /// The explanation as text for `MathText`.
    func note(withCorrection: Bool) -> String? {
        let text = explanation.trimmingCharacters(in: .whitespacesAndNewlines)
        let formula = withCorrection && !correction.isEmpty ? "$$\(correction)$$" : ""
        return text.isEmpty && formula.isEmpty ? nil : text + formula
    }
}

enum TutorInkRole: String, Sendable {
    case underline, arrow, hintMath, hintWords, check
}

/// A stroke the tutor writes on the page: view-space points with a timestamp (ms from the start of playback).
struct TutorInkStroke: Sendable {
    var points: [TPoint]
    var times: [Double]
    var role: TutorInkRole
    var holdMs = 0.0
    var startMs: Double { times.first ?? 0 }
    var endMs: Double { (times.last ?? 0) + holdMs }

    func visiblePoints(at playhead: Double) -> TStroke {
        guard !points.isEmpty, playhead >= startMs else { return [] }
        guard playhead < endMs, let next = times.firstIndex(where: { $0 > playhead }) else { return points }
        let previous = next - 1
        let fraction = (playhead - times[previous]) / (times[next] - times[previous])
        var visible = Array(points[..<next])
        if fraction > 0 { visible.append(points[previous] + (points[next] - points[previous]) * fraction) }
        return visible
    }

    func delayed(by offset: Double) -> Self {
        Self(points: points, times: times.map { $0 + offset }, role: role, holdMs: holdMs)
    }

    /// Set the stroke's local duration while preserving the relative timing of its points.
    func retimed(to duration: Double) -> Self {
        let span = (times.last ?? 0) - startMs
        let localTimes: [Double]
        if span > 0 {
            localTimes = times.map { ($0 - startMs) / span * duration }
        } else {
            localTimes = points.indices.map { Double($0) / Double(max(1, points.count - 1)) * duration }
        }
        // Give a single-point stroke its time on the timeline without inserting a second point.
        return Self(points: points, times: localTimes, role: role, holdMs: points.count == 1 ? duration : 0)
    }
}

/// The decoder can fill the queue while one pen draws the response in order.
struct TutorInkPlayback {
    private(set) var strokes: [TutorInkStroke] = []
    private var start: Date?
    private var mode: TutorPlaybackMode = .streamHuman
    private var penEndMs = 0.0

    var mathBounds: TBox? {
        let math = strokes.filter { $0.role == .hintMath }.map(\.points)
        return math.isEmpty ? nil : InkGeometry.bbox(math)
    }

    func playheadMs(at date: Date) -> Double {
        start.map { max(0, date.timeIntervalSince($0) * 1000) } ?? 0
    }

    func activeStrokeIndex(at playhead: Double) -> Int? {
        guard let index = strokes.firstIndex(where: { $0.endMs > playhead }),
              strokes[index].startMs <= playhead else { return nil }
        return index
    }

    mutating func begin(with marks: [TutorInkStroke], mode: TutorPlaybackMode, at date: Date) {
        self = Self()
        start = date
        self.mode = mode
        for mark in marks {
            let lift = strokes.last?.role == .underline ? mode.markLiftMs : mode.strokeLiftMs
            schedule(mark, lift: lift)
        }
    }

    mutating func appendMath(_ stroke: TutorInkStroke, at date: Date) {
        let lift = strokes.last?.role == .arrow ? mode.markLiftMs : mode.strokeLiftMs
        schedule(stroke, lift: lift, availableAt: playheadMs(at: date))
    }

    mutating func appendWords(_ words: [TutorInkStroke], at date: Date) {
        let firstLift = strokes.last?.role == .hintMath ? mode.lineReturnMs : mode.markLiftMs
        let now = playheadMs(at: date)
        var previousEnd: Double?
        for word in words {
            let lift = previousEnd.map { max(0, word.startMs - $0) } ?? firstLift
            schedule(word, lift: lift, availableAt: now)
            previousEnd = word.endMs
        }
    }

    private mutating func schedule(_ stroke: TutorInkStroke, lift: Double, availableAt: Double = 0) {
        let startMs = max(availableAt, penEndMs + (strokes.isEmpty ? 0 : lift))
        let scheduled = stroke.delayed(by: startMs - stroke.startMs)
        strokes.append(scheduled)
        penEndMs = scheduled.endMs
    }
}

/// Handwriting for one word or symbol, in InkForge glyph units (x right, y down, origin at the ink's top-left).
struct WordInk: Sendable {
    var strokes: [TStroke]
    var times: [[Double]]?   // pre-timed (cached words); nil -> timed at layout time
    var body: Double         // letter-body size used to scale words consistently
}

/// Pre-written vocabulary shipped with the app (`tutor_word_ink.json`, built by apps/ipad/tools/build_word_ink.py).
final class WordInkCache: @unchecked Sendable {
    let words: [String: WordInk]
    var vocabulary: [String] { words.keys.filter { $0 != "?" }.sorted() }

    init(words: [String: WordInk]) { self.words = words }

    static func load(from url: URL) throws -> WordInkCache {
        let data = try Data(contentsOf: url)
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let entries = root["words"] as? [String: Any] else {
            throw NSError(domain: "InkTeX.Tutor", code: 10,
                          userInfo: [NSLocalizedDescriptionKey: "tutor_word_ink.json is malformed"])
        }
        var out: [String: WordInk] = [:]
        for (word, value) in entries {
            guard let e = value as? [String: Any], let strokes = e["strokes"] as? [[[Double]]] else { continue }
            let pts = strokes.map { $0.map { TPoint($0[0], $0[1]) } }
            let times = strokes.map { $0.map { $0.count > 2 ? $0[2] : 0 } }
            out[word] = WordInk(strokes: pts, times: times, body: (e["body"] as? Double) ?? 1.0)
        }
        return WordInkCache(words: out)
    }

    static func loadBundled(bundle: Bundle = .main) -> WordInkCache? {
        guard let url = bundle.url(forResource: "tutor_word_ink", withExtension: "json") else { return nil }
        return try? load(from: url)
    }
}
