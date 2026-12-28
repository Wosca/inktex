import CoreGraphics
import Foundation

// The Notebook page's hint escalation ladder: Underline → Visual → Nudge → Explain.
// Pure values (CoreGraphics + Foundation only) so `tools/peel_harness` can test them on macOS.

/// How much help the student has asked for on the current slip. Nothing is shown past the underline until the
/// student asks (a tap on the underline, an Apple Pencil Pro squeeze, or the footer's hint pill).
enum TutorHintLevel: Int, CaseIterable, Comparable, Sendable {
    /// Level 0: the quiet underline under the error region, plus a tiny progress pip. Automatic on an error.
    case underline = 0
    /// Level 1: a hand-drawn circle and curved arrow. No words.
    case spatial = 1
    /// Level 2: InkForge's handwritten Socratic nudge in the margin.
    case nudge = 2
    /// Level 3: the explanation and the corrected line as quiet text above the footer.
    case explain = 3

    static let maxRung = TutorHintLevel.explain.rawValue

    static func < (a: Self, b: Self) -> Bool { a.rawValue < b.rawValue }

    var next: TutorHintLevel? { TutorHintLevel(rawValue: rawValue + 1) }

    /// Filled dots of the three-dot pip: `● ○ ○` at the underline, `● ● ○` with the visual, `● ● ●` after.
    var filledPips: Int { min(3, rawValue + 1) }

    /// `Hint 0/3` … `Hint 3/3`.
    var pillLabel: String { "Hint \(rawValue)/\(Self.maxRung)" }

    var title: String {
        switch self {
        case .underline: "Underline"
        case .spatial: "Visual"
        case .nudge: "Nudge"
        case .explain: "Explain"
        }
    }
}

/// What the view plays after an escalate request.
enum TutorEscalationFeedback: Equatable {
    /// No slip on the page: nothing to escalate.
    case ignored
    /// Moved up one rung (light haptic).
    case advanced(TutorHintLevel)
    /// Already explaining: stays put (light haptic, so the squeeze or tap still feels acknowledged).
    case capped
}

/// Pieces of feedback the page can draw. Each level adds exactly one group on top of the previous level's.
enum TutorHintLayer: CaseIterable, Hashable {
    case underline, pips, spatialCircle, spatialArrow, nudgeInk, explanation
}

/// The tutor's ink roles, mirrored here so the model stays free of the Tutor module (`TutorInkRole`).
enum TutorEscalationInkRole: Equatable {
    case underline, composerArrow, hintMath, hintWords, check
}

/// Pen pace for the escalation's own marks (matches the tutor's Human / Fast playback modes).
struct TutorEscalationPace: Equatable {
    var circleMs: Double
    var arrowMs: Double
    var headMs: Double
    var liftMs: Double

    static let human = TutorEscalationPace(circleMs: 560, arrowMs: 380, headMs: 90, liftMs: 60)
    static let fast = TutorEscalationPace(circleMs: 150, arrowMs: 100, headMs: 30, liftMs: 20)
}

/// The escalation state machine. Times are on the tutor playback's clock (ms since the marks began), so the
/// escalation's own ink and the pre-warmed hint replay in order after whatever is already on the page.
struct TutorEscalation: Equatable {
    private(set) var level: TutorHintLevel?
    /// Playback time each rung was reached.
    private(set) var reachedAtMs: [TutorHintLevel: Double] = [:]
    /// The circle + arrow, timed from 0; drawn from `spatialStartMs`.
    private(set) var spatialMarks: [TutorEscalationStroke] = []
    private(set) var spatialStartMs: Double?
    private(set) var pace: TutorEscalationPace = .human

    var isActive: Bool { level != nil }

    var spatialEndMs: Double? {
        spatialStartMs.map { $0 + (spatialMarks.map(\.endMs).max() ?? 0) }
    }

    /// An error verdict landed: always start at the bare underline, never further.
    mutating func begin(atMs playhead: Double, pace: TutorEscalationPace) {
        self = TutorEscalation()
        self.pace = pace
        level = .underline
        reachedAtMs[.underline] = playhead
    }

    /// Tap, squeeze or pill: move up one rung. `marks` builds the circle and arrow (only called on reaching
    /// `.spatial`); `underlineEndMs` keeps them from starting before the underline has finished drawing.
    mutating func escalate(atMs playhead: Double, underlineEndMs: Double,
                           marks: () -> [TutorEscalationStroke]) -> TutorEscalationFeedback {
        guard let level else { return .ignored }
        guard let next = level.next else { return .capped }
        self.level = next
        reachedAtMs[next] = playhead
        if next == .spatial {
            spatialMarks = marks()
            spatialStartMs = max(playhead, underlineEndMs) + pace.liftMs
        }
        return .advanced(next)
    }

    /// Pencil down, Clear, a new check or a correct verdict: everything goes.
    mutating func reset() {
        self = TutorEscalation()
    }

    // MARK: Visibility

    var visibleLayers: Set<TutorHintLayer> {
        guard let level else { return [] }
        var layers: Set<TutorHintLayer> = [.underline, .pips]
        if level >= .spatial { layers.formUnion([.spatialCircle, .spatialArrow]) }
        if level >= .nudge { layers.insert(.nudgeInk) }
        if level >= .explain { layers.insert(.explanation) }
        return layers
    }

    var filledPips: Int { level?.filledPips ?? 0 }
    var showsExplanation: Bool { level == .explain }

    /// How far behind the playback clock a tutor stroke of `role` is drawn, or nil when it must stay hidden.
    /// `hintStartMs` is the earliest start of the (possibly still streaming) hint ink.
    func playbackOffsetMs(for role: TutorEscalationInkRole, hintStartMs: Double?) -> Double? {
        switch role {
        case .underline:
            return level == nil ? nil : 0
        case .composerArrow:
            // The tutor's arrow points at the old margin note; the ladder draws its own circle and arrow.
            return nil
        case .check:
            // A correct verdict never starts the ladder; its check mark shows as written.
            return level == nil ? 0 : nil
        case .hintMath, .hintWords:
            guard let level, level >= .nudge, let reached = reachedAtMs[.nudge] else { return nil }
            // The nudge starts after the visual marks finish (and never before the student asked for it).
            let target = max(reached, spatialEndMs ?? reached) + pace.liftMs
            guard let hintStartMs else { return 0 }
            return max(0, target - hintStartMs)
        }
    }

    /// Local time into the circle and arrow at playback time `playhead`, or nil when they are hidden.
    func spatialLocalMs(atMs playhead: Double) -> Double? {
        guard let level, level >= .spatial, let start = spatialStartMs else { return nil }
        return playhead - start
    }
}

// MARK: - Spatial marks

struct TutorEscalationStroke: Equatable {
    enum Kind: Equatable { case circle, arrowShaft, arrowHead }

    var kind: Kind
    var points: [CGPoint]
    /// Per-point ms from the start of the escalation's marks.
    var times: [Double]

    var startMs: Double { times.first ?? 0 }
    var endMs: Double { times.last ?? 0 }

    /// The part of the stroke the pen has drawn by `localMs`.
    func visiblePoints(atMs localMs: Double) -> [CGPoint] {
        guard let first = times.first, localMs >= first, !points.isEmpty else { return [] }
        guard let next = times.firstIndex(where: { $0 > localMs }) else { return points }
        let previous = next - 1
        let span = max(times[next] - times[previous], 1e-6)
        let f = CGFloat((localMs - times[previous]) / span)
        let a = points[previous], b = points[next]
        return Array(points[..<next]) + [CGPoint(x: a.x + (b.x - a.x) * f, y: a.y + (b.y - a.y) * f)]
    }
}

/// The level-1 visual: a loose, hand-wobbled circle around the reference term (the line above's matching region
/// when the slip carried down from it, otherwise the error region itself) and a curved arrow to the error.
enum TutorEscalationMarks {
    static func make(focus: CGRect, reference: CGRect?, canvas: CGRect,
                     pace: TutorEscalationPace, seed: UInt64) -> [TutorEscalationStroke] {
        guard focus.width.isFinite, focus.height.isFinite, canvas.width > 40, canvas.height > 40 else { return [] }
        var rng = SplitMix(seed: seed)
        let bounds = canvas.insetBy(dx: 6, dy: 6)
        func clamp(_ p: CGPoint) -> CGPoint {
            CGPoint(x: min(max(p.x, bounds.minX), bounds.maxX), y: min(max(p.y, bounds.minY), bounds.maxY))
        }
        let circled = (reference ?? focus).standardized
        let size = max(14, Double(min(circled.height, focus.height)))

        // Circle: an ellipse with a slight tilt, smoothed radius wobble and an overshoot past its start.
        // An ellipse through the term's corners has semi-axes √2 × the half-extents; 1.5× leaves room for wobble.
        let pad = 0.12 * size + 4
        let center = CGPoint(x: circled.midX, y: circled.midY)
        let rx = 1.5 * Double(circled.width) / 2 + pad, ry = 1.5 * Double(circled.height) / 2 + pad
        let tilt = (-3 + rng.uniform() * 2) * Double.pi / 180
        let start = -0.62 * Double.pi + rng.uniform() * 0.2
        let sweep = 2 * Double.pi + 0.38
        let count = 72
        let wobble = smoothNoise(&rng, count, amplitude: 0.025)
        var circle: [CGPoint] = []
        for i in 0..<count {
            let u = Double(i) / Double(count - 1)
            let a = start + sweep * u
            // The overshoot drifts slightly outward, like a pen not quite closing the loop.
            let k = 1 + wobble[i] + 0.05 * max(0, u - 0.86) / 0.14
            let x = rx * k * cos(a), y = ry * k * sin(a)
            circle.append(clamp(CGPoint(x: Double(center.x) + x * cos(tilt) - y * sin(tilt),
                                        y: Double(center.y) + x * sin(tilt) + y * cos(tilt))))
        }

        // Arrow: from the circle to the error (reference case), or swinging in from above-left onto the circle.
        func ellipsePoint(toward p: CGPoint, outset: Double) -> CGPoint {
            let a = atan2((Double(p.y) - Double(center.y)) / ry, (Double(p.x) - Double(center.x)) / rx)
            return CGPoint(x: Double(center.x) + (rx + outset) * cos(a), y: Double(center.y) + (ry + outset) * sin(a))
        }
        let tail: CGPoint, tip: CGPoint
        if reference != nil {
            let target = CGPoint(x: focus.midX, y: focus.midY)
            tail = ellipsePoint(toward: target, outset: 5)
            tip = nearestEdgePoint(of: focus.insetBy(dx: -8, dy: -8), from: tail)
        } else {
            tail = clamp(CGPoint(x: Double(circled.minX) - 1.6 * size - 10, y: Double(circled.minY) - 1.2 * size - 8))
            tip = ellipsePoint(toward: tail, outset: 6)
        }
        let d = CGPoint(x: tip.x - tail.x, y: tip.y - tail.y)
        let length = max(Double(hypot(d.x, d.y)), 1)
        let normal = CGPoint(x: -Double(d.y) / length, y: Double(d.x) / length)
        let bend = 0.24 * length * (d.x >= 0 ? -1 : 1)
        let p1 = CGPoint(x: Double(tail.x) + Double(d.x) * 0.3 + Double(normal.x) * bend,
                         y: Double(tail.y) + Double(d.y) * 0.3 + Double(normal.y) * bend)
        let p2 = CGPoint(x: Double(tail.x) + Double(d.x) * 0.78 + Double(normal.x) * bend * 0.55,
                         y: Double(tail.y) + Double(d.y) * 0.78 + Double(normal.y) * bend * 0.55)
        let shaftCount = 40
        let shaftNoise = smoothNoise(&rng, shaftCount, amplitude: 0.9)
        var shaft: [CGPoint] = (0..<shaftCount).map { i in
            let t = Double(i) / Double(shaftCount - 1), a = 1 - t
            let x = Double(tail.x) * a * a * a + Double(p1.x) * 3 * a * a * t + Double(p2.x) * 3 * a * t * t + Double(tip.x) * t * t * t
            let y = Double(tail.y) * a * a * a + Double(p1.y) * 3 * a * a * t + Double(p2.y) * 3 * a * t * t + Double(tip.y) * t * t * t
            return CGPoint(x: x + Double(normal.x) * shaftNoise[i] * t * (1 - t) * 4,
                           y: y + Double(normal.y) * shaftNoise[i] * t * (1 - t) * 4)
        }
        shaft = shaft.map(clamp)
        let end = shaft[shaft.count - 1], before = shaft[max(0, shaft.count - 5)]
        let tl = max(Double(hypot(end.x - before.x, end.y - before.y)), 1e-6)
        let tangent = CGPoint(x: Double(end.x - before.x) / tl, y: Double(end.y - before.y) / tl)
        let headLength = min(14, max(8, 0.45 * size))
        let heads: [[CGPoint]] = [1.0, -1.0].map { sign in
            let a = 150 * sign * Double.pi / 180
            let dir = CGPoint(x: Double(tangent.x) * cos(a) - Double(tangent.y) * sin(a),
                              y: Double(tangent.x) * sin(a) + Double(tangent.y) * cos(a))
            let from = CGPoint(x: Double(end.x) + Double(dir.x) * headLength, y: Double(end.y) + Double(dir.y) * headLength)
            return (0..<8).map { i in
                let t = CGFloat(Double(i) / 7)
                return clamp(CGPoint(x: from.x + (end.x - from.x) * t, y: from.y + (end.y - from.y) * t))
            }
        }

        var clock = 0.0
        var strokes: [TutorEscalationStroke] = []
        func add(_ kind: TutorEscalationStroke.Kind, _ points: [CGPoint], duration: Double) {
            strokes.append(TutorEscalationStroke(kind: kind, points: points,
                                                 times: penTimes(points, from: clock, duration: duration)))
            clock += duration + pace.liftMs
        }
        add(.circle, circle, duration: pace.circleMs)
        add(.arrowShaft, shaft, duration: pace.arrowMs)
        for head in heads { add(.arrowHead, head, duration: pace.headMs) }
        return strokes
    }

    /// Arc-length timing with a gentle ease in and out, like a pen starting and finishing a mark.
    static func penTimes(_ points: [CGPoint], from start: Double, duration: Double) -> [Double] {
        guard points.count > 1 else { return points.map { _ in start } }
        var cumulative = [0.0]
        for i in 1..<points.count {
            cumulative.append(cumulative[i - 1] + Double(hypot(points[i].x - points[i - 1].x, points[i].y - points[i - 1].y)))
        }
        let total = max(cumulative[cumulative.count - 1], 1e-6)
        return cumulative.map { c in
            let u = c / total
            let eased = u * u * (3 - 2 * u) * 0.35 + u * 0.65
            return start + eased * duration
        }
    }

    private static func nearestEdgePoint(of rect: CGRect, from p: CGPoint) -> CGPoint {
        // Where the segment from `p` to the rect's centre crosses its border.
        let c = CGPoint(x: rect.midX, y: rect.midY)
        let dx = Double(p.x - c.x), dy = Double(p.y - c.y)
        guard abs(dx) > 1e-6 || abs(dy) > 1e-6 else { return c }
        let sx = abs(dx) > 1e-6 ? Double(rect.width) / 2 / abs(dx) : .infinity
        let sy = abs(dy) > 1e-6 ? Double(rect.height) / 2 / abs(dy) : .infinity
        let s = min(sx, sy, 1)
        return CGPoint(x: Double(c.x) + dx * s, y: Double(c.y) + dy * s)
    }

    private static func smoothNoise(_ rng: inout SplitMix, _ n: Int, amplitude: Double, window: Int = 9) -> [Double] {
        guard n > 0 else { return [] }
        let raw = (0..<(n + window)).map { _ in rng.uniform() * 2 - 1 }
        let v = (0..<n).map { i in raw[i..<(i + window)].reduce(0, +) / Double(window) }
        let peak = max(v.map(abs).max() ?? 1, 1e-9)
        return v.map { $0 / peak * amplitude }
    }

    private struct SplitMix {
        var state: UInt64
        init(seed: UInt64) { state = seed &+ 0x9E37_79B9_7F4A_7C15 }
        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
        mutating func uniform() -> Double { Double(next() >> 11) / Double(1 << 53) }
    }
}

// MARK: - Tap target

enum TutorEscalationTouchKind: Equatable {
    case direct
    case pencil
    /// UIKit can hit-test a new touch before attaching it to the event.
    case unknown
}

/// Where the underline's progress pip sits and which touches the tap overlay takes from the PKCanvasView.
enum TutorEscalationTarget {
    static let pipSize = CGSize(width: 22, height: 8)
    static let pipGap: CGFloat = 8
    static let slop = CGSize(width: 20, height: 24)

    /// Right of the underline's right end; left of its start when there's no room on the page.
    static func pipRect(underline: CGRect, canvas: CGRect) -> CGRect {
        var x = underline.maxX + pipGap
        if x + pipSize.width > canvas.maxX - 4 { x = underline.minX - pipGap - pipSize.width }
        return CGRect(x: x, y: underline.midY - pipSize.height / 2, width: pipSize.width, height: pipSize.height)
    }

    /// The generous finger target around the underline and its pip.
    static func hitRect(underline: CGRect, canvas: CGRect) -> CGRect {
        underline.union(pipRect(underline: underline, canvas: canvas)).insetBy(dx: -slop.width, dy: -slop.height)
    }

    /// Apple Pencil is never claimed, so it always writes; fingers only inside the underline + pip target.
    static func claims(_ kind: TutorEscalationTouchKind, at point: CGPoint, target: CGRect?) -> Bool {
        guard kind != .pencil, let target, !target.isNull, target.width > 0 else { return false }
        return target.contains(point)
    }
}
