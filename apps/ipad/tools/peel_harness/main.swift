import CoreGraphics
import Foundation

// Checks for the Notebook page's hint escalation ladder (InkTeX/Notebook/PeelStickyModel.swift).
// Run: tools/peel_harness/run.sh

private var checks = 0

private func expect(_ condition: @autoclosure () -> Bool, _ message: String) {
    checks += 1
    guard condition() else {
        FileHandle.standardError.write(Data("FAIL: \(message)\n".utf8))
        exit(1)
    }
}

private func near(_ a: Double, _ b: Double, _ tolerance: Double = 1e-6) -> Bool { abs(a - b) <= tolerance }

/// A stand-in tutor stroke: its role and when the playback clock starts it.
private struct Ink {
    var role: TutorEscalationInkRole
    var startMs: Double
}

/// The roles the overlay draws at `playhead` (the same rule `EscalationInkOverlay` applies per stroke).
private func drawnRoles(_ machine: TutorEscalation, _ ink: [Ink], at playhead: Double) -> Set<TutorEscalationInkRole> {
    let hintStart = ink.filter { $0.role == .hintMath || $0.role == .hintWords }.map(\.startMs).min()
    var out: Set<TutorEscalationInkRole> = []
    for stroke in ink {
        guard let offset = machine.playbackOffsetMs(for: stroke.role, hintStartMs: hintStart) else { continue }
        if stroke.startMs <= playhead - offset { out.insert(stroke.role) }
    }
    return out
}

@main
private struct EscalationHarness {
    static let canvas = CGRect(x: 0, y: 0, width: 1180, height: 760)
    static let focus = CGRect(x: 420, y: 300, width: 160, height: 48)
    static let reference = CGRect(x: 400, y: 200, width: 150, height: 46)
    /// Error marks, the tutor's own arrow, and a hint pre-warmed in the background (all already on the clock).
    static let prewarmed: [Ink] = [
        Ink(role: .underline, startMs: 0), Ink(role: .composerArrow, startMs: 380),
        Ink(role: .hintMath, startMs: 700), Ink(role: .hintMath, startMs: 820), Ink(role: .hintWords, startMs: 1100),
    ]

    static func marks() -> [TutorEscalationStroke] {
        TutorEscalationMarks.make(focus: focus, reference: reference, canvas: canvas, pace: .human, seed: 42)
    }

    static func main() {
        transitions()
        capAndIgnore()
        resets()
        visibilityInvariants()
        drawnInkPerLevel()
        sequencing()
        paces()
        spatialGeometry()
        partialStrokes()
        hitTesting()
        print("PASS: \(checks) escalation checks (transitions, cap, resets, visibility invariants, drawn ink per level, "
              + "nudge sequencing, pace, circle + arrow geometry, partial strokes, hit-testing)")
    }

    /// none → underline → spatial → nudge → explain.
    static func transitions() {
        var m = TutorEscalation()
        expect(m.level == nil && !m.isActive && m.visibleLayers.isEmpty && m.filledPips == 0, "starts with no ladder")
        m.begin(atMs: 0, pace: .human)
        expect(m.level == .underline && m.filledPips == 1 && m.level?.pillLabel == "Hint 0/3", "error starts at underline")
        expect(m.spatialMarks.isEmpty && m.spatialStartMs == nil, "underline builds no visual marks")
        var built = 0
        let expected: [TutorHintLevel] = [.spatial, .nudge, .explain]
        for (i, level) in expected.enumerated() {
            let feedback = m.escalate(atMs: 1000 + Double(i) * 500, underlineEndMs: 300) { built += 1; return marks() }
            expect(feedback == .advanced(level) && m.level == level, "escalate \(i + 1) reaches \(level)")
            expect(m.level?.pillLabel == "Hint \(i + 1)/3", "pill reads \(i + 1)/3")
        }
        expect(built == 1, "circle + arrow built exactly once, on reaching .spatial")
        expect(TutorHintLevel.underline.filledPips == 1 && TutorHintLevel.spatial.filledPips == 2
               && TutorHintLevel.nudge.filledPips == 3 && TutorHintLevel.explain.filledPips == 3, "pips ●○○ → ●●○ → ●●●")
        expect(TutorHintLevel.allCases.map(\.rawValue) == [0, 1, 2, 3], "four rungs")
    }

    static func capAndIgnore() {
        var m = TutorEscalation()
        expect(m.escalate(atMs: 0, underlineEndMs: 0, marks: marks) == .ignored && m.level == nil, "nothing to escalate")
        m.begin(atMs: 0, pace: .fast)
        for _ in 0..<3 { _ = m.escalate(atMs: 10, underlineEndMs: 0, marks: marks) }
        let before = m
        for _ in 0..<4 {
            expect(m.escalate(atMs: 99, underlineEndMs: 0, marks: marks) == .capped, "caps at explain")
        }
        expect(m == before && m.level == .explain, "capping changes nothing")
    }

    /// Pencil, Clear, a new check and a correct verdict all reset; a new error always starts back at the underline.
    static func resets() {
        var m = TutorEscalation()
        m.begin(atMs: 0, pace: .human)
        for _ in 0..<3 { _ = m.escalate(atMs: 50, underlineEndMs: 0, marks: marks) }
        m.reset()
        expect(m == TutorEscalation() && m.visibleLayers.isEmpty && !m.showsExplanation, "reset clears everything")
        expect(m.spatialLocalMs(atMs: 10_000) == nil, "reset hides the visual marks")
        expect(m.playbackOffsetMs(for: .underline, hintStartMs: 0) == nil, "reset hides the underline")
        expect(m.playbackOffsetMs(for: .check, hintStartMs: nil) == 0, "correct verdict's check shows with no ladder")

        // A new check while explaining: the next error starts again at the underline.
        m.begin(atMs: 0, pace: .human)
        for _ in 0..<3 { _ = m.escalate(atMs: 50, underlineEndMs: 0, marks: marks) }
        m.begin(atMs: 0, pace: .human)
        expect(m.level == .underline && m.spatialMarks.isEmpty && m.reachedAtMs.count == 1, "new error restarts at underline")
    }

    static func visibilityInvariants() {
        var m = TutorEscalation()
        m.begin(atMs: 0, pace: .human)
        expect(m.visibleLayers == [.underline, .pips], "level 0: underline + pip only")
        _ = m.escalate(atMs: 0, underlineEndMs: 0, marks: marks)
        expect(m.visibleLayers == [.underline, .pips, .spatialCircle, .spatialArrow], "level 1 adds circle + arrow only")
        _ = m.escalate(atMs: 0, underlineEndMs: 0, marks: marks)
        expect(m.visibleLayers == [.underline, .pips, .spatialCircle, .spatialArrow, .nudgeInk], "level 2 adds the nudge")
        expect(!m.showsExplanation, "no explanation before level 3")
        _ = m.escalate(atMs: 0, underlineEndMs: 0, marks: marks)
        expect(m.visibleLayers == Set(TutorHintLayer.allCases) && m.showsExplanation, "level 3 adds the explanation")
    }

    /// With the hint already generated in the background, each rung draws only what it allows.
    static func drawnInkPerLevel() {
        let late = 1_000_000.0
        var m = TutorEscalation()
        m.begin(atMs: 0, pace: .human)
        expect(drawnRoles(m, prewarmed, at: late) == [.underline], "level 0 draws only the underline (hint pre-warmed, hidden)")
        expect(m.spatialLocalMs(atMs: late) == nil, "level 0 draws no circle/arrow")
        expect(m.playbackOffsetMs(for: .check, hintStartMs: 700) == nil, "no check mark while a slip is open")

        _ = m.escalate(atMs: 2000, underlineEndMs: 300, marks: marks)
        expect(drawnRoles(m, prewarmed, at: late) == [.underline], "level 1 draws no tutor hint ink")
        expect(m.spatialLocalMs(atMs: late) != nil && m.spatialMarks.count == 4, "level 1 draws circle + arrow (shaft, 2 heads)")
        expect(!drawnRoles(m, prewarmed, at: late).contains(.composerArrow), "the tutor's margin arrow never draws")

        _ = m.escalate(atMs: 2100, underlineEndMs: 300, marks: marks)
        expect(drawnRoles(m, prewarmed, at: late) == [.underline, .hintMath, .hintWords], "level 2 adds the handwritten nudge")
        _ = m.escalate(atMs: 2200, underlineEndMs: 300, marks: marks)
        expect(drawnRoles(m, prewarmed, at: late) == [.underline, .hintMath, .hintWords], "level 3 keeps ink, adds only text")
    }

    /// Visual marks wait for the underline; the nudge waits for the visual marks, then replays at its own pace.
    static func sequencing() {
        let pace = TutorEscalationPace.human
        var m = TutorEscalation()
        m.begin(atMs: 0, pace: pace)
        _ = m.escalate(atMs: 100, underlineEndMs: 300, marks: marks)
        expect(m.spatialStartMs == 300 + pace.liftMs, "circle waits for the underline to finish")
        let spatialEnd = m.spatialEndMs!
        expect(spatialEnd > m.spatialStartMs! + pace.circleMs, "spatial marks take circle + arrow time")
        expect(m.spatialLocalMs(atMs: 300) == 300 - m.spatialStartMs!, "local clock runs from the circle's start")

        _ = m.escalate(atMs: 150, underlineEndMs: 300, marks: marks)   // asked again before the circle finished
        let offset = m.playbackOffsetMs(for: .hintMath, hintStartMs: 700)!
        expect(near(700 + offset, spatialEnd + pace.liftMs), "nudge starts right after the visual marks")
        expect(drawnRoles(m, prewarmed, at: spatialEnd) == [.underline], "no nudge ink while the circle/arrow draws")
        expect(drawnRoles(m, prewarmed, at: spatialEnd + pace.liftMs + 1).contains(.hintMath), "nudge ink follows")
        expect(!drawnRoles(m, prewarmed, at: spatialEnd + pace.liftMs + 1).contains(.hintWords), "words after math")
        expect(m.playbackOffsetMs(for: .hintWords, hintStartMs: 700) == offset, "math and words share one replay clock")

        var later = TutorEscalation()
        later.begin(atMs: 0, pace: pace)
        _ = later.escalate(atMs: 1000, underlineEndMs: 300, marks: marks)
        _ = later.escalate(atMs: 9000, underlineEndMs: 300, marks: marks)
        expect(near(700 + later.playbackOffsetMs(for: .hintMath, hintStartMs: 700)!, 9000 + pace.liftMs),
               "nudge asked long after: replays from the moment it's asked")
        expect(later.playbackOffsetMs(for: .hintMath, hintStartMs: 20_000) == 0, "nudge still streaming: draws as it arrives")
        expect(later.playbackOffsetMs(for: .hintMath, hintStartMs: nil) == 0, "no hint ink yet: nothing to shift")
    }

    static func paces() {
        let human = TutorEscalationMarks.make(focus: focus, reference: nil, canvas: canvas, pace: .human, seed: 1)
        let fast = TutorEscalationMarks.make(focus: focus, reference: nil, canvas: canvas, pace: .fast, seed: 1)
        expect(fast.last!.endMs < human.last!.endMs / 2, "Fast mode draws the visual marks much quicker")
        expect(human.map(\.points) == fast.map(\.points), "pace changes timing, not shape")
        expect(near(human[0].endMs - human[0].startMs, TutorEscalationPace.human.circleMs), "circle takes the pace's time")
    }

    static func spatialGeometry() {
        let withRef = marks()
        expect(withRef.map(\.kind) == [.circle, .arrowShaft, .arrowHead, .arrowHead], "circle, then shaft, then two heads")
        expect(withRef == marks(), "deterministic for a seed")
        for s in withRef {
            expect(s.points.count == s.times.count && s.points.count > 1, "timed points")
            expect(zip(s.times, s.times.dropFirst()).allSatisfy { $0 <= $1 }, "times never run backwards")
            expect(s.points.allSatisfy { canvas.contains($0) }, "marks stay on the page")
        }
        expect(zip(withRef, withRef.dropFirst()).allSatisfy { $0.endMs <= $1.startMs }, "one pen: strokes in order")

        func encloses(_ circle: TutorEscalationStroke, _ r: CGRect) -> Bool {
            let path = CGMutablePath()
            path.addLines(between: circle.points)
            path.closeSubpath()
            return [CGPoint(x: r.minX, y: r.minY), CGPoint(x: r.maxX, y: r.minY), CGPoint(x: r.minX, y: r.maxY),
                    CGPoint(x: r.maxX, y: r.maxY), CGPoint(x: r.midX, y: r.midY)].allSatisfy { path.contains($0) }
        }
        expect(encloses(withRef[0], reference), "multi-line: the circle goes round the reference term")
        expect(!encloses(withRef[0], focus), "multi-line: the circle leaves the error region alone")
        let tip = withRef[1].points.last!
        expect(focus.insetBy(dx: -14, dy: -14).contains(tip) && !focus.insetBy(dx: 2, dy: 2).contains(tip),
               "arrow lands on the error region's edge")

        let single = TutorEscalationMarks.make(focus: focus, reference: nil, canvas: canvas, pace: .human, seed: 9)
        expect(encloses(single[0], focus), "single line: the circle goes round the error region")
        let singleTip = single[1].points.last!, singleTail = single[1].points.first!
        expect(singleTail.y < focus.minY && singleTail.x < focus.minX, "single line: arrow swings in from above-left")
        expect(hypot(singleTip.x - focus.midX, singleTip.y - focus.midY) < hypot(singleTail.x - focus.midX, singleTail.y - focus.midY),
               "single line: arrow points at the circled error")

        let corner = CGRect(x: 4, y: 6, width: 60, height: 30)
        let clamped = TutorEscalationMarks.make(focus: corner, reference: nil, canvas: canvas, pace: .human, seed: 3)
        expect(clamped.allSatisfy { $0.points.allSatisfy { canvas.contains($0) } }, "corner slip: marks clamp to the page")
        expect(TutorEscalationMarks.make(focus: focus, reference: nil, canvas: .zero, pace: .human, seed: 1).isEmpty,
               "no canvas: no marks")
    }

    static func partialStrokes() {
        let s = TutorEscalationStroke(kind: .circle, points: [CGPoint(x: 0, y: 0), CGPoint(x: 10, y: 0), CGPoint(x: 20, y: 0)],
                                      times: [100, 200, 300])
        expect(s.visiblePoints(atMs: 50).isEmpty, "nothing before the pen starts")
        let half = s.visiblePoints(atMs: 150)
        expect(half.count == 2 && near(Double(half[1].x), 5), "pen tip interpolates")
        expect(s.visiblePoints(atMs: 1000).count == 3, "whole stroke afterwards")
    }

    static func hitTesting() {
        let underline = CGRect(x: 400, y: 360, width: 200, height: 6)
        let pip = TutorEscalationTarget.pipRect(underline: underline, canvas: canvas)
        expect(pip.width == 22 && pip.minX == underline.maxX + 8 && near(Double(pip.midY), Double(underline.midY)),
               "pip sits just right of the underline's end")
        let edge = CGRect(x: canvas.maxX - 120, y: 360, width: 110, height: 6)
        let flipped = TutorEscalationTarget.pipRect(underline: edge, canvas: canvas)
        expect(flipped.maxX <= edge.minX && flipped.minX >= 0, "pip moves to the left end near the page edge")

        let target = TutorEscalationTarget.hitRect(underline: underline, canvas: canvas)
        expect(target == underline.union(pip).insetBy(dx: -20, dy: -24), "target = underline ∪ pip, inset (-20, -24)")

        var inside = 0, outside = 0
        for x in stride(from: 0.0, through: 1180.0, by: 10) {
            for y in stride(from: 0.0, through: 760.0, by: 8) {
                let p = CGPoint(x: x, y: y)
                expect(!TutorEscalationTarget.claims(.pencil, at: p, target: target), "pencil is never claimed")
                let claimed = TutorEscalationTarget.claims(.direct, at: p, target: target)
                expect(claimed == target.contains(p), "fingers claimed only inside the target")
                if claimed { inside += 1 } else { outside += 1 }
                expect(!TutorEscalationTarget.claims(.direct, at: p, target: nil), "no slip: nothing claimed")
            }
        }
        expect(inside > 0 && outside > inside * 50, "the target is small next to the page")
        expect(TutorEscalationTarget.claims(.direct, at: CGPoint(x: pip.midX, y: pip.midY), target: target), "tap on pip")
        expect(TutorEscalationTarget.claims(.direct, at: CGPoint(x: underline.minX - 19, y: underline.midY - 23), target: target),
               "generous slop")
        expect(!TutorEscalationTarget.claims(.direct, at: CGPoint(x: underline.minX - 21, y: underline.midY), target: target),
               "outside the slop falls through")
        expect(!TutorEscalationTarget.claims(.pencil, at: CGPoint(x: underline.midX, y: underline.midY), target: target),
               "pencil on the underline itself still writes")
    }
}
