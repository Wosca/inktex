import Observation
import SwiftUI
import UIKit

// The Notebook page's hint escalation ladder on screen: the ink overlay (underline, pips, circle + arrow, nudge),
// the finger tap target, the footer pill and the Apple Pencil Pro squeeze.
// The state machine and geometry are in PeelStickyModel.swift.

// MARK: - Controller

/// Owns the ladder for the current slip. Everything is in canvas points (the PKCanvasView's coordinate space,
/// which the tutor ink and `EscalationTapOverlay` also use).
@MainActor
@Observable
final class TutorEscalationController {
    private(set) var machine = TutorEscalation()
    /// Bounding box of the tutor's underline while a slip is on the page.
    private(set) var underlineRect: CGRect?
    /// The ladder fading off the page after a pencil touch, Clear, a new check or a correct verdict.
    private(set) var retiring: Retiring?
    @ObservationIgnored var canvas: CGRect = .zero

    @ObservationIgnored private var lastPlayback = TutorInkPlayback()
    @ObservationIgnored private var retireGeneration = 0

    static let retireSeconds = 0.26

    struct Retiring {
        var machine: TutorEscalation
        var playback: TutorInkPlayback
        var playheadMs: Double
        var underlineRect: CGRect?
        var start: Date
    }

    var level: TutorHintLevel? { machine.level }

    /// The finger target around the underline and its pip; nil when there's nothing to tap.
    var hitRect: CGRect? {
        guard machine.isActive, let underlineRect else { return nil }
        return TutorEscalationTarget.hitRect(underline: underlineRect, canvas: canvas)
    }

    /// Follow the tutor's playback: a fresh underline starts the ladder at `.underline`; the underline going away
    /// (pen down, new check, cleared page, correct verdict) retires it.
    func sync(_ playback: TutorInkPlayback, pace: TutorEscalationPace, now: Date = Date()) {
        defer { lastPlayback = playback }
        guard let underline = playback.strokes.first(where: { $0.role == .underline }) else {
            if machine.isActive { reset(animated: true, now: now) }
            return
        }
        let rect = Self.bounds(underline.points)
        if !machine.isActive {
            retiring = nil
            machine.begin(atMs: playback.playheadMs(at: now), pace: pace)
        }
        if underlineRect != rect { underlineRect = rect }
    }

    /// Up one rung (tap, squeeze or footer pill).
    func escalate(_ playback: TutorInkPlayback, focus: TutorHintFocus?, now: Date = Date()) -> TutorEscalationFeedback {
        let underline = playback.strokes.first { $0.role == .underline }
        let underlineRect = self.underlineRect
        let canvas = self.canvas
        let pace = machine.pace
        return machine.escalate(atMs: playback.playheadMs(at: now), underlineEndMs: underline?.endMs ?? 0) {
            let focusRect = focus.map { Self.rect($0.focus) }
                ?? underlineRect.map { $0.offsetBy(dx: 0, dy: -max(18, $0.height + 16)).insetBy(dx: 0, dy: -8) }
            guard let focusRect else { return [] }
            let seed = UInt64(abs(Int(focusRect.minX * 31 + focusRect.minY * 17))) &+ 7
            return TutorEscalationMarks.make(focus: focusRect, reference: focus?.reference.map(Self.rect),
                                             canvas: canvas, pace: pace, seed: seed)
        }
    }

    /// Clear the ladder; `animated` fades what's on the page instead of dropping it.
    func reset(animated: Bool, now: Date = Date()) {
        guard machine.isActive else { return }
        if animated {
            retiring = Retiring(machine: machine, playback: lastPlayback, playheadMs: lastPlayback.playheadMs(at: now),
                                underlineRect: underlineRect, start: now)
            retireGeneration += 1
            let generation = retireGeneration
            DispatchQueue.main.asyncAfter(deadline: .now() + Self.retireSeconds) { [weak self] in
                guard let self, self.retireGeneration == generation else { return }
                self.retiring = nil
            }
        } else {
            retiring = nil
        }
        machine.reset()
        underlineRect = nil
    }

    static func rect(_ box: TBox) -> CGRect { CGRect(x: box.x0, y: box.y0, width: box.width, height: box.height) }

    private static func bounds(_ points: [TPoint]) -> CGRect {
        guard let first = points.first else { return .null }
        var minX = first.x, maxX = first.x, minY = first.y, maxY = first.y
        for p in points {
            minX = min(minX, p.x); maxX = max(maxX, p.x)
            minY = min(minY, p.y); maxY = max(maxY, p.y)
        }
        return CGRect(x: minX, y: minY, width: maxX - minX, height: maxY - minY)
    }
}

extension TutorInkRole {
    var escalationRole: TutorEscalationInkRole {
        switch self {
        case .underline: .underline
        case .arrow: .composerArrow
        case .hintMath: .hintMath
        case .hintWords: .hintWords
        case .check: .check
        }
    }
}

// MARK: - Ink overlay

/// Draws exactly what the current rung allows: the underline and pips, then the circle and arrow, then the
/// handwritten nudge. The hint ink is generated in the background as soon as the slip is found but stays hidden
/// until the student reaches `.nudge`, then replays at the playback pace after the visual marks.
struct EscalationInkOverlay: View {
    @ObservedObject var ink: TutorCanvasInk
    let controller: TutorEscalationController
    var isActive: Bool

    var body: some View {
        let idle = !ink.hasInk && controller.retiring == nil && !controller.machine.isActive
        TimelineView(.animation(minimumInterval: 1.0 / 120.0, paused: !isActive || idle)) { context in
            Canvas { gc, size in
                let date = context.date
                let canvas = CGRect(origin: .zero, size: size)
                if let retiring = controller.retiring {
                    let t = date.timeIntervalSince(retiring.start) / TutorEscalationController.retireSeconds
                    var faded = gc
                    faded.opacity = max(0, 1 - t)
                    if t < 1 {
                        Self.draw(machine: retiring.machine, playback: retiring.playback, playhead: retiring.playheadMs,
                                  underlineRect: retiring.underlineRect, canvas: canvas, in: faded)
                    }
                }
                // The sage check un-writes when the page is touched (correct verdicts never start the ladder).
                for rubOut in ink.rubOuts {
                    Self.drawTutorStrokes(rubOut.strokes.filter { $0.role == .check }, playhead: rubOut.playheadMs(at: date),
                                          machine: TutorEscalation(), in: gc)
                }
                Self.draw(machine: controller.machine, playback: ink.playback, playhead: ink.playback.playheadMs(at: date),
                          underlineRect: controller.underlineRect, canvas: canvas, in: gc)
            }
        }
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }

    static let markColor = NotebookPalette.terracotta.opacity(0.85)
    static let hintColor = Color(red: 0.62, green: 0.29, blue: 0.16)

    static func draw(machine: TutorEscalation, playback: TutorInkPlayback, playhead: Double,
                     underlineRect: CGRect?, canvas: CGRect, in gc: GraphicsContext) {
        drawTutorStrokes(playback.strokes, playhead: playhead, machine: machine, in: gc)

        if let local = machine.spatialLocalMs(atMs: playhead) {
            // Between lines that nearly touch there is no room for the arrow, and none is needed.
            let shaft = machine.spatialMarks.first { $0.kind == .arrowShaft }?.points ?? []
            let hasArrow = zip(shaft, shaft.dropFirst()).reduce(0) { $0 + hypot($1.1.x - $1.0.x, $1.1.y - $1.0.y) } > 14
            for mark in machine.spatialMarks where mark.startMs <= local && (hasArrow || mark.kind == .circle) {
                stroke(mark.visiblePoints(atMs: local), color: markColor, width: 2.2, in: gc)
            }
        }

        if machine.visibleLayers.contains(.pips), let underlineRect {
            let underlineEnd = playback.strokes.first { $0.role == .underline }?.endMs ?? 0
            let alpha = min(1, max(0, (playhead - underlineEnd) / 260))
            if alpha > 0 {
                drawPips(filled: machine.filledPips, in: TutorEscalationTarget.pipRect(underline: underlineRect, canvas: canvas),
                         alpha: alpha, gc: gc)
            }
        }
    }

    static func drawTutorStrokes(_ strokes: [TutorInkStroke], playhead: Double, machine: TutorEscalation,
                                 in gc: GraphicsContext) {
        let hintStart = strokes.lazy.filter { $0.role == .hintMath || $0.role == .hintWords }.map(\.startMs).min()
        for s in strokes {
            guard let offset = machine.playbackOffsetMs(for: s.role.escalationRole, hintStartMs: hintStart) else { continue }
            let local = playhead - offset
            guard s.startMs <= local else { continue }
            let points = s.visiblePoints(at: local).map { CGPoint(x: $0.x, y: $0.y) }
            switch s.role {
            case .check: stroke(points, color: NotebookPalette.sage, width: 2.8, in: gc)
            case .hintMath, .hintWords: stroke(points, color: hintColor, width: 2.3, in: gc)
            case .underline, .arrow: stroke(points, color: markColor, width: 2.2, in: gc)
            }
        }
    }

    private static func stroke(_ points: [CGPoint], color: Color, width: CGFloat, in gc: GraphicsContext) {
        guard let first = points.first else { return }
        if points.count == 1 {
            gc.fill(Path(ellipseIn: CGRect(x: first.x - width / 2, y: first.y - width / 2, width: width, height: width)),
                    with: .color(color))
            return
        }
        var path = Path()
        path.move(to: first)
        for p in points.dropFirst() { path.addLine(to: p) }
        gc.stroke(path, with: .color(color), style: StrokeStyle(lineWidth: width, lineCap: .round, lineJoin: .round))
    }

    /// `● ○ ○`: three small dots in warm muted terracotta.
    private static func drawPips(filled: Int, in rect: CGRect, alpha: Double, gc: GraphicsContext) {
        let r: CGFloat = 2.6
        let step = (rect.width - 2 * r) / 2
        for i in 0..<3 {
            let c = CGPoint(x: rect.minX + r + CGFloat(i) * step, y: rect.midY)
            let dot = Path(ellipseIn: CGRect(x: c.x - r, y: c.y - r, width: 2 * r, height: 2 * r))
            if i < filled {
                gc.fill(dot, with: .color(NotebookPalette.terracotta.opacity(0.62 * alpha)))
            } else {
                gc.stroke(dot, with: .color(NotebookPalette.terracotta.opacity(0.42 * alpha)), lineWidth: 1)
            }
        }
    }
}

// MARK: - Footer pill

/// `Hint 0/3` … `Hint 3/3`; tapping it is the same as tapping the underline (handy near the page edges).
struct HintLevelPill: View {
    let controller: TutorEscalationController
    var action: () -> Void

    var body: some View {
        if let level = controller.level {
            Button(action: action) {
                HStack(spacing: 4) {
                    Image(systemName: level == .explain ? "lightbulb.fill" : "lightbulb")
                        .font(.system(size: 9.5, weight: .semibold))
                    Text(level.pillLabel)
                        .font(.system(size: 11, weight: .medium).monospacedDigit())
                }
                .foregroundStyle(NotebookPalette.terracotta)
                .padding(.horizontal, 8)
                .padding(.vertical, 3)
                .background(Capsule().fill(NotebookPalette.terracotta.opacity(0.10)))
                .fixedSize()
                .contentShape(Capsule())
            }
            .buttonStyle(.plain)
            .help(level == .explain ? "All hints shown" : "Show the next hint")
            .accessibilityLabel(level == .explain ? "Hint 3 of 3, all shown" : "Hint \(level.rawValue) of 3. Show next hint")
        }
    }
}

// MARK: - Apple Pencil Pro squeeze

/// Squeezing Apple Pencil Pro climbs one rung (iOS 17.5+).
struct PencilSqueezeEscalation: ViewModifier {
    var enabled: Bool
    var action: () -> Void

    func body(content: Content) -> some View {
        if #available(iOS 17.5, *) {
            content.onPencilSqueeze { phase in
                guard enabled, case .ended = phase else { return }
                action()
            }
        } else {
            content
        }
    }
}

// MARK: - Tap target

/// A sibling UIKit view above the PKCanvasView that only takes finger taps on the underline and its pip.
/// Apple Pencil, and fingers anywhere else, fall straight through `hitTest` to the canvas.
struct EscalationTapOverlay: UIViewRepresentable {
    var target: CGRect?
    var onTap: () -> Void
    /// Apple Pencil came down on the target (only reachable when UIKit can't tell the touch type at hit-test).
    var onPencilDown: () -> Void

    func makeUIView(context: Context) -> EscalationTapView {
        let view = EscalationTapView()
        view.backgroundColor = .clear
        view.isOpaque = false
        return view
    }

    func updateUIView(_ view: EscalationTapView, context: Context) {
        view.target = target
        view.onTap = onTap
        view.onPencilDown = onPencilDown
    }
}

final class EscalationTapView: UIView, UIGestureRecognizerDelegate {
    var target: CGRect?
    var onTap: (() -> Void)?
    var onPencilDown: (() -> Void)?

    private let tap = UITapGestureRecognizer()
    private let pencilCatcher = UILongPressGestureRecognizer()

    override init(frame: CGRect) {
        super.init(frame: frame)
        tap.addTarget(self, action: #selector(handleTap))
        tap.allowedTouchTypes = [NSNumber(value: UITouch.TouchType.direct.rawValue)]
        tap.cancelsTouchesInView = true
        tap.delaysTouchesBegan = false
        tap.delaysTouchesEnded = false
        tap.delegate = self

        // Safety net: a pencil touch claimed before UIKit knew its type hands the page straight back to writing.
        pencilCatcher.addTarget(self, action: #selector(handlePencil))
        pencilCatcher.allowedTouchTypes = [NSNumber(value: UITouch.TouchType.pencil.rawValue)]
        pencilCatcher.minimumPressDuration = 0
        pencilCatcher.cancelsTouchesInView = false
        pencilCatcher.delaysTouchesBegan = false
        pencilCatcher.delaysTouchesEnded = false

        addGestureRecognizer(tap)
        addGestureRecognizer(pencilCatcher)
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("init(coder:) is not supported") }

    override func hitTest(_ point: CGPoint, with event: UIEvent?) -> UIView? {
        guard isUserInteractionEnabled, !isHidden else { return nil }
        if let event, event.type != .touches { return nil }
        return TutorEscalationTarget.claims(Self.touchKind(event), at: point, target: target) ? self : nil
    }

    override func point(inside point: CGPoint, with event: UIEvent?) -> Bool {
        hitTest(point, with: event) != nil
    }

    private static func touchKind(_ event: UIEvent?) -> TutorEscalationTouchKind {
        guard let touches = event?.allTouches, !touches.isEmpty else { return .unknown }
        let starting = touches.filter { $0.phase == .began }
        let candidates = starting.isEmpty ? touches : starting
        if candidates.contains(where: { $0.type == .pencil }) { return .pencil }
        return candidates.contains(where: { $0.type == .direct }) ? .direct : .unknown
    }

    @objc private func handleTap(_ recognizer: UITapGestureRecognizer) {
        guard recognizer.state == .ended, let target, target.contains(recognizer.location(in: self)) else { return }
        onTap?()
    }

    @objc private func handlePencil(_ recognizer: UILongPressGestureRecognizer) {
        if recognizer.state == .began { onPencilDown?() }
    }

    func gestureRecognizer(_ gestureRecognizer: UIGestureRecognizer, shouldReceive touch: UITouch) -> Bool {
        gestureRecognizer === tap ? touch.type == .direct : touch.type == .pencil
    }
}

// MARK: - Haptics

enum EscalationHaptics {
    static func play(_ feedback: TutorEscalationFeedback) {
        switch feedback {
        case .ignored: return
        case .advanced: UIImpactFeedbackGenerator(style: .light).impactOccurred()
        case .capped: UIImpactFeedbackGenerator(style: .light).impactOccurred(intensity: 0.55)
        }
    }
}
