import UIKit

/// The strokes of a demo as placed on a canvas, and which of them are written at a given moment.
struct DemoTimeline {
    struct Position: Equatable {
        /// Strokes that are complete.
        var finished: Int
        /// Points of the next stroke that are already written.
        var partialPoints: Int
    }

    let strokes: [RawStroke]
    let durationMs: Double
    private let startMs: Double

    /// Shrinks the demo to fit `canvas`, never enlarges it, and centres it. The times end at `endMs`, so ink the user
    /// adds afterwards is always newer.
    init(demo: InkDemo, canvas: CGSize, endMs: Double) {
        let scale = min(1, canvas.width / demo.width, canvas.height / demo.height)
        let dx = ((canvas.width - demo.width * scale) / 2).rounded()
        let dy = ((canvas.height - demo.height * scale) / 2).rounded()
        let duration = demo.rawStrokes.last?.points.last?.timeMs ?? 0
        let start = (endMs - duration).rounded()
        durationMs = duration
        startMs = start
        strokes = demo.rawStrokes.map { stroke in
            RawStroke(points: stroke.points.map {
                RawStrokePoint(x: $0.x * scale + dx, y: $0.y * scale + dy, timeMs: start + ($0.timeMs ?? 0))
            })
        }
    }

    /// `elapsedMs` counts from the start of the demo. Searches on from `finished` strokes.
    func position(at elapsedMs: Double, after finished: Int = 0) -> Position {
        let now = startMs + elapsedMs
        var index = finished
        while index < strokes.count, (strokes[index].points.last?.timeMs ?? 0) <= now { index += 1 }
        guard index < strokes.count else { return Position(finished: index, partialPoints: 0) }
        let written = strokes[index].points.prefix { ($0.timeMs ?? 0) <= now }.count
        return Position(finished: index, partialPoints: written)
    }
}

/// Writes a demo on a canvas at recorded speed. Finished strokes go through the canvas like the user's own,
/// so recognition runs as usual.
@MainActor
final class DemoPlayer: ObservableObject {
    enum State: Equatable { case idle, playing, paused, finished }

    @Published private(set) var state = State.idle
    @Published private(set) var demo: InkDemo?
    @Published private(set) var progress = 0.0
    @Published var isDoubleSpeed = false

    private weak var canvas: PencilCanvasController?
    private var timeline: DemoTimeline?
    private var link: CADisplayLink?
    private var lastTick: CFTimeInterval?
    private var elapsedMs = 0.0
    private var finished = 0
    private var isPenDown = false

    /// Replaces the ink on `canvas`. Playback starts once the canvas is on screen and has a size.
    func play(_ demo: InkDemo, on canvas: PencilCanvasController) {
        stop()
        self.demo = demo
        self.canvas = canvas
        canvas.clear()
        // The pen would mix with the demo's strokes.
        canvas.canvas().drawingGestureRecognizer.isEnabled = false
        state = .playing
        let link = CADisplayLink(target: DisplayLinkTarget(self), selector: #selector(DisplayLinkTarget.tick))
        link.add(to: .main, forMode: .common)
        self.link = link
    }

    func togglePause() {
        switch state {
        case .playing: state = .paused
        case .paused: state = .playing
        case .idle, .finished: return
        }
        link?.isPaused = state == .paused
        lastTick = nil
    }

    func skipToEnd() {
        guard state == .playing || state == .paused, let timeline = timeline ?? makeTimeline() else { return }
        self.timeline = timeline
        elapsedMs = timeline.durationMs
        show(timeline)
    }

    /// Ends playback and leaves the ink written so far.
    func stop() {
        endPlayback()
        demo = nil
        state = .idle
    }

    private func endPlayback() {
        link?.invalidate()
        link = nil
        lastTick = nil
        timeline = nil
        elapsedMs = 0
        finished = 0
        progress = 0
        canvas?.removePartialStroke()
        canvas?.canvasView?.drawingGestureRecognizer.isEnabled = true
        if isPenDown { canvas?.onPenUp() }
        isPenDown = false
    }

    private func makeTimeline() -> DemoTimeline? {
        guard let demo, let view = canvas?.canvasView, view.window != nil, view.bounds.width > 50, view.bounds.height > 50
        else { return nil }
        return DemoTimeline(demo: demo, canvas: view.bounds.size, endMs: Date().timeIntervalSince1970 * 1000)
    }

    fileprivate func tick(_ link: CADisplayLink) {
        defer { lastTick = link.timestamp }
        guard let timeline = timeline ?? makeTimeline() else { return }
        self.timeline = timeline
        // Capped, so the demo does not jump ahead after the app was in the background.
        let step = min(link.timestamp - (lastTick ?? link.timestamp), 0.1)
        elapsedMs += step * 1000 * (isDoubleSpeed ? 2 : 1)
        show(timeline)
    }

    private func show(_ timeline: DemoTimeline) {
        guard let canvas else { return stop() }
        let position = timeline.position(at: elapsedMs, after: finished)
        if position.finished > finished {
            canvas.addStrokes(Array(timeline.strokes[finished..<position.finished]))
            canvas.removePartialStroke()
            finished = position.finished
            isPenDown = false
        }
        if position.partialPoints > 0 {
            if !isPenDown { canvas.onPenDown() }
            isPenDown = true
            canvas.showPartialStroke(timeline.strokes[finished].points.prefix(position.partialPoints))
        }
        if finished == timeline.strokes.count {
            endPlayback()
            state = .finished
            progress = 1
        } else {
            // Whole percents, so the bar does not redraw for every frame.
            let percent = (elapsedMs / timeline.durationMs * 100).rounded(.down) / 100
            if percent != progress { progress = percent }
        }
    }
}

/// A display link keeps its target alive, so it gets this instead of the player.
private final class DisplayLinkTarget {
    weak var player: DemoPlayer?
    init(_ player: DemoPlayer) { self.player = player }

    @MainActor @objc func tick(_ link: CADisplayLink) {
        if let player { player.tick(link) } else { link.invalidate() }
    }
}
