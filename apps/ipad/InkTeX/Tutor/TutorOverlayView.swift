import SwiftUI

/// What the tutor says in print, with typeset maths.
struct TutorNote: View {
    var text: String

    var body: some View {
        MathText(text: text, look: .note)
            .frame(maxWidth: 620)
    }
}

/// Draws streamed ink and its reverse playback over the page without taking touches.
struct TutorOverlayView: View {
    @ObservedObject var ink: TutorCanvasInk
    @Environment(\.colorScheme) private var colorScheme

    private var inkColor: Color {
        colorScheme == .dark ? Color(red: 0.89, green: 0.55, blue: 0.40) : Color(red: 0.722, green: 0.353, blue: 0.204)
    }
    private var checkColor: Color { Color(red: 0.369, green: 0.604, blue: 0.471) }

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 120.0, paused: !ink.hasInk)) { context in
            Canvas { gc, _ in
                let date = context.date
                for rubOut in ink.rubOuts {
                    draw(rubOut.strokes, at: rubOut.playheadMs(at: date), in: gc)
                }
                let playback = ink.playback
                let playhead = playback.playheadMs(at: date)
                draw(playback.strokes, at: playhead, in: gc, tipIndex: playback.activeStrokeIndex(at: playhead))
            }
        }
        .allowsHitTesting(false)
    }

    private func draw(_ strokes: [TutorInkStroke], at playhead: Double, in gc: GraphicsContext, tipIndex: Int? = nil) {
        var tip: (CGPoint, Color)?
        for (index, stroke) in strokes.enumerated() {
            if stroke.startMs > playhead { break }
            let points = stroke.visiblePoints(at: playhead)
            guard let first = points.first, let last = points.last else { continue }
            let color = stroke.role == .check ? checkColor : inkColor
            let width: CGFloat = stroke.role == .hintMath || stroke.role == .hintWords ? 2.3 : 2.6
            if points.count == 1 {
                let dot = CGRect(x: first.x - width / 2, y: first.y - width / 2, width: width, height: width)
                gc.fill(Path(ellipseIn: dot), with: .color(color))
            } else {
                var path = Path()
                path.move(to: CGPoint(x: first.x, y: first.y))
                for point in points.dropFirst() { path.addLine(to: CGPoint(x: point.x, y: point.y)) }
                gc.stroke(path, with: .color(color.opacity(0.95)),
                          style: StrokeStyle(lineWidth: width, lineCap: .round, lineJoin: .round))
            }
            if index == tipIndex {
                tip = (CGPoint(x: last.x, y: last.y), color)
            }
        }
        if let (point, color) = tip {
            gc.fill(Path(ellipseIn: CGRect(x: point.x - 3, y: point.y - 3, width: 6, height: 6)),
                    with: .color(color.opacity(0.35)))
        }
    }
}
