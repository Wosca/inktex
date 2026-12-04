import SwiftUI

/// Draws the tutor's ink over the canvas, stroke by stroke at the timestamps the pen timing model chose,
/// and un-writes it in reverse (3.5x) when dismissed. Purely visual: it never takes touches.
struct TutorOverlayView: View {
    @ObservedObject var tutor: TutorCoordinator
    @Environment(\.colorScheme) private var colorScheme

    private var inkColor: Color {
        colorScheme == .dark ? Color(red: 0.89, green: 0.55, blue: 0.40) : Color(red: 0.722, green: 0.353, blue: 0.204)
    }
    private var checkColor: Color { Color(red: 0.369, green: 0.604, blue: 0.471) }

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 120.0, paused: !tutor.hasInk)) { context in
            Canvas { gc, _ in
                guard tutor.hasInk else { return }
                let playhead = tutor.playheadMs(at: context.date)
                var tip: CGPoint? = nil
                for stroke in tutor.strokes where stroke.startMs <= playhead && stroke.points.count > 0 {
                    var path = Path()
                    let pts = stroke.points
                    path.move(to: CGPoint(x: pts[0].x, y: pts[0].y))
                    var last = CGPoint(x: pts[0].x, y: pts[0].y)
                    for i in 1..<max(1, pts.count) {
                        let t1 = stroke.times[i]
                        if t1 <= playhead {
                            last = CGPoint(x: pts[i].x, y: pts[i].y)
                            path.addLine(to: last)
                        } else {
                            let t0 = stroke.times[i - 1]
                            let f = t1 > t0 ? (playhead - t0) / (t1 - t0) : 1
                            last = CGPoint(x: pts[i - 1].x + (pts[i].x - pts[i - 1].x) * f,
                                           y: pts[i - 1].y + (pts[i].y - pts[i - 1].y) * f)
                            path.addLine(to: last)
                            tip = last
                            break
                        }
                    }
                    let color = stroke.role == .check ? checkColor : inkColor
                    let width: CGFloat = stroke.role == .hintMath || stroke.role == .hintWords ? 2.3 : 2.6
                    gc.stroke(path, with: .color(color.opacity(0.95)),
                              style: StrokeStyle(lineWidth: width, lineCap: .round, lineJoin: .round))
                    if pts.count == 1 {
                        gc.fill(Path(ellipseIn: CGRect(x: pts[0].x - 1.4, y: pts[0].y - 1.4, width: 2.8, height: 2.8)),
                                with: .color(color))
                    }
                }
                if let tip, tutor.unwriteStart == nil {
                    gc.fill(Path(ellipseIn: CGRect(x: tip.x - 3, y: tip.y - 3, width: 6, height: 6)),
                            with: .color(inkColor.opacity(0.35)))
                }
            }
        }
        .allowsHitTesting(false)
    }
}
