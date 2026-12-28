import InkTeXCAS
import SwiftUI

extension PageObjectKind {
    var title: String {
        switch self {
        case .equation: return "Equation"
        case .text: return "Text"
        case .box: return "Box"
        case .arrow: return "Arrow"
        case .drawing: return "Drawing"
        case .mark: return "Mark"
        }
    }

    var color: Color {
        switch self {
        case .equation: return .blue
        case .text: return .teal
        case .box: return .purple
        case .arrow: return .orange
        case .drawing: return .green
        case .mark: return .pink
        }
    }
}

/// Outlines around objects, thin lines between related ones, and what the checker found. Sits below the ink.
struct PageOverlay: View, Equatable {
    let content: PageContent
    var review = PageReview()
    var showsOutlines = true

    var body: some View {
        Canvas { context, _ in
            if showsOutlines {
                for object in content.objects where !isGraphInk(object) { draw(object, in: context) }
                for relation in content.relations where !isGraphInk(content.objects[relation.from]) && !isGraphInk(content.objects[relation.to]) && !isBetweenExercises(relation) {
                    draw(relation, in: context)
                }
            }
            for object in content.objects {
                if let mark = review.marks[object.id] { draw(mark, on: object, in: context) }
            }
        }
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }

    /// The page model takes any line below another for its next step. The checker knows better where something new begins.
    private func isBetweenExercises(_ relation: PageContent.Relation) -> Bool {
        relation.kind == .nextStep && review.starts.contains(content.objects[relation.to].id)
    }

    /// Axes and curves. Outlines would only clutter a graph.
    private func isGraphInk(_ object: PageObject) -> Bool {
        object.kind != .equation && object.kind != .text
            && review.graphs.contains { $0.insetBy(dx: -30, dy: -30).contains(CGPoint(x: object.bounds.midX, y: object.bounds.midY)) }
    }

    /// Colours the outline, and underlines a mistake like a spelling mistake.
    private func draw(_ mark: CheckMark, on object: PageObject, in context: GraphicsContext) {
        let outline = Path(roundedRect: object.outline, cornerRadius: 12, style: .continuous)
        context.fill(outline, with: .color(mark.level.color.opacity(mark.level == .wrong ? 0.10 : 0.05)))
        // A right step on top of a slip gets a dashed line.
        context.stroke(outline, with: .color(mark.level.color.opacity(0.7)),
                       style: StrokeStyle(lineWidth: mark.level == .correct ? 1.5 : 2, dash: mark.level == .correct && mark.follows != nil ? [6, 4] : []))
        guard mark.level == .wrong else { return }
        var wave = Path()
        let y = object.bounds.maxY + 4
        wave.move(to: CGPoint(x: object.bounds.minX, y: y))
        for (i, x) in stride(from: object.bounds.minX + 5, through: object.bounds.maxX + 5, by: 5).enumerated() {
            wave.addLine(to: CGPoint(x: x, y: i % 2 == 0 ? y - 4 : y))
        }
        context.stroke(wave, with: .color(.red), style: StrokeStyle(lineWidth: 2, lineCap: .round, lineJoin: .round))
    }

    private func draw(_ object: PageObject, in context: GraphicsContext) {
        guard review.marks[object.id] == nil else { return }
        let color = object.kind.color
        switch object.kind {
        case .arrow, .mark:
            // A rectangle around a diagonal arrow would cover its neighbours, so tint the ink instead.
            context.stroke(object.inkPath, with: .color(color.opacity(0.22)),
                           style: StrokeStyle(lineWidth: 14, lineCap: .round, lineJoin: .round))
        case .equation, .text, .box, .drawing:
            let outline = Path(roundedRect: object.outline, cornerRadius: 12, style: .continuous)
            if object.kind != .box { context.fill(outline, with: .color(color.opacity(0.06))) }
            context.stroke(outline, with: .color(color.opacity(0.55)), lineWidth: 1.5)
        }
    }

    private func draw(_ relation: PageContent.Relation, in context: GraphicsContext) {
        guard let line = PageLink.line(relation, content.objects) else { return }
        // A step that was checked shows how it went.
        let mark = relation.kind == .nextStep ? review.marks[content.objects[relation.to].id] : nil
        let color = (mark?.level.color ?? content.objects[relation.from].kind.color).opacity(0.85)
        var path = Path()
        path.move(to: line.start)
        path.addLine(to: line.end)
        let dash: [CGFloat] = relation.kind == .nextStep ? [5, 4] : []
        context.stroke(path, with: .color(color), style: StrokeStyle(lineWidth: 1.5, lineCap: .round, dash: dash))

        let angle = atan2(line.end.y - line.start.y, line.end.x - line.start.x)
        var head = Path()
        for side in [-0.5, 0.5] {
            head.move(to: line.end)
            head.addLine(to: CGPoint(x: line.end.x - 8 * cos(angle + side), y: line.end.y - 8 * sin(angle + side)))
        }
        context.stroke(head, with: .color(color), style: StrokeStyle(lineWidth: 1.5, lineCap: .round))
    }
}

/// The curve a wrong label belongs to, drawn by a dashed line that grows along the axes.
struct GhostCurve: View {
    let ghost: GraphChecker.Ghost
    @Environment(\.accessibilityReduceMotion) private var reducesMotion
    @State private var progress = 0.0

    var body: some View {
        Path { path in ghost.pieces.forEach { path.addLines($0) } }
            .trim(from: 0, to: progress)
            .stroke(.green, style: StrokeStyle(lineWidth: 3.5, lineCap: .round, lineJoin: .round, dash: [9, 8]))
            .onAppear { withAnimation(reducesMotion ? nil : .easeInOut(duration: 1.1)) { progress = 1 } }
            .allowsHitTesting(false)
            .accessibilityHidden(true)
    }
}

enum PageLink {
    /// Where to draw a relation, in the direction it is read: a drawn arrow gets a link from its source and one to
    /// its target. `nil` if the two objects touch, which shows the relation well enough.
    static func line(_ relation: PageContent.Relation, _ objects: [PageObject]) -> (start: CGPoint, end: CGPoint)? {
        let from = objects[relation.from], to = objects[relation.to]
        let line = relation.kind == .pointsFrom ? shortest(to, from) : shortest(from, to)
        return hypot(line.end.x - line.start.x, line.end.y - line.start.y) >= 6 ? line : nil
    }

    private static func shortest(_ a: PageObject, _ b: PageObject) -> (start: CGPoint, end: CGPoint) {
        if a.kind == .arrow || a.kind == .mark { return nearest(ink: a, to: b.outline) }
        if b.kind == .arrow || b.kind == .mark {
            let line = nearest(ink: b, to: a.outline)
            return (line.end, line.start)
        }
        if a.outline.contains(b.outline) { return inward(from: a.outline, to: b.outline) }
        if b.outline.contains(a.outline) {
            let line = inward(from: b.outline, to: a.outline)
            return (line.end, line.start)
        }
        let x = facing(a.outline.minX...a.outline.maxX, b.outline.minX...b.outline.maxX)
        let y = facing(a.outline.minY...a.outline.maxY, b.outline.minY...b.outline.maxY)
        return (CGPoint(x: x.0, y: y.0), CGPoint(x: x.1, y: y.1))
    }

    /// The closest ends of two ranges, or the middle of their overlap.
    private static func facing(_ a: ClosedRange<CGFloat>, _ b: ClosedRange<CGFloat>) -> (CGFloat, CGFloat) {
        if a.upperBound < b.lowerBound { return (a.upperBound, b.lowerBound) }
        if b.upperBound < a.lowerBound { return (a.lowerBound, b.upperBound) }
        let middle = (max(a.lowerBound, b.lowerBound) + min(a.upperBound, b.upperBound)) / 2
        return (middle, middle)
    }

    private static func inward(from outer: CGRect, to inner: CGRect) -> (start: CGPoint, end: CGPoint) {
        [
            (CGPoint(x: outer.minX, y: inner.midY), CGPoint(x: inner.minX, y: inner.midY)),
            (CGPoint(x: outer.maxX, y: inner.midY), CGPoint(x: inner.maxX, y: inner.midY)),
            (CGPoint(x: inner.midX, y: outer.minY), CGPoint(x: inner.midX, y: inner.minY)),
            (CGPoint(x: inner.midX, y: outer.maxY), CGPoint(x: inner.midX, y: inner.maxY)),
        ].map { (start: $0.0, end: $0.1) }.min { length($0) < length($1) }!
    }

    private static func nearest(ink: PageObject, to rect: CGRect) -> (start: CGPoint, end: CGPoint) {
        var best = (start: CGPoint.zero, end: CGPoint.zero), shortest = CGFloat.infinity
        for point in ink.strokes.flatMap(\.points) {
            let start = CGPoint(x: point.x, y: point.y)
            let line = (start: start, end: CGPoint(x: min(max(start.x, rect.minX), rect.maxX),
                                                   y: min(max(start.y, rect.minY), rect.maxY)))
            if length(line) < shortest { (best, shortest) = (line, length(line)) }
        }
        return best
    }

    private static func length(_ line: (start: CGPoint, end: CGPoint)) -> CGFloat {
        hypot(line.end.x - line.start.x, line.end.y - line.start.y)
    }
}

extension PageObject {
    var outline: CGRect { bounds.insetBy(dx: -8, dy: -8) }

    var inkPath: Path {
        Path { path in
            for stroke in strokes {
                let points = stroke.points.map { CGPoint(x: $0.x, y: $0.y) }
                path.addLines(points)
                // A dot has no length and would not be drawn.
                if points.count == 1 { path.addLine(to: points[0]) }
            }
        }
    }
}

/// Paper with dots.
struct PageBackground: View {
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        Canvas { context, size in
            let isDark = colorScheme == .dark
            context.fill(Path(CGRect(origin: .zero, size: size)), with: .color(isDark ? Color(white: 0.11) : .white))
            var dots = Path()
            for x in stride(from: 24, to: size.width, by: 24) {
                for y in stride(from: 24, to: size.height, by: 24) {
                    dots.addEllipse(in: CGRect(x: x - 1, y: y - 1, width: 2, height: 2))
                }
            }
            context.fill(dots, with: .color(isDark ? .white.opacity(0.11) : .black.opacity(0.09)))
        }
        .accessibilityHidden(true)
    }
}
