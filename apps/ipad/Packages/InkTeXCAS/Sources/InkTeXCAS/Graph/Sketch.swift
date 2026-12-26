import Foundation
#if canImport(CoreGraphics)
import CoreGraphics
#endif

/// Axes with what is drawn between them.
struct Graph {
    struct Axes: Equatable {
        var origin: CGPoint
        var left, right, top, bottom: CGFloat
        var frame: CGRect { CGRect(x: left, y: top, width: right - left, height: bottom - top) }
    }

    var axes: Axes
    var curves: [[CGPoint]] = []
    /// Upright lines other than the axis, by their place from left to right: asymptotes, lines of symmetry, bounds.
    var uprights: [CGFloat] = []
    /// Dashed level lines.
    var levels: [CGFloat] = []
    var dots: [CGPoint] = []

    static func find(in ink: [[CGPoint]]) -> [Graph] {
        let strokes = ink.filter { $0.count > 1 }
        struct Line { let stroke: Int; let from, to: CGPoint }
        var level: [Line] = [], upright: [Line] = [], graphs: [Graph] = [], used = Set<Int>()
        for (i, stroke) in strokes.enumerated() {
            let a = stroke[0], b = stroke[stroke.count - 1], chord = distance(a, b)
            if chord >= 90, chord > 0.93 * length(stroke) {
                if abs(b.y - a.y) < 0.18 * abs(b.x - a.x) { level.append(Line(stroke: i, from: a.x < b.x ? a : b, to: a.x < b.x ? b : a)) }
                if abs(b.x - a.x) < 0.18 * abs(b.y - a.y) { upright.append(Line(stroke: i, from: a.y < b.y ? a : b, to: a.y < b.y ? b : a)) }
            } else if let axes = corner(stroke) {
                graphs.append(Graph(axes: axes))
                used.insert(i)
            }
        }
        let pairs = level.flatMap { h in upright.map { (h, $0) } }.compactMap { h, v -> (h: Line, v: Line, axes: Axes, size: CGFloat)? in
            let (w, t) = (h.to.x - h.from.x, v.to.y - v.from.y)
            // Where the two cross, with some room for lines that only just miss each other.
            let x = v.from.x + (v.to.x - v.from.x) * ((h.from.y + h.to.y) / 2 - v.from.y) / t
            let y = h.from.y + (h.to.y - h.from.y) * (x - h.from.x) / w
            guard x > h.from.x - 0.12 * w, x < h.to.x + 0.05 * w, y > v.from.y - 0.05 * t, y < v.to.y + 0.12 * t,
                  max(w, t) < 4 * min(w, t) else { return nil }
            let axes = Axes(origin: CGPoint(x: x, y: y), left: min(h.from.x, x), right: h.to.x, top: v.from.y, bottom: max(v.to.y, y))
            return (h, v, axes, w + t)
        }.sorted { $0.size > $1.size }
        for pair in pairs where !used.contains(pair.h.stroke) && !used.contains(pair.v.stroke) {
            // A tick mark or a straight curve is not an axis of its own.
            guard !graphs.contains(where: { $0.axes.frame.insetBy(dx: -10, dy: -10).contains(pair.axes.frame) }) else { continue }
            graphs.append(Graph(axes: pair.axes))
            used.formUnion([pair.h.stroke, pair.v.stroke])
        }
        for g in graphs.indices { graphs[g].fill(with: strokes, used: &used, dots: ink) }
        return graphs
    }

    private mutating func fill(with strokes: [[CGPoint]], used: inout Set<Int>, dots ink: [[CGPoint]]) {
        let frame = axes.frame, room = frame.insetBy(dx: -0.15 * frame.width, dy: -0.25 * frame.height)
        var dashes: [CGRect] = []
        for (i, stroke) in strokes.enumerated() where !used.contains(i) {
            guard stroke.filter(room.contains).count * 10 >= stroke.count * 9 else { continue }
            let size = Self.length(stroke), box = Self.box(stroke), isStraight = Self.distance(stroke[0], stroke[stroke.count - 1]) > 0.93 * size
            if isStraight, size > 0.4 * frame.height, box.width < 0.1 * box.height {
                uprights.append(box.midX)
            } else if size > 0.4 * min(frame.width, frame.height) {
                curves.append(Self.resample(stroke, 80))
            } else {
                if isStraight, size > 5 { dashes.append(box) }
                continue
            }
            used.insert(i)
        }
        uprights += Self.rows(dashes.filter { $0.width < 0.35 * $0.height }.map { ($0.midX, $0.minY, $0.maxY) }, span: 0.4 * frame.height)
        levels += Self.rows(dashes.filter { $0.height < 0.35 * $0.width }.map { ($0.midY, $0.minX, $0.maxX) }, span: 0.4 * frame.width)
        // Tick marks on the axes make no dashed line.
        uprights.removeAll { abs($0 - axes.origin.x) < 8 }
        levels.removeAll { abs($0 - axes.origin.y) < 8 }
        dots = ink.map { Self.box($0) }.filter { max($0.width, $0.height) < 13 && room.contains($0) }.map { CGPoint(x: $0.midX, y: $0.midY) }
    }

    /// Dashes behind each other: where they lie, if they reach far enough.
    private static func rows(_ dashes: [(place: CGFloat, from: CGFloat, to: CGFloat)], span: CGFloat) -> [CGFloat] {
        var rest = dashes.sorted { $0.place < $1.place }, result: [CGFloat] = []
        while let first = rest.first {
            let row = rest.prefix { $0.place - first.place < 9 }
            rest.removeFirst(row.count)
            let reach = row.map(\.to).max()! - row.map(\.from).min()!, ink = row.reduce(0) { $0 + $1.to - $1.from }
            if row.count >= 3, reach > span, ink > 0.3 * reach { result.append(row.reduce(0) { $0 + $1.place } / CGFloat(row.count)) }
        }
        return result
    }

    /// Both axes in one stroke, like an L.
    private static func corner(_ stroke: [CGPoint]) -> Axes? {
        let a = stroke[0], b = stroke[stroke.count - 1], chord = distance(a, b)
        func away(_ p: CGPoint) -> CGFloat { abs((b.x - a.x) * (a.y - p.y) - (a.x - p.x) * (b.y - a.y)) }
        guard chord > 120, let turn = stroke.max(by: { away($0) < away($1) }) else { return nil }
        let first = distance(a, turn), second = distance(turn, b)
        guard min(first, second) > 90, first + second > 0.94 * length(stroke) else { return nil }
        let (up, along) = abs(a.x - turn.x) < abs(b.x - turn.x) ? (a, b) : (b, a)
        guard abs(up.x - turn.x) < 0.18 * abs(up.y - turn.y), abs(along.y - turn.y) < 0.18 * abs(along.x - turn.x),
              up.y < turn.y, along.x > turn.x else { return nil }
        return Axes(origin: turn, left: turn.x, right: along.x, top: up.y, bottom: turn.y)
    }

    // MARK: Geometry

    static func distance(_ a: CGPoint, _ b: CGPoint) -> CGFloat { hypot(a.x - b.x, a.y - b.y) }
    static func distance(_ curve: [CGPoint], _ box: CGRect) -> CGFloat { curve.map { box.gap(to: $0) }.min() ?? .infinity }
    static func length(_ stroke: [CGPoint]) -> CGFloat { zip(stroke, stroke.dropFirst()).reduce(0) { $0 + distance($1.0, $1.1) } }

    static func box(_ stroke: [CGPoint]) -> CGRect {
        guard var low = stroke.first else { return .null }
        var high = low
        for p in stroke { (low.x, low.y, high.x, high.y) = (min(low.x, p.x), min(low.y, p.y), max(high.x, p.x), max(high.y, p.y)) }
        return CGRect(x: low.x, y: low.y, width: high.x - low.x, height: high.y - low.y)
    }

    /// Points at even distances along the stroke.
    static func resample(_ stroke: [CGPoint], _ count: Int) -> [CGPoint] {
        let step = length(stroke) / CGFloat(count - 1)
        guard step > 0 else { return stroke }
        var result = [stroke[0]], walked: CGFloat = 0
        for (a, b) in zip(stroke, stroke.dropFirst()) {
            let size = distance(a, b)
            while result.count < count, walked + size >= step * CGFloat(result.count) - 1e-6 {
                let t = size == 0 ? 0 : (step * CGFloat(result.count) - walked) / size
                result.append(CGPoint(x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t))
            }
            walked += size
        }
        return result
    }
}

extension CGRect {
    func gap(to p: CGPoint) -> CGFloat { hypot(max(minX - p.x, p.x - maxX, 0), max(minY - p.y, p.y - maxY, 0)) }
    func gap(to b: CGRect) -> CGFloat { hypot(max(minX - b.maxX, b.minX - maxX, 0), max(minY - b.maxY, b.minY - maxY, 0)) }
}
