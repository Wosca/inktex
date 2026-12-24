import CoreGraphics
import Foundation

/// What the checker found on a page.
struct PageReview: Equatable, Sendable {
    /// Marks by equation id.
    var marks: [UInt64: CheckMark] = [:]
    var ghosts: [GraphChecker.Ghost] = []
    var graphs: [CGRect] = []

    var mistakes: Int { marks.values.filter { $0.level == .wrong }.count }
    var warnings: Int { marks.values.filter { $0.level == .incomplete }.count }

    init() {}

    /// Equations are only checked as the refined model or the user reads them, so that a slip of the quick
    /// first reading is never called a mistake.
    init(_ content: PageContent) {
        let objects = content.objects
        let struckOut = Set(content.relations.filter { $0.kind == .strikes }.map(\.to))
        let ready = objects.indices.filter { i in
            objects[i].kind == .equation && !struckOut.contains(i) && (objects[i].edit != nil || objects[i].refined.map { $0.confidence > 0.4 } == true)
        }
        // Axes and curves may be classed as nearly anything but writing.
        let ink = objects.filter { $0.kind != .equation && $0.kind != .text }.flatMap(\.strokes)
            .map { $0.points.map { CGPoint(x: $0.x, y: $0.y) } }
        let graphs = GraphChecker.check(ink: ink, labels: ready.map {
            .init(id: objects[$0].id, bounds: objects[$0].bounds, latex: objects[$0].latex ?? "")
        })
        marks = graphs.marks
        ghosts = graphs.ghosts
        self.graphs = graphs.frames

        let isReady = Set(ready)
        let lines = objects.indices.filter { objects[$0].kind == .equation && !graphs.labels.contains(objects[$0].id) }
        var checker = StepChecker()
        for column in Self.columns(lines, content).map({ $0.filter { !struckOut.contains($0) } }) {
            let read = column.map { isReady.contains($0) ? MathLine(latex: objects[$0].latex ?? "") : nil }
            for (line, mark) in zip(column, checker.check(read)) { marks[objects[line].id] = mark }
        }
    }

    /// What still applies after the page changed: marks of lines that are still there.
    func kept(on content: PageContent) -> PageReview {
        let ids = Set(content.objects.map(\.id))
        var result = self
        result.marks = marks.filter { ids.contains($0.key) }
        result.ghosts = ghosts.filter { ids.contains($0.id) }
        if ids.isEmpty { result.graphs = [] }
        return result
    }

    /// Pieces of working: lines that stand below each other without a large gap.
    static func columns(_ lines: [Int], _ content: PageContent) -> [[Int]] {
        let objects = content.objects
        func box(_ i: Int) -> Int? {
            content.relations.first { $0.kind == .encloses && $0.to == i && objects[$0.from].kind == .box }?.from
        }
        let heights = lines.map { objects[$0].bounds.height }.sorted()
        guard !heights.isEmpty else { return [] }
        let typical = min(max(heights[heights.count / 2], 30), 90)

        /// The gap from `a` down to `b`, or `nil` if `b` is not below it.
        func gap(_ a: Int, _ b: Int) -> CGFloat? {
            let (p, q) = (objects[a].bounds, objects[b].bounds)
            guard a != b, q.midY > p.maxY - 0.25 * p.height, q.minY > p.midY, box(a) == box(b) else { return nil }
            let shared = min(p.maxX, q.maxX) - max(p.minX, q.minX)
            guard shared > 0.3 * min(p.width, q.width) || abs(p.minX - q.minX) < 70 else { return nil }
            return max(0, q.minY - p.maxY)
        }
        var next: [Int: Int] = [:], hasLineAbove = Set<Int>()
        let pairs = lines.flatMap { a in lines.compactMap { b in gap(a, b).map { (a, b, $0) } } }
            .filter { $0.2 < 2.6 * typical }.sorted { $0.2 < $1.2 }
        for (a, b, _) in pairs where next[a] == nil && !hasLineAbove.contains(b) {
            next[a] = b
            hasLineAbove.insert(b)
        }
        let starts = lines.filter { !hasLineAbove.contains($0) }
            .sorted { (objects[$0].bounds.minY, objects[$0].bounds.minX) < (objects[$1].bounds.minY, objects[$1].bounds.minX) }
        return starts.map { start in Array(sequence(first: start) { next[$0] }) }
    }
}
