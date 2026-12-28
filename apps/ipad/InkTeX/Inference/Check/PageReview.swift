import CoreGraphics
import Foundation
import InkTeXCAS

/// What the checker found on a page.
struct PageReview: Equatable, Sendable {
    /// Marks by equation id.
    var marks: [UInt64: CheckMark] = [:]
    /// For a line that carries on an earlier slip, the line that has it.
    var origins: [UInt64: UInt64] = [:]
    var ghosts: [GraphChecker.Ghost] = []
    var graphs: [CGRect] = []
    /// False while a line changed since the check, or a complaint about the last line waits for the pen to rest.
    private(set) var isFinal = false
    /// The equations as they were checked, by id, and the pieces of working they form.
    private var checked: [UInt64: String] = [:]
    private(set) var columns: [[UInt64]] = []
    /// Lines that begin something new, although they stand below another line.
    private(set) var starts: Set<UInt64> = []
    /// Lines without a mark that no marked line carries on from. Check has to say something about them.
    private(set) var unjudged: Set<UInt64> = []

    /// Lines below others that nothing was said about.
    var undecided: Int { columns.reduce(0) { $0 + $1.dropFirst().filter { marks[$0] == nil && !starts.contains($0) }.count } }
    var correct: Int { count(.correct) }
    var mistakes: Int { count(.wrong) }
    var warnings: Int { count(.incomplete) }
    var misreadings: Int { count(.misread) }

    private func count(_ level: CheckMark.Level) -> Int { marks.values.reduce(0) { $0 + ($1.level == level ? 1 : 0) } }

    init() {}

    /// Equations are only checked as the refined model or the user reads them, so that a slip of the quick
    /// first reading is never called a mistake.
    /// Stops early in a cancelled task.
    /// - Parameter checker: Remembers what it has seen, so after a change only the lines from there on are worked out again.
    init(_ content: PageContent, checker: StepChecker = StepChecker()) {
        let objects = content.objects
        checked = Self.texts(content)
        let struckOut = Set(content.relations.filter { $0.kind == .strikes }.map(\.to))
        let ready = objects.indices.filter { i in
            objects[i].kind == .equation && !struckOut.contains(i) && objects[i].isReadWell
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
        for column in Self.columns(lines, content).map({ $0.filter { !struckOut.contains($0) } }) {
            guard !Task.isCancelled else { return }
            let read = column.map { isReady.contains($0) ? objects[$0].line : nil }
            columns.append(column.map { objects[$0].id })
            let found = checker.check(read)
            let working = Working(read, found) { checker.check([$0])[0]?.level == .wrong }
            starts.formUnion(working.starts.map { objects[column[$0]].id })
            unjudged.formUnion(working.unjudged.map { objects[column[$0]].id })
            for (line, mark) in zip(column, found) {
                marks[objects[line].id] = mark
                if let origin = mark?.follows, column.indices.contains(origin) { origins[objects[line].id] = objects[column[origin]].id }
            }
        }
        isFinal = true
    }

    private static func texts(_ content: PageContent) -> [UInt64: String] {
        Dictionary(content.equations.map { ($0.id, $0.latex ?? "") }, uniquingKeysWith: { a, _ in a })
    }

    /// What still applies after the page changed: marks of lines that are still there and say the same. A line that
    /// was read or typed anew takes the marks of the lines below it along.
    func kept(on content: PageContent) -> PageReview {
        let texts = Self.texts(content)
        guard texts != checked else { return self }
        let anew = Set(checked.compactMap { id, text in texts[id] == nil || texts[id] == text ? nil : id })
        let below = columns.flatMap { $0.drop { !anew.contains($0) } }
        let ids = Set(texts.keys).subtracting(anew).subtracting(below)
        var result = self
        result.isFinal = false
        result.marks = marks.filter { ids.contains($0.key) }
        result.origins = origins.filter { ids.contains($0.key) && ids.contains($0.value) }
        result.ghosts = ghosts.filter { ids.contains($0.id) }
        result.starts = starts.intersection(ids)
        result.unjudged = unjudged.intersection(ids)
        if texts.isEmpty { result.graphs = [] }
        return result
    }

    /// Without complaints about one line, which may not be finished yet. What `shown` already says about it stays.
    func sparing(_ line: UInt64?, shown: PageReview) -> PageReview {
        guard let line, let mark = marks[line], mark.level != .correct, shown.marks[line] != mark else { return self }
        var result = self
        result.isFinal = false
        result.marks[line] = shown.marks[line]
        result.ghosts.removeAll { $0.id == line }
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

extension PageObject {
    /// Sure enough to be checked. A slip in anything less would be the reader's.
    var isReadWell: Bool { edit != nil || refined.map { $0.confidence > 0.4 } == true }

    /// What the checker reads. The user's own text has no other readings.
    var line: MathLine { MathLine(latex: latex ?? "", alternatives: edit == nil ? refined?.alternatives ?? [] : []) }
}
