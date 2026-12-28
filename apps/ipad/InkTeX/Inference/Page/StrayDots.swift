import CoreGraphics
import Foundation

/// A resting Pencil leaves dots. As a line of its own such a dot interrupts the working, the page model may join two
/// lines through it, and the reader takes it for a minus or a power. A decimal point, a multiplication dot or the dot
/// of an i stands within reach of its line and stays.
struct StrayDots {
    private let strokes: [RawStroke]
    private let boxes: [CGRect]
    /// How large a dot can be.
    private let dotSize: CGFloat
    /// How far a dot can stand from its line.
    private let reach: CGFloat

    init(_ strokes: [RawStroke]) {
        self.strokes = strokes
        boxes = strokes.map { [$0].bounds }
        // Bars and dots say nothing about the size of the writing.
        let heights = boxes.map(\.height).filter { $0 > 12 }.sorted()
        let glyph = heights.isEmpty ? 50 : min(max(heights[heights.count / 2], 30), 90)
        dotSize = max(4, 0.08 * glyph)
        reach = 0.35 * glyph
    }

    /// The objects on the page, without stray dots.
    func analyze(with analyzer: any PageAnalyzing) async throws -> PageAnalysis {
        let dots = strokes.indices.filter { isDot($0) }
        guard !dots.isEmpty else { return try await analyzer.analyze(strokes) }
        let alone = clusters(dots).filter { $0.count <= 2 && $0.allSatisfy { !touchesInk($0) } }.joined()
        let rest = strokes.indices.filter { !alone.contains($0) }
        guard !rest.isEmpty else { return PageAnalysis() }
        var page = try await analyzer.analyze(rest.map { strokes[$0] })
        for g in page.groups.indices { page.groups[g].strokes = page.groups[g].strokes.map { rest[$0] } }
        return sorted(page, alone: Array(alone))
    }

    /// Puts each dot into the line it stands next to, and leaves out those that stand next to none.
    /// - Parameter alone: Dots that are in no group yet.
    private func sorted(_ page: PageAnalysis, alone: [Int]) -> PageAnalysis {
        var groups: [PageAnalysis.Group?] = page.groups, loose = alone
        for (g, group) in page.groups.enumerated() where group.kind == .equation {
            let ink = group.strokes.filter { !isDot($0) }
            if ink.isEmpty {
                // More dots than two mean something.
                guard group.strokes.count <= 2 else { continue }
                loose += group.strokes
                groups[g] = nil
            } else {
                let line = bounds(ink)
                let far = clusters(group.strokes.filter(isDot)).filter { $0.count <= 2 && !isNear(bounds($0), line) }.joined()
                groups[g]?.strokes.removeAll { far.contains($0) }
                loose += far
            }
        }
        for dot in loose {
            let near = groups.indices.compactMap { g -> (group: Int, gap: CGFloat)? in
                guard let group = groups[g] else { return nil }
                switch group.kind {
                case .equation: guard isNear(boxes[dot], bounds(group.strokes)) else { return nil }
                // A point in a graph.
                case .drawing: guard bounds(group.strokes).contains(boxes[dot]) else { return nil }
                case .text, .box, .arrow, .mark: return nil
                }
                return (g, group.strokes.map { boxes[$0].gap(to: boxes[dot]) }.min() ?? 0)
            }
            guard let home = near.min(by: { $0.gap < $1.gap })?.group else { continue }
            groups[home]?.strokes.append(dot)
            groups[home]?.strokes.sort()
        }

        var result = page, number: [Int: Int] = [:]
        for g in groups.indices where groups[g] != nil { number[g] = number.count }
        result.groups = groups.compactMap { $0 }
        result.relations = page.relations.compactMap { relation in
            guard let from = number[relation.from], let to = number[relation.to] else { return nil }
            return .init(from: from, to: to, kind: relation.kind)
        }
        return result
    }

    private func isDot(_ stroke: Int) -> Bool { max(boxes[stroke].width, boxes[stroke].height) <= dotSize }

    /// Another stroke, not only the frame around it, comes near the dot.
    private func touchesInk(_ dot: Int) -> Bool {
        let (x, y) = (boxes[dot].midX, boxes[dot].midY)
        return strokes.indices.contains { other in
            guard !isDot(other), boxes[other].gap(to: boxes[dot]) <= reach else { return false }
            let points = strokes[other].points
            return zip(points, points.dropFirst()).contains { a, b in
                let (dx, dy) = (b.x - a.x, b.y - a.y), length = dx * dx + dy * dy
                let t = length > 0 ? min(max(((x - a.x) * dx + (y - a.y) * dy) / length, 0), 1) : 0
                return hypot(a.x + t * dx - x, a.y + t * dy - y) <= reach
            }
        }
    }

    private func isNear(_ dot: CGRect, _ line: CGRect) -> Bool {
        // In front of a line only a decimal point makes sense, and it stands close.
        dot.gap(to: line) <= (dot.maxX < line.minX ? reach / 2 : reach)
    }

    private func bounds(_ strokes: [Int]) -> CGRect { strokes.reduce(CGRect.null) { $0.union(boxes[$1]) } }

    /// Dots within reach of each other.
    private func clusters(_ dots: [Int]) -> [[Int]] {
        dots.reduce(into: []) { clusters, dot in
            let near = clusters.indices.filter { c in clusters[c].contains { boxes[$0].gap(to: boxes[dot]) <= reach } }
            let joined = near.flatMap { clusters[$0] } + [dot]
            for c in near.reversed() { clusters.remove(at: c) }
            clusters.append(joined)
        }
    }
}
