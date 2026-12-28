import CoreGraphics
import Foundation

/// Finds a place for each equation's chip: close to the equation, and off the ink while there is free paper.
enum ChipLayout {
    struct Item {
        let id: UInt64
        let equation: CGRect
        let size: CGSize
        /// Behind the equation is the natural place, not below it.
        var isBeside = false
    }

    private static let cell: CGFloat = 8
    private static let gap: CGFloat = 10
    private static let edge: CGFloat = 6

    /// - Parameters:
    ///   - items: In order of priority; earlier chips choose first.
    ///   - marks: What else is on the page and should stay visible.
    static func place(_ items: [Item], around objects: [PageObject], and marks: [CGRect] = [], in page: CGSize) -> [UInt64: CGRect] {
        guard page.width > 0, page.height > 0 else { return [:] }
        var taken = Occupancy(page: page, cell: cell)
        for object in objects {
            switch object.kind {
            // The inside of a box is free, and so is the paper beside a diagonal arrow.
            case .box, .arrow, .mark: object.strokes.forEach { taken.mark($0) }
            case .equation, .text, .drawing: taken.mark(object.bounds)
            }
        }
        marks.forEach { taken.mark($0) }
        let equations = objects.filter { $0.kind == .equation }
        var result: [UInt64: CGRect] = [:]
        for item in items {
            taken.update()
            let others = equations.filter { $0.id != item.id }.map(\.bounds)
            let frame = best(for: item, others, taken, page)
            taken.mark(frame)
            result[item.id] = frame
        }
        return result
    }

    static func covers(_ chips: [UInt64: CGRect], _ ink: [CGRect]) -> Bool {
        ink.contains { stroke in chips.values.contains { $0.intersects(stroke.insetBy(dx: -1, dy: -1)) } }
    }

    private static func best(for item: Item, _ others: [CGRect], _ taken: Occupancy, _ page: CGSize) -> CGRect {
        let target = item.equation, size = item.size
        let right = max(edge, page.width - size.width - edge), bottom = max(edge, page.height - size.height - edge)
        let columns = [target.minX, target.midX - size.width / 2, target.maxX - size.width]
        let rows = [target.midY - size.height / 2, target.minY, target.maxY - size.height]
        var corners = columns.flatMap { [CGPoint(x: $0, y: target.maxY + gap), CGPoint(x: $0, y: target.minY - gap - size.height)] }
        corners += rows.flatMap { [CGPoint(x: target.maxX + gap, y: $0), CGPoint(x: target.minX - gap - size.width, y: $0)] }
        for x in stride(from: edge, through: right, by: cell * 2) {
            for y in stride(from: edge, through: bottom, by: cell * 2) { corners.append(CGPoint(x: x, y: y)) }
        }

        var best = CGRect(origin: CGPoint(x: edge, y: edge), size: size), lowest = CGFloat.infinity
        for corner in corners {
            let frame = CGRect(x: min(max(corner.x, edge), right), y: min(max(corner.y, edge), bottom),
                               width: size.width, height: size.height)
            var cost = frame.gap(to: target)
            if item.isBeside, frame.minX >= target.maxX {
                cost += abs(frame.midY - target.midY) * 0.3
            } else {
                // Below is the natural place, then beside, then above.
                cost += abs(frame.minX - target.minX) * 0.1 + (item.isBeside ? 40 : 0)
                if frame.maxY <= target.minY { cost += 12 } else if frame.minY < target.maxY { cost += 6 }
            }
            guard cost < lowest else { continue }
            // Beside another line, the chip would seem to belong to that one, unless it nearly touches its own.
            let own = sharedHeight(frame, target)
            if frame.gap(to: target) > gap + 4, others.contains(where: { sharedHeight(frame, $0) > own && frame.gap(to: $0) < 160 }) { cost += 60 }
            cost += CGFloat(taken.count(in: frame.insetBy(dx: -3, dy: -3))) * 1000
            if cost < lowest { (best, lowest) = (frame, cost) }
        }
        return best
    }

    private static func sharedHeight(_ a: CGRect, _ b: CGRect) -> CGFloat { max(0, min(a.maxY, b.maxY) - max(a.minY, b.minY)) }
}

/// A grid of taken cells with running sums, so that any rectangle is counted in constant time.
private struct Occupancy {
    private let cell: CGFloat
    private let columns: Int
    private let rows: Int
    private var taken: [Bool]
    private var sums: [Int32]

    init(page: CGSize, cell: CGFloat) {
        self.cell = cell
        columns = Int((page.width / cell).rounded(.up))
        rows = Int((page.height / cell).rounded(.up))
        taken = Array(repeating: false, count: columns * rows)
        sums = Array(repeating: 0, count: (columns + 1) * (rows + 1))
    }

    private func column(_ x: CGFloat) -> Int { min(max(Int((x / cell).rounded(.down)), 0), columns - 1) }
    private func row(_ y: CGFloat) -> Int { min(max(Int((y / cell).rounded(.down)), 0), rows - 1) }

    mutating func mark(_ rect: CGRect) {
        for r in row(rect.minY)...row(rect.maxY) {
            for c in column(rect.minX)...column(rect.maxX) { taken[r * columns + c] = true }
        }
    }

    mutating func mark(_ stroke: RawStroke) {
        for (i, point) in stroke.points.enumerated() {
            let from = stroke.points[max(i - 1, 0)]
            let steps = max(1, Int(hypot(point.x - from.x, point.y - from.y) / Double(cell / 2)))
            for step in 1...steps {
                let t = Double(step) / Double(steps)
                taken[row(from.y + (point.y - from.y) * t) * columns + column(from.x + (point.x - from.x) * t)] = true
            }
        }
    }

    mutating func update() {
        for r in 0..<rows {
            var line: Int32 = 0
            for c in 0..<columns {
                line += taken[r * columns + c] ? 1 : 0
                sums[(r + 1) * (columns + 1) + c + 1] = sums[r * (columns + 1) + c + 1] + line
            }
        }
    }

    func count(in rect: CGRect) -> Int {
        let left = column(rect.minX), right = column(rect.maxX) + 1
        let top = row(rect.minY) * (columns + 1), bottom = (row(rect.maxY) + 1) * (columns + 1)
        return Int(sums[bottom + right] - sums[top + right] - sums[bottom + left] + sums[top + left])
    }
}
