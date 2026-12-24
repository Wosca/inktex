import Foundation

/// Turns link scores into groups of strokes. A port of `ml/v4/coordinator/grouping.py`.
enum Grouping {
    /// Merges the two clusters with the highest mean link probability until none is above `threshold`, so one
    /// confident wrong link cannot join two equations whose other links disagree.
    /// - Parameter links: `[E, 2]` stroke pairs.
    /// - Returns: A cluster id per stroke. Which stroke names a cluster depends on the merge order; see `numbered`.
    static func averageLinkage(count: Int, links: [Int64], probabilities: [Double], threshold: Double) -> [Int] {
        struct Edge { var sum: Double; var count: Int }
        var edges = [[Int: Edge]](repeating: [:], count: count)
        for (e, probability) in probabilities.enumerated() {
            let i = Int(links[e * 2]), j = Int(links[e * 2 + 1])
            edges[i][j] = Edge(sum: probability, count: 1)
            edges[j][i] = Edge(sum: probability, count: 1)
        }

        var alive = [Bool](repeating: true, count: count)
        var version = [Int](repeating: 0, count: count)
        var parent = Array(0..<count)
        var heap = MergeHeap()
        for i in 0..<count {
            for (j, edge) in edges[i] where i < j && edge.sum > threshold {
                heap.push(Merge(score: edge.sum, first: i, second: j, firstVersion: 0, secondVersion: 0))
            }
        }

        while let best = heap.pop() {
            var i = best.first, j = best.second
            // A cluster that changed since this entry was pushed has newer entries.
            guard alive[i], alive[j], version[i] == best.firstVersion, version[j] == best.secondVersion else { continue }
            if edges[i].count < edges[j].count { swap(&i, &j) }
            alive[j] = false
            parent[j] = i
            version[i] += 1
            edges[i][j] = nil
            for (k, edge) in edges[j] where k != i {
                var merged = edges[i][k] ?? Edge(sum: 0, count: 0)
                merged.sum += edge.sum
                merged.count += edge.count
                edges[i][k] = merged
                edges[k][j] = nil
                edges[k][i] = merged
            }
            for (k, edge) in edges[i] {
                let mean = edge.sum / Double(edge.count)
                guard mean > threshold else { continue }
                let a = min(i, k), b = max(i, k)
                heap.push(Merge(score: mean, first: a, second: b, firstVersion: version[a], secondVersion: version[b]))
            }
        }

        return (0..<count).map { stroke in
            var root = stroke
            while parent[root] != root { root = parent[root] }
            return root
        }
    }

    /// Renumbers groups 0, 1, 2… by their first stroke in writing order.
    static func numbered(_ groups: [Int]) -> [Int] {
        var numbers: [Int: Int] = [:]
        return groups.map { group in
            if let number = numbers[group] { return number }
            numbers[group] = numbers.count
            return numbers.count - 1
        }
    }

    /// One class per group: the highest summed log-probability over its strokes.
    /// - Parameters:
    ///   - groups: Numbered groups, one per stroke.
    ///   - logits: `[S, classCount]`.
    static func classes(groups: [Int], logits: [Float], classCount: Int) -> [Int] {
        var sums = [[Float]](repeating: [Float](repeating: 0, count: classCount), count: (groups.max() ?? -1) + 1)
        for (stroke, group) in groups.enumerated() {
            let row = logits[stroke * classCount..<(stroke + 1) * classCount]
            let top = row.max() ?? 0
            let logSum = top + logf(row.reduce(0) { $0 + expf($1 - top) })
            for (c, value) in row.enumerated() { sums[group][c] += value - logSum }
        }
        return sums.map { row in row.indices.reduce(0) { row[$1] > row[$0] ? $1 : $0 } }
    }
}

private struct Merge {
    let score: Double
    let first, second, firstVersion, secondVersion: Int

    /// Highest score first; ties go to the lower stroke numbers, as in Python's tuple order.
    func comes(before other: Merge) -> Bool {
        if score != other.score { return score > other.score }
        return (first, second, firstVersion, secondVersion)
            < (other.first, other.second, other.firstVersion, other.secondVersion)
    }
}

private struct MergeHeap {
    private var items: [Merge] = []

    mutating func push(_ item: Merge) {
        items.append(item)
        var child = items.count - 1
        while child > 0, items[child].comes(before: items[(child - 1) / 2]) {
            items.swapAt(child, (child - 1) / 2)
            child = (child - 1) / 2
        }
    }

    mutating func pop() -> Merge? {
        guard let top = items.first else { return nil }
        let last = items.removeLast()
        guard !items.isEmpty else { return top }
        items[0] = last
        var parent = 0
        while true {
            var next = parent
            for child in [parent * 2 + 1, parent * 2 + 2] where child < items.count && items[child].comes(before: items[next]) {
                next = child
            }
            guard next != parent else { return top }
            items.swapAt(parent, next)
            parent = next
        }
    }
}
