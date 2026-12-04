import Foundation

/// Splits a page of ink into math lines (top to bottom) so each line can be recognised on its own.
/// Fraction numerator / bar / denominator, scripts, dots, '=' and '-' stay with their line.
enum LineSegmenter {
    private final class UnionFind {
        var parent: [Int]
        init(_ n: Int) { parent = Array(0..<n) }
        func find(_ a: Int) -> Int {
            var a = a
            while parent[a] != a {
                parent[a] = parent[parent[a]]
                a = parent[a]
            }
            return a
        }
        func union(_ a: Int, _ b: Int) {
            let ra = find(a), rb = find(b)
            if ra != rb { parent[max(ra, rb)] = min(ra, rb) }
        }
    }

    /// Returns stroke-index groups, one per line, sorted top to bottom; indices inside a group are ascending.
    static func segment(_ strokes: [TStroke]) -> [[Int]] {
        let n = strokes.count
        guard n > 0 else { return [] }
        let h = InkGeometry.glyphScale(strokes)
        let bb = strokes.map { InkGeometry.bbox($0) }
        let hts = bb.map(\.height), wds = bb.map(\.width)
        let horiz = strokes.map { InkGeometry.isHorizontal($0) }
        let major = (0..<n).map { hts[$0] >= 0.42 * h && !horiz[$0] }
        let uf = UnionFind(n)

        func vOverlap(_ i: Int, _ j: Int) -> Double { min(bb[i].y1, bb[j].y1) - max(bb[i].y0, bb[j].y0) }

        // 1) major glyph strokes sharing a text row
        let idx = (0..<n).filter { major[$0] }
        for a in 0..<idx.count {
            for b in (a + 1)..<max(a + 1, idx.count) {
                let i = idx[a], j = idx[b]
                if vOverlap(i, j) >= 0.40 * min(hts[i], hts[j]) { uf.union(i, j) }
            }
        }

        // 2) fraction bars: wide horizontals with ink directly above AND below
        var bars: Set<Int> = []
        for i in 0..<n where horiz[i] && wds[i] >= 0.9 * h {
            let y = bb[i].midY
            let x0 = bb[i].x0 - 0.15 * wds[i], x1 = bb[i].x1 + 0.15 * wds[i]
            var above: [Int] = [], below: [Int] = []
            for j in 0..<n where j != i {
                let cx = bb[j].midX
                guard x0 <= cx && cx <= x1 else { continue }
                if y - 1.1 * h <= bb[j].y1 && bb[j].y1 <= y + 0.15 * h && bb[j].y0 < y { above.append(j) }
                if y - 0.15 * h <= bb[j].y0 && bb[j].y0 <= y + 1.1 * h && bb[j].y1 > y { below.append(j) }
            }
            if !above.isEmpty && !below.isEmpty {
                bars.insert(i)
                for j in above + below { uf.union(i, j) }
            }
        }

        // 3) merge clusters whose vertical ranges overlap strongly (e.g. '= 2y' beside a fraction)
        let core = (0..<n).filter { major[$0] || bars.contains($0) }
        let coreSet = Set(core)
        func clusters() -> [(key: Int, members: [Int])] {
            var order: [Int] = []
            var map: [Int: [Int]] = [:]
            for i in core {
                let r = uf.find(i)
                if map[r] == nil { order.append(r) }
                map[r, default: []].append(i)
            }
            return order.map { ($0, map[$0]!) }
        }
        var changed = true
        while changed {
            changed = false
            let cl = clusters()
            let ranges = cl.map { c in (c.members.map { bb[$0].y0 }.min()!, c.members.map { bb[$0].y1 }.max()!) }
            outer: for a in 0..<cl.count {
                for b in (a + 1)..<max(a + 1, cl.count) {
                    let (ya0, ya1) = ranges[a], (yb0, yb1) = ranges[b]
                    let ov = min(ya1, yb1) - max(ya0, yb0)
                    if ov >= 0.5 * min(ya1 - ya0, yb1 - yb0) {
                        uf.union(cl[a].key, cl[b].key)
                        changed = true
                        break outer
                    }
                }
            }
        }

        // 3b) scripts written high (or low) only touch their base line vertically: a short cluster that starts well
        //     right of a line's start and sits within ~0.3 glyphs of it belongs to that line. A new line starts near
        //     the left margin instead, so it stays separate.
        changed = true
        while changed {
            changed = false
            let cl = clusters()
            let boxes = cl.map { c in
                TBox(x0: c.members.map { bb[$0].x0 }.min()!, y0: c.members.map { bb[$0].y0 }.min()!,
                     x1: c.members.map { bb[$0].x1 }.max()!, y1: c.members.map { bb[$0].y1 }.max()!)
            }
            outer: for a in 0..<cl.count {
                for b in 0..<cl.count where a != b {
                    let small = boxes[a], big = boxes[b]
                    guard small.height <= 1.6 * h, small.height <= big.height else { continue }
                    let gap = max(small.y0, big.y0) - min(small.y1, big.y1)
                    let inside = small.x0 > big.x0 + 1.0 * h && small.x0 < big.x1 + 1.5 * h
                    if gap <= 0.3 * h && inside {
                        uf.union(cl[a].key, cl[b].key)
                        changed = true
                        break outer
                    }
                }
            }
        }

        let cl = clusters()
        if cl.isEmpty { return [Array(0..<n)] }  // only dots / dashes: one line
        // 4) attach minor strokes (dots, '-', '=', small scripts) to the nearest line
        let lineBoxes = cl.map { c -> (key: Int, box: TBox) in
            (c.key, TBox(x0: c.members.map { bb[$0].x0 }.min()!, y0: c.members.map { bb[$0].y0 }.min()!,
                         x1: c.members.map { bb[$0].x1 }.max()!, y1: c.members.map { bb[$0].y1 }.max()!))
        }
        for i in 0..<n where !coreSet.contains(i) {
            let cy = bb[i].midY
            var best = lineBoxes[0].key
            var bestD = Double.infinity
            for (key, box) in lineBoxes {
                let dy = (box.y0 <= cy && cy <= box.y1) ? 0.0 : min(abs(cy - box.y0), abs(cy - box.y1))
                let gx = max(0.0, box.x0 - bb[i].x1, bb[i].x0 - box.x1)
                let d = dy + 0.15 * gx
                if d < bestD { best = key; bestD = d }
            }
            uf.union(best, i)
        }
        var groups: [Int: [Int]] = [:]
        for i in 0..<n { groups[uf.find(i), default: []].append(i) }
        let lines = groups.values.map { $0.sorted() }
        func centre(_ m: [Int]) -> Double { 0.5 * (m.map { bb[$0].y0 }.min()! + m.map { bb[$0].y1 }.max()!) }
        return lines.sorted { centre($0) < centre($1) }
    }

    /// x-extent (left, right) of the first '=' in a line, or nil.
    static func findEquals(_ strokes: [TStroke], glyph h: Double) -> (Double, Double)? {
        let hs = strokes.filter { InkGeometry.isHorizontal($0) && InkGeometry.bbox($0).width < 1.6 * h }
        var best: (Double, Double)? = nil
        for a in 0..<hs.count {
            for b in (a + 1)..<max(a + 1, hs.count) {
                let A = InkGeometry.bbox(hs[a]), B = InkGeometry.bbox(hs[b])
                let ov = min(A.x1, B.x1) - max(A.x0, B.x0)
                let ay = hs[a].reduce(0) { $0 + $1.y } / Double(hs[a].count)
                let by = hs[b].reduce(0) { $0 + $1.y } / Double(hs[b].count)
                let dy = abs(ay - by)
                if ov > 0.45 * min(A.width, B.width) && 0.08 * h < dy && dy < 0.75 * h {
                    let cand = (min(A.x0, B.x0), max(A.x1, B.x1))
                    if best == nil || cand.0 < best!.0 { best = cand }
                }
            }
        }
        return best
    }
}
