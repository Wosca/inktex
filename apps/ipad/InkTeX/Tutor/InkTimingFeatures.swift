import Foundation

/// Swift port of `inkforge.timing` feature extraction and sampling. The ONNX timing graph predicts a
/// log-normal step time for every resampled point; this file builds its inputs and turns its outputs
/// into per-point timestamps on the caller's original points.
enum InkTiming {
    static let spacing = 0.12
    static let maxPoints = 512
    static let nFeatures = 22
    static let drawRangeMs = (0.5, 400.0)
    static let liftRangeMs = (8.0, 3000.0)
    static let kindFirst: Int64 = 0, kindDraw: Int64 = 1, kindLift: Int64 = 2

    struct Window {
        var feats: [Float]   // [count * 22]
        var kinds: [Int64]   // [count]
        var count: Int { kinds.count }
    }

    struct Prepared {
        var windows: [Window]
        /// Input strokes scaled to glyph units (non-empty strokes only, input order).
        var normalized: [TStroke]
        var resampledCounts: [Int]
        /// Which input stroke each normalized stroke came from.
        var sourceIndex: [Int]
        var inputCount: Int
    }

    /// `point_features` for already-resampled strokes.
    static func pointFeatures(_ strokes: [TStroke]) -> (feats: [Float], kinds: [Int64]) {
        let nTotal = strokes.reduce(0) { $0 + $1.count }
        var feats = [Float](repeating: 0, count: nTotal * nFeatures)
        var kinds = [Int64](repeating: kindDraw, count: nTotal)
        let nStrokes = strokes.count
        var pos = 0
        var prevEnd: TPoint? = nil
        for (k, s) in strokes.enumerated() {
            let n = s.count
            guard n > 0 else { continue }
            var dPrev = [TPoint](repeating: TPoint(0, 0), count: n)
            var dNext = [TPoint](repeating: TPoint(0, 0), count: n)
            if n > 1 {
                for i in 1..<n { dPrev[i] = s[i] - s[i - 1]; dNext[i - 1] = s[i] - s[i - 1] }
            }
            func unit(_ v: TPoint) -> TPoint { let l = max(v.length, 1e-9); return TPoint(v.x / l, v.y / l) }
            var arc = [Double](repeating: 0, count: n)
            var acc = 0.0
            for i in 0..<n { acc += dPrev[i].length; arc[i] = acc }
            let length = arc[n - 1]
            let b = InkGeometry.bbox(s)
            for i in 0..<n {
                let up = unit(dPrev[i]), un = unit(dNext[i])
                let o = (pos + i) * nFeatures
                feats[o + 0] = Float(dPrev[i].x / spacing)
                feats[o + 1] = Float(dPrev[i].y / spacing)
                feats[o + 2] = Float(dNext[i].x / spacing)
                feats[o + 3] = Float(dNext[i].y / spacing)
                feats[o + 4] = Float(up.x * un.x + up.y * un.y)
                feats[o + 5] = Float(up.x * un.y - up.y * un.x)
                feats[o + 8] = Float(log1p(length))
                feats[o + 9] = Float(arc[i] / max(length, 1e-6))
                feats[o + 10] = Float(log1p(Double(n)))
                feats[o + 11] = Float(log1p(b.width))
                feats[o + 12] = Float(log1p(b.height))
                feats[o + 13] = Float(s[i].x / 10.0)
                feats[o + 14] = Float(s[i].y / 5.0)
                feats[o + 15] = Float(Double(k) / Double(max(nStrokes - 1, 1)))
                feats[o + 16] = Float(Double(pos + i) / Double(max(nTotal - 1, 1)))
                feats[o + 17] = n == 1 ? 1 : 0
                feats[o + 21] = Float(log1p(Double(nStrokes)))
            }
            feats[pos * nFeatures + 6] = 1
            feats[(pos + n - 1) * nFeatures + 7] = 1
            if let pe = prevEnd {
                let jump = s[0] - pe
                feats[pos * nFeatures + 18] = Float(jump.x)
                feats[pos * nFeatures + 19] = Float(jump.y)
                feats[pos * nFeatures + 20] = Float(log1p(jump.length))
                kinds[pos] = kindLift
            } else {
                kinds[pos] = kindFirst
            }
            prevEnd = s[n - 1]
            pos += n
        }
        return (feats, kinds)
    }

    /// `stroke_windows`: consecutive strokes grouped into windows of at most `maxPoints` points.
    static func strokeWindows(_ lengths: [Int]) -> [(Int, Int)] {
        var windows: [(Int, Int)] = []
        var start = 0, count = 0
        for (i, n) in lengths.enumerated() {
            if count > 0 && count + n > maxPoints {
                windows.append((start, i))
                start = i
                count = 0
            }
            count += n
        }
        windows.append((start, lengths.count))
        return windows
    }

    static func prepare(_ strokes: [TStroke], glyphHeight: Double? = nil) -> Prepared? {
        let nonEmpty = strokes.enumerated().filter { !$0.element.isEmpty }
        guard let first = nonEmpty.first?.element.first else { return nil }
        var h = glyphHeight ?? InkGeometry.glyphScale(nonEmpty.map(\.element))
        if !h.isFinite || h <= 1e-9 { h = 1.0 }
        let normalized = nonEmpty.map { $0.element.map { TPoint(($0.x - first.x) / h, ($0.y - first.y) / h) } }
        // long strokes are cut so a single stroke never exceeds one model window
        let rs = normalized.map { Array(InkGeometry.resample(InkGeometry.dedupe($0, eps: 1e-3), spacing: spacing).prefix(maxPoints)) }
        var windows: [Window] = []
        for (a, b) in strokeWindows(rs.map(\.count)) {
            let win = Array(rs[a..<b])
            let origin = win[0][0]
            var (f, k) = pointFeatures(win.map { $0.map { $0 - origin } })
            if a > 0 {
                let jump = win[0][0] - rs[a - 1][rs[a - 1].count - 1]
                k[0] = kindLift
                f[18] = Float(jump.x)
                f[19] = Float(jump.y)
                f[20] = Float(log1p(jump.length))
            }
            windows.append(Window(feats: f, kinds: k))
        }
        return Prepared(windows: windows, normalized: normalized, resampledCounts: rs.map(\.count),
                        sourceIndex: nonEmpty.map(\.offset), inputCount: strokes.count)
    }

    /// AR(1) noise with lag-1 correlation `rho` (`_smooth_noise`).
    static func smoothNoise(_ n: Int, _ rng: inout TutorRNG, rho: Double = 0.5) -> [Double] {
        var out = [Double](repeating: 0, count: n)
        var acc = 0.0
        let scale = (1 - rho * rho).squareRoot()
        for i in 0..<n {
            acc = rho * acc + scale * rng.normal()
            out[i] = acc
        }
        return out
    }

    /// Timestamps (ms, from 0) for every point of every input stroke (empty strokes get no times).
    /// `mu` / `logSigma` are the concatenated graph outputs of all windows, in order.
    static func times(_ prep: Prepared, mu: [Float], logSigma: [Float], rng: inout TutorRNG,
                      speed: Double? = 1.0, noise: Double = 0.85, writerSpread: Double = 0.22) -> [[Double]] {
        let kinds = prep.windows.flatMap(\.kinds)
        let n = kinds.count
        let offset = speed.map { -log($0) } ?? rng.normal() * writerSpread
        let z = smoothNoise(n, &rng)
        var t = [Double](repeating: 0, count: n)
        var acc = 0.0
        for i in 0..<n {
            let m = i < mu.count ? Double(mu[i]) : 2.3
            let sg = i < logSigma.count ? exp(Double(logSigma[i])) : 0.6
            var dt = exp(m + offset + noise * sg * z[i])
            switch kinds[i] {
            case kindFirst: dt = 0
            case kindLift: dt = min(max(dt, liftRangeMs.0), liftRangeMs.1)
            default: dt = min(max(dt, drawRangeMs.0), drawRangeMs.1)
            }
            acc += dt
            t[i] = acc
        }
        var out = [[Double]](repeating: [], count: prep.inputCount)
        var pos = 0
        for (j, s) in prep.normalized.enumerated() {
            let m = prep.resampledCounts[j]
            let tr = Array(t[pos..<min(pos + m, n)])
            pos += m
            guard let t0 = tr.first else { out[prep.sourceIndex[j]] = s.map { _ in 0 }; continue }
            if m == 1 || s.count == 1 {
                out[prep.sourceIndex[j]] = s.map { _ in t0 }
                continue
            }
            let cum = InkGeometry.arcLengths(s)
            var targets = (0..<(tr.count - 1)).map { Double($0) * spacing }
            targets.append(max(cum[cum.count - 1], targets.last ?? 0))
            out[prep.sourceIndex[j]] = cum.map { TutorMath.interp($0, targets, tr) }
        }
        return out
    }

    /// Pen timing when the graph is unavailable: about five glyph heights per second, slower through turns.
    static func heuristicTimes(_ strokes: [TStroke], glyphHeight: Double? = nil, curvatureWeight: Double = 0.35) -> [[Double]] {
        let h = max(glyphHeight ?? InkGeometry.glyphScale(strokes), 1e-6)
        var tNow = 0.0
        var prev: TPoint? = nil
        return strokes.map { s in
            guard !s.isEmpty else { return [] }
            if let p = prev { tNow += 80 + 60 * min((s[0] - p).length / h, 4) }
            let segments = s.indices.dropFirst().map { s[$0] - s[$0 - 1] }
            let lengths = segments.map(\.length)
            var turns = [Double](repeating: 0, count: s.count)
            for i in segments.indices.dropFirst() {
                let a = segments[i - 1], b = segments[i]
                let dot = (a.x * b.x + a.y * b.y) / max(lengths[i - 1] * lengths[i], 1e-9)
                turns[i] = 1 - TutorMath.clamp(dot, -1, 1)
            }
            var times = [tNow]
            for i in segments.indices {
                tNow += lengths[i] / h * 200 * (1 + curvatureWeight * (turns[i] + turns[i + 1]))
                times.append(tNow)
            }
            prev = s[s.count - 1]
            return times
        }
    }
}
