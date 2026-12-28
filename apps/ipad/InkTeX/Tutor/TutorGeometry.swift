import Foundation

// Plain-Foundation geometry shared by the tutor (line segmentation, layout, timing features).
// Mirrors the NumPy reference implementation the web demo used, including NumPy's median/percentile/interp
// semantics, so the same ink lays out the same way on the iPad.

public struct TPoint: Equatable, Sendable {
    public var x: Double
    public var y: Double
    public init(_ x: Double, _ y: Double) { self.x = x; self.y = y }

    static func + (a: TPoint, b: TPoint) -> TPoint { TPoint(a.x + b.x, a.y + b.y) }
    static func - (a: TPoint, b: TPoint) -> TPoint { TPoint(a.x - b.x, a.y - b.y) }
    static func * (a: TPoint, k: Double) -> TPoint { TPoint(a.x * k, a.y * k) }
    var length: Double { (x * x + y * y).squareRoot() }
}

public typealias TStroke = [TPoint]

public struct TBox: Equatable, Sendable {
    public var x0: Double, y0: Double, x1: Double, y1: Double
    public var width: Double { x1 - x0 }
    public var height: Double { y1 - y0 }
    public var midX: Double { 0.5 * (x0 + x1) }
    public var midY: Double { 0.5 * (y0 + y1) }
}

enum TutorMath {
    /// NumPy `median` (mean of the two middle values for even counts).
    static func median(_ values: [Double]) -> Double {
        guard !values.isEmpty else { return .nan }
        let s = values.sorted()
        let n = s.count
        return n % 2 == 1 ? s[n / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2])
    }

    /// NumPy `percentile` with the default linear interpolation; `q` in 0...100.
    static func percentile(_ values: [Double], _ q: Double) -> Double {
        guard !values.isEmpty else { return .nan }
        let s = values.sorted()
        let pos = (q / 100.0) * Double(s.count - 1)
        let lo = Int(pos.rounded(.down))
        let hi = min(lo + 1, s.count - 1)
        let frac = pos - Double(lo)
        return s[lo] + (s[hi] - s[lo]) * frac
    }

    /// NumPy `interp` for increasing `xp` (clamps outside the range).
    static func interp(_ x: Double, _ xp: [Double], _ fp: [Double]) -> Double {
        guard let first = xp.first, let last = xp.last else { return .nan }
        if x <= first { return fp[0] }
        if x >= last { return fp[fp.count - 1] }
        var lo = 0
        var hi = xp.count - 1
        while hi - lo > 1 {
            let mid = (lo + hi) / 2
            if xp[mid] <= x { lo = mid } else { hi = mid }
        }
        let span = xp[hi] - xp[lo]
        if span <= 0 { return fp[hi] }
        return fp[lo] + (fp[hi] - fp[lo]) * (x - xp[lo]) / span
    }

    static func clamp(_ v: Double, _ lo: Double, _ hi: Double) -> Double { min(max(v, lo), hi) }
}

enum InkGeometry {
    static func bbox(_ s: TStroke) -> TBox {
        var b = TBox(x0: .infinity, y0: .infinity, x1: -.infinity, y1: -.infinity)
        for p in s {
            b.x0 = min(b.x0, p.x); b.y0 = min(b.y0, p.y)
            b.x1 = max(b.x1, p.x); b.y1 = max(b.y1, p.y)
        }
        return b
    }

    static func bbox(_ strokes: [TStroke]) -> TBox {
        var b = TBox(x0: .infinity, y0: .infinity, x1: -.infinity, y1: -.infinity)
        for s in strokes where !s.isEmpty {
            let o = bbox(s)
            b.x0 = min(b.x0, o.x0); b.y0 = min(b.y0, o.y0)
            b.x1 = max(b.x1, o.x1); b.y1 = max(b.y1, o.y1)
        }
        return b
    }

    /// `v2.ink_preprocess.estimate_glyph_scale`: median of per-stroke max(height, 0.5 * width), clamped.
    static func glyphScale(_ strokes: [TStroke]) -> Double {
        let nonEmpty = strokes.filter { !$0.isEmpty }
        guard !nonEmpty.isEmpty else { return 1.0 }
        let all = bbox(nonEmpty)
        let exprH = all.height, exprW = all.width
        let exprMax = max(exprH, exprW, 1e-6)
        var sizes: [Double] = []
        for s in nonEmpty {
            let b = bbox(s)
            let v = max(b.height, 0.5 * b.width)
            if v > 1e-6 * exprMax { sizes.append(v) }
        }
        guard !sizes.isEmpty else { return exprMax }
        let h = TutorMath.median(sizes)
        let lo = exprH > 1e-6 ? 0.08 * exprH : 1e-6
        let hi = max(exprH, exprMax * 0.5, 1e-6)
        return TutorMath.clamp(h, max(lo, 1e-6), max(hi, lo, 1e-6))
    }

    static func isHorizontal(_ s: TStroke) -> Bool {
        guard s.count >= 2 else { return false }
        let b = bbox(s)
        return b.width > 1e-6 && b.height < 0.38 * b.width
    }

    /// Cumulative arc length, starting at 0.
    static func arcLengths(_ s: TStroke) -> [Double] {
        var cum = [Double](repeating: 0, count: s.count)
        if s.count > 1 {
            for i in 1..<s.count { cum[i] = cum[i - 1] + (s[i] - s[i - 1]).length }
        }
        return cum
    }

    /// `inkforge.composer.smooth_strokes_catmull_rom` for one stroke.
    static func catmullRom(_ s: TStroke, subdivisions: Int) -> TStroke {
        let n = s.count
        guard n > 2, subdivisions > 1 else { return s }
        var out: TStroke = [s[0]]
        out.reserveCapacity(1 + (n - 1) * subdivisions)
        for i in 0..<(n - 1) {
            let p0 = s[max(0, i - 1)], p1 = s[i], p2 = s[i + 1], p3 = s[min(n - 1, i + 2)]
            for k in 1...subdivisions {
                let t = Double(k) / Double(subdivisions)
                let t2 = t * t, t3 = t2 * t
                func c(_ a: Double, _ b: Double, _ cc: Double, _ d: Double) -> Double {
                    0.5 * ((2 * b) + (-a + cc) * t + (2 * a - 5 * b + 4 * cc - d) * t2 + (-a + 3 * b - 3 * cc + d) * t3)
                }
                out.append(TPoint(c(p0.x, p1.x, p2.x, p3.x), c(p0.y, p1.y, p2.y, p3.y)))
            }
        }
        return out
    }

    /// `_dedupe_stroke`: drop interior points closer than `eps` to the last kept point.
    static func dedupe(_ s: TStroke, eps: Double) -> TStroke {
        guard s.count > 2 else { return s }
        var keep: TStroke = [s[0]]
        for i in 1..<(s.count - 1) where (s[i] - keep[keep.count - 1]).length >= eps {
            keep.append(s[i])
        }
        keep.append(s[s.count - 1])
        return keep
    }

    /// `_resample_stroke`: deterministic arc-length resampling every `spacing` units.
    static func resample(_ s: TStroke, spacing: Double) -> TStroke {
        guard s.count > 1, spacing > 0 else { return s }
        let cum = arcLengths(s)
        let total = cum[cum.count - 1]
        if total <= 1e-9 { return [s[0]] }
        let steps = Int((total / spacing).rounded(.down))
        var targets: [Double]
        if steps <= 0 {
            targets = [0, total]
        } else {
            targets = (0...steps).map { Double($0) * spacing }
            if total - targets[targets.count - 1] > 1e-6 * max(1.0, total) {
                targets.append(total)
            } else {
                targets[targets.count - 1] = total
            }
        }
        let xs = s.map(\.x), ys = s.map(\.y)
        return targets.map { TPoint(TutorMath.interp($0, cum, xs), TutorMath.interp($0, cum, ys)) }
    }
}
