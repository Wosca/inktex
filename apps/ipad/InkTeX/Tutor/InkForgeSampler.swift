import Foundation

/// Small deterministic RNG (xoshiro256**) so a given seed always writes the same ink.
struct TutorRNG: RandomNumberGenerator {
    private var s: (UInt64, UInt64, UInt64, UInt64)

    init(seed: UInt64) {
        var x = seed &+ 0x9E37_79B9_7F4A_7C15
        func splitmix(_ x: inout UInt64) -> UInt64 {
            x = x &+ 0x9E37_79B9_7F4A_7C15
            var z = x
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
        s = (splitmix(&x), splitmix(&x), splitmix(&x), splitmix(&x))
    }

    mutating func next() -> UInt64 {
        func rotl(_ x: UInt64, _ k: UInt64) -> UInt64 { (x << k) | (x >> (64 - k)) }
        let result = rotl(s.1 &* 5, 7) &* 9
        let t = s.1 << 17
        s.2 ^= s.0
        s.3 ^= s.1
        s.1 ^= s.2
        s.0 ^= s.3
        s.2 ^= t
        s.3 = rotl(s.3, 45)
        return result
    }

    /// Uniform in [0, 1).
    mutating func uniform() -> Double { Double(next() >> 11) * (1.0 / 9_007_199_254_740_992.0) }

    /// Standard normal (Box-Muller).
    mutating func normal() -> Double {
        var u = uniform()
        while u <= 1e-300 { u = uniform() }
        return (-2.0 * log(u)).squareRoot() * cos(2.0 * Double.pi * uniform())
    }
}

struct InkForgeSamplingConfig {
    var temperature: Double = 0.24
    var cfgScale: Double = 1.5
    var penTemperature: Double = 1.0
    var jumpTempScale: Double = 0.55
    var minP: Double = 0.03
    var mdnComponents: Int = 20
    var sigmaMin: Double = 0.008
    var coordClip: Double = 18.0
    var absXClip: Double = 36.0
    var absYClip: Double = 16.0
    var minSteps: Int = 1
}

/// The sampling half of `InkForgeV3Model.generate_batch`: turns each step's guided MDN head output into a pen
/// action, keeps the per-row pen state, and assembles finished strokes exactly like the PyTorch reference.
struct InkForgeRollout {
    let cfg: InkForgeSamplingConfig
    let rows: Int
    private(set) var xs: [[Double]]
    private(set) var ys: [[Double]]
    private(set) var pens: [[Int]]
    private(set) var done: [Bool]
    private(set) var lift: [Bool]
    private(set) var steps: [Int]
    private var x: [Double]
    private var y: [Double]
    /// Next decoder input per row: [dx, dy, abs_x, abs_y, pen_down, pen_lift, is_bos].
    private(set) var features: [[Float]]

    init(rows: Int, cfg: InkForgeSamplingConfig) {
        self.cfg = cfg
        self.rows = rows
        xs = Array(repeating: [], count: rows)
        ys = Array(repeating: [], count: rows)
        pens = Array(repeating: [], count: rows)
        done = Array(repeating: false, count: rows)
        lift = Array(repeating: false, count: rows)
        steps = Array(repeating: 0, count: rows)
        x = Array(repeating: 0, count: rows)
        y = Array(repeating: 0, count: rows)
        features = Array(repeating: [0, 0, 0, 0, 0, 0, 1], count: rows)
    }

    var allDone: Bool { !done.contains(false) }

    private static func softplus(_ v: Double) -> Double { v > 20 ? v : log1p(exp(v)) }

    /// `_sample_categorical`: inverse-CDF draw from unnormalised probabilities.
    private static func sampleCategorical(_ probs: [Double], _ rng: inout TutorRNG) -> Int {
        var cdf = probs
        for i in 1..<max(1, cdf.count) { cdf[i] += cdf[i - 1] }
        let draw = rng.uniform() * (cdf.last ?? 0)
        var count = 0
        for c in cdf where c <= draw { count += 1 }
        return min(count, probs.count - 1)
    }

    private static func softmax(_ logits: [Double]) -> [Double] {
        let m = logits.max() ?? 0
        guard m.isFinite else { return logits.map { _ in 1.0 / Double(logits.count) } }
        let e = logits.map { $0 == -.infinity ? 0 : exp($0 - m) }
        let s = e.reduce(0, +)
        return e.map { $0 / s }
    }

    /// Advance every row by one step. `geom` is row-major [rows, 6 * M + 3] (raw MDN head output).
    mutating func step(geom: UnsafeBufferPointer<Float>, stepIndex: Int, rng: inout TutorRNG) {
        let M = cfg.mdnComponents
        let width = 6 * M + 3
        for r in 0..<rows {
            let g = r * width
            // pen state (EOS only right after a pen lift, never before min_steps)
            var penLogits = (0..<3).map { Double(geom[g + 6 * M + $0]) / cfg.penTemperature }
            if !lift[r] || stepIndex < cfg.minSteps { penLogits[2] = -.infinity }
            var pen = Self.sampleCategorical(Self.softmax(penLogits), &rng)
            if done[r] { pen = 2 }

            // mixture component with temperature + min-p truncation
            let coordTemp = lift[r] ? cfg.temperature * cfg.jumpTempScale : cfg.temperature
            let tDiv = max(coordTemp, 0.05)
            var piLogits = (0..<M).map { Double(geom[g + $0]) / tDiv }
            if cfg.minP > 0 {
                let cut = (piLogits.max() ?? 0) + log(cfg.minP)
                piLogits = piLogits.map { $0 < cut ? -.infinity : $0 }
            }
            let comp = Self.sampleCategorical(Self.softmax(piLogits), &rng)
            let mx = Double(geom[g + M + comp]), my = Double(geom[g + 2 * M + comp])
            let sx = min(max(Self.softplus(Double(geom[g + 3 * M + comp])), cfg.sigmaMin), 10.0)
            let sy = min(max(Self.softplus(Double(geom[g + 4 * M + comp])), cfg.sigmaMin), 10.0)
            let rho = 0.95 * tanh(Double(geom[g + 5 * M + comp]))
            let e1 = rng.normal(), e2 = rng.normal()
            let st = coordTemp.squareRoot()
            var dx = mx + sx * st * e1
            var dy = my + sy * st * (rho * e1 + (1 - rho * rho).squareRoot() * e2)
            dx = min(max(dx, -cfg.coordClip), cfg.coordClip)
            dy = min(max(dy, -cfg.coordClip), cfg.coordClip)
            if pen == 2 { dx = 0; dy = 0 }
            x[r] += dx
            y[r] += dy
            if !done[r] {
                xs[r].append(x[r])
                ys[r].append(y[r])
                pens[r].append(pen)
                steps[r] += 1
            }
            if pen == 2 { done[r] = true }
            lift[r] = pen == 1
            features[r] = [Float(dx), Float(dy),
                           Float(min(max(x[r], -cfg.absXClip), cfg.absXClip)),
                           Float(min(max(y[r], -cfg.absYClip), cfg.absYClip)),
                           pen == 0 ? 1 : 0, pen == 1 ? 1 : 0, 0]
        }
    }

    /// Strokes for one row in glyph units (x right, y down), split at pen lifts like the reference.
    func strokes(row r: Int) -> [TStroke] {
        let count = steps[r]
        let nPoints = count - (done[r] ? 1 : 0)
        var path: TStroke = [TPoint(0, 0)]
        for i in 0..<max(0, nPoints) { path.append(TPoint(xs[r][i], ys[r][i])) }
        var boundaries: [Int] = []
        for i in 0..<max(0, nPoints) where pens[r][i] == 1 { boundaries.append(i + 2) }
        if let last = boundaries.last, last == path.count { boundaries.removeLast() }
        var out: [TStroke] = []
        var start = 0
        for b in boundaries {
            out.append(Array(path[start..<min(b, path.count)]))
            start = min(b, path.count)
        }
        out.append(Array(path[start...]))
        return out.filter { !$0.isEmpty }
    }

    func finished(row r: Int) -> Bool { done[r] }
}
