import Foundation

/// What the generation loop needs from an inference runtime (ONNX Runtime on the iPad).
protocol InkForgeStepBackend: AnyObject {
    /// Start a batch. `tokenRows` holds B conditioned rows then B unconditioned rows, all padded to one length.
    func begin(tokenRows: [[Int64]], style: [Float], maxSteps: Int) throws
    /// One decoder step for all 2B rows (`features` holds the B conditioned rows; they are fed to both halves).
    /// Returns the guided MDN head output, row-major [B, 6M + 3].
    func step(features: [[Float]], offset: Int, cfgScale: Float) throws -> [Float]
    func end()
}

struct GeneratedPiece: Sendable {
    var latex: String
    var strokes: [TStroke]       // glyph units
    var glyphScale: Double
    var finished: Bool
    var candidates: Int
    var steps: Int
}

/// Batched InkForge writing: every piece gets `candidates` rows, all pieces share one padded batch, and the
/// cleanest finished candidate per piece is kept (same geometric checks as the web demo).
final class InkForgeGenerator {
    let tokenizer: InkForgeTokenizer
    var sampling: InkForgeSamplingConfig
    let style: [Float]
    let backend: InkForgeStepBackend
    let maxStepsCap: Int

    init(tokenizer: InkForgeTokenizer, sampling: InkForgeSamplingConfig, style: [Float],
         backend: InkForgeStepBackend, maxStepsCap: Int = 480) {
        self.tokenizer = tokenizer
        self.sampling = sampling
        self.style = style
        self.backend = backend
        self.maxStepsCap = maxStepsCap
    }

    func generate(_ pieces: [String], candidates K: Int, seed: UInt64,
                  isCancelled: () -> Bool = { false }) throws -> [GeneratedPiece] {
        guard !pieces.isEmpty, K > 0 else { return [] }
        let enc = pieces.map { tokenizer.encode($0) }
        let L = enc.map(\.count).max()!
        var cond: [[Int64]] = []
        for e in enc {
            let row = e.map(Int64.init) + Array(repeating: Int64(tokenizer.padId), count: L - e.count)
            for _ in 0..<K { cond.append(row) }
        }
        var uncondRow = Array(repeating: Int64(tokenizer.padId), count: L)
        uncondRow[0] = Int64(tokenizer.bosId)
        if L > 1 { uncondRow[1] = Int64(tokenizer.eosId) }
        let B = cond.count
        let maxSteps = min(maxStepsCap, 80 + 28 * L)
        try backend.begin(tokenRows: cond + Array(repeating: uncondRow, count: B), style: style, maxSteps: maxSteps)
        defer { backend.end() }

        var rng = TutorRNG(seed: seed)
        var rollout = InkForgeRollout(rows: B, cfg: sampling)
        let need = (K + 1) / 2   // stop once every piece has at least half its candidates finished
        var stepsRun = 0
        for step in 0..<maxSteps {
            if isCancelled() { throw CancellationError() }
            let geom = try backend.step(features: rollout.features, offset: step, cfgScale: Float(sampling.cfgScale))
            geom.withUnsafeBufferPointer { rollout.step(geom: $0, stepIndex: step, rng: &rng) }
            stepsRun = step + 1
            if rollout.allDone { break }
            if step % 8 == 7 {
                let ok = (0..<pieces.count).allSatisfy { p in
                    (0..<K).filter { rollout.finished(row: p * K + $0) }.count >= need
                }
                if ok { break }
            }
        }

        return pieces.enumerated().map { (p, latex) in
            let rows = (0..<K).map { p * K + $0 }
            let best = Self.pick(latex: latex, candidates: rows.map { (rollout.strokes(row: $0), rollout.finished(row: $0)) })
            return GeneratedPiece(latex: latex, strokes: best.strokes, glyphScale: best.gs, finished: best.finished,
                                  candidates: K, steps: stepsRun)
        }
    }

    /// Candidate scoring from the demo's `_pick`, without the InkTeX read-back term.
    static func pick(latex: String, candidates: [([TStroke], Bool)]) -> (strokes: [TStroke], gs: Double, finished: Bool) {
        struct Info { var s: [TStroke]; var w: Double; var h: Double; var gs: Double; var fin: Bool; var n: Int }
        let infos: [Info] = candidates.compactMap { (strokes, fin) in
            let s = strokes.filter { !$0.isEmpty }
            guard !s.isEmpty else { return nil }
            let b = InkGeometry.bbox(s)
            return Info(s: s, w: b.width + 1e-6, h: b.height + 1e-6, gs: InkGeometry.glyphScale(s), fin: fin, n: s.count)
        }
        guard !infos.isEmpty else { return ([], 1, false) }
        let isWord = latex.hasPrefix("\\text")
        let medAspect = TutorMath.median(infos.map { $0.w / $0.h })
        let medN = TutorMath.median(infos.map { Double($0.n) })
        var best = infos[0]
        var bestScore = Double.infinity
        for x in infos {
            var score = (x.fin ? 0.0 : 10.0)
            score += 0.6 * abs(log((x.w / x.h) / medAspect))
            score += 0.10 * abs(Double(x.n) - medN)
            score += max(0, x.h / max(x.gs, 1e-6) - (isWord ? 2.6 : 3.4)) * 1.5
            if score < bestScore { best = x; bestScore = score }
        }
        return (best.s, best.gs, best.fin)
    }
}
