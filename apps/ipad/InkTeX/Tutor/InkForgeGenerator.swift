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
        try Self.checkCancellation(isCancelled)
        defer { backend.end() }
        let maxSteps = try begin(pieces, candidates: K)

        var rng = TutorRNG(seed: seed)
        var rollout = InkForgeRollout(rows: pieces.count * K, cfg: sampling)
        let need = (K + 1) / 2   // stop once every piece has at least half its candidates finished
        var stepsRun = 0
        for step in 0..<maxSteps {
            try Self.checkCancellation(isCancelled)
            let geom = try backend.step(features: rollout.features, offset: step, cfgScale: Float(sampling.cfgScale))
            try Self.checkCancellation(isCancelled)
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

    /// One rollout in glyph units. Emit each complete stroke as soon as the decoder lifts the pen.
    func stream(_ latex: String, seed: UInt64,
                isCancelled: () -> Bool = { false }, emit: (TStroke) -> Void) throws {
        try Self.checkCancellation(isCancelled)
        defer { backend.end() }
        let maxSteps = try begin([latex], candidates: 1)
        var config = sampling
        config.temperature = 0.24
        config.cfgScale = 1.5
        var rng = TutorRNG(seed: seed)
        var rollout = InkForgeRollout(rows: 1, cfg: config)
        var stroke: TStroke = []

        for step in 0..<maxSteps {
            try Self.checkCancellation(isCancelled)
            let geom = try backend.step(features: rollout.features, offset: step, cfgScale: Float(config.cfgScale))
            try Self.checkCancellation(isCancelled)
            geom.withUnsafeBufferPointer { rollout.step(geom: $0, stepIndex: step, rng: &rng) }
            // EOS carries no new coordinates. The rollout's first pen stroke begins at (0, 0).
            if rollout.allDone { break }
            if step == 0 { stroke.append(TPoint(0, 0)) }
            stroke.append(TPoint(rollout.xs[0][step], rollout.ys[0][step]))
            if rollout.lift[0] {
                emit(stroke)
                stroke.removeAll(keepingCapacity: true)
            }
        }
        try Self.checkCancellation(isCancelled)
        // Also flush the final stroke if the decoder ran up to the step limit without a lift.
        if !stroke.isEmpty { emit(stroke) }
    }

    private func begin(_ pieces: [String], candidates: Int) throws -> Int {
        let encoded = pieces.map { tokenizer.encode($0).map(Int64.init) }
        let length = encoded.map(\.count).max()!
        let pad = Int64(tokenizer.padId)
        let conditioned = encoded.flatMap { tokens in
            let row = tokens + Array(repeating: pad, count: length - tokens.count)
            return Array(repeating: row, count: candidates)
        }
        let unconditioned = [Int64(tokenizer.bosId), Int64(tokenizer.eosId)] + Array(repeating: pad, count: length - 2)
        let maxSteps = min(maxStepsCap, 80 + 28 * length)
        try backend.begin(tokenRows: conditioned + Array(repeating: unconditioned, count: conditioned.count),
                          style: style, maxSteps: maxSteps)
        return maxSteps
    }

    private static func checkCancellation(_ isCancelled: () -> Bool) throws {
        if Task.isCancelled || isCancelled() { throw CancellationError() }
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
