import Foundation

/// Chooses between beam candidates. Port of `app_rerank` and its constants (`ml/v4/app_rerank.py`).
enum AppRerank {
    static let beamSize = 5
    static let lengthPenalty = 0.6
    static let r2lAlpha = 0.4
    /// How far the length-normalised score of another reading may lie below the winner's to be offered to the checker.
    static let alternativeGap = 0.7

    /// How much the language model counts for one recogniser + language model pair.
    struct Rule: Equatable {
        let baseScale, lmSum, lmMean, lmMin: Double
        /// The language model must win by more than this to overrule the recogniser.
        let hysteresis: Double
    }

    private struct Pair: Hashable { let checkpoint, lm: String }

    private static let v4Mini = "f8bb7804db665ce5a85552c4746005f2c8f470eaf7821779bbc5ba4f9db72bdc"
    private static let v4Base = "6e98e1e5def3d5c90d85e1a8553c1992ecc88e5614fbc7b68886462c91a2da52"
    private static let tinyLM = "f090c0f66e3ca4f77059f3b2e4ac6b75f19a015cdfe2d21ee3b4529e45338740"
    private static let fullLM = "89d1c42002299ad6c731b9520888e728d8b499245fb990279fe618c5663bcdfa"

    private static let rules = [
        Pair(checkpoint: v4Mini, lm: tinyLM): Rule(
            baseScale: 2.9, lmSum: 0.135127, lmMean: 0.293197, lmMin: 0.037174, hysteresis: 0),
        Pair(checkpoint: v4Base, lm: fullLM): Rule(
            baseScale: 3.1, lmSum: 0.130234, lmMean: 0.044716, lmMin: 0.058617, hysteresis: 0.1),
    ]

    /// `nil` unless the constants were fitted for exactly this pair of checkpoints.
    static func rule(checkpoint: String, lm: String?) -> Rule? {
        lm.flatMap { rules[Pair(checkpoint: checkpoint, lm: $0)] }
    }

    /// Outputs of the language model graph, one value per candidate.
    struct LanguageScores: Equatable {
        var sum, mean, min: [Double]
    }

    struct Decision: Equatable {
        let scores: [Double]
        let winner: Int
    }

    /// Length-normalised log-probability of both directions. Each list has one value per token, EOS included.
    static func baseScore(l2r: [Float], r2l: [Float]) -> Double {
        let total = (1 - r2lAlpha) * sum(l2r) + r2lAlpha * sum(r2l)
        return total / pow(Double(l2r.count), lengthPenalty)
    }

    /// Without a rule or language scores this is the plain beam + R2L decision. The first candidate wins ties.
    static func decide(
        l2r: [[Float]], r2l: [[Float]], lmL2R: LanguageScores? = nil, lmR2L: LanguageScores? = nil, rule: Rule? = nil
    ) -> Decision {
        precondition(!l2r.isEmpty && l2r.count == r2l.count)
        let base = zip(l2r, r2l).map { baseScore(l2r: $0, r2l: $1) }
        let reference = firstMaximum(base)
        guard let rule, let lmL2R, let lmR2L else { return Decision(scores: base, winner: reference) }
        let scores = base.indices.map { i in
            rule.baseScale * base[i]
                + rule.lmSum * 0.5 * (lmL2R.sum[i] + lmR2L.sum[i])
                + rule.lmMean * 0.5 * (lmL2R.mean[i] + lmR2L.mean[i])
                + rule.lmMin * Swift.min(lmL2R.min[i], lmR2L.min[i])
        }
        let best = firstMaximum(scores)
        return Decision(scores: scores, winner: scores[best] - scores[reference] > rule.hysteresis ? best : reference)
    }

    private static func sum(_ values: [Float]) -> Double { values.reduce(0) { $0 + Double($1) } }

    private static func firstMaximum(_ values: [Double]) -> Int {
        values.indices.dropFirst().reduce(0) { values[$1] > values[$0] ? $1 : $0 }
    }
}
