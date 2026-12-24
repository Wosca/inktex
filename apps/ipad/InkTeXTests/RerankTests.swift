import XCTest
@testable import InkTeX

final class RerankTests: XCTestCase {
    private let mini = "f8bb7804db665ce5a85552c4746005f2c8f470eaf7821779bbc5ba4f9db72bdc"
    private let tinyLM = "f090c0f66e3ca4f77059f3b2e4ac6b75f19a015cdfe2d21ee3b4529e45338740"

    func testRulesNeedTheExactPair() {
        XCTAssertNotNil(AppRerank.rule(checkpoint: mini, lm: tinyLM))
        XCTAssertNil(AppRerank.rule(checkpoint: mini, lm: nil))
        XCTAssertNil(AppRerank.rule(checkpoint: mini, lm: mini))
        XCTAssertNil(AppRerank.rule(checkpoint: "", lm: tinyLM))
    }

    func testBaseScore() {
        XCTAssertEqual(AppRerank.baseScore(l2r: [-1, -2], r2l: [-3, -1]), (0.6 * -3 + 0.4 * -4) / pow(2, 0.6), accuracy: 1e-12)
    }

    func testBaseDecisionAndTies() {
        let decision = AppRerank.decide(l2r: [[-2], [-1], [-1]], r2l: [[-2], [-1], [-1]])
        XCTAssertEqual(decision.winner, 1)
        XCTAssertEqual(decision.scores, [-2, -1, -1])
    }

    func testLanguageModelMustBeatTheHysteresis() {
        let good = AppRerank.LanguageScores(sum: [-10, -9], mean: [0, 0], min: [0, 0])
        func winner(_ hysteresis: Double) -> Int {
            let rule = AppRerank.Rule(baseScale: 1, lmSum: 1, lmMean: 0, lmMin: 0, hysteresis: hysteresis)
            return AppRerank.decide(l2r: [[-1], [-1.5]], r2l: [[-1], [-1.5]], lmL2R: good, lmR2L: good, rule: rule).winner
        }
        XCTAssertEqual(winner(0), 1)
        XCTAssertEqual(winner(0.5), 0, "the gain is exactly 0.5")
        // Without language scores the rule is not used.
        let rule = AppRerank.Rule(baseScale: 9, lmSum: 1, lmMean: 0, lmMin: 0, hysteresis: 0)
        XCTAssertEqual(AppRerank.decide(l2r: [[-1]], r2l: [[-1]], rule: rule).scores, [-1])
    }

    func testFixtureDecisions() throws {
        let rule = AppRerank.rule(checkpoint: mini, lm: tinyLM)
        for item in try Fixture.load(Fixture.Recognizer.self, "recognizer_fixtures").expressions {
            let decision = AppRerank.decide(
                l2r: item.l2r_token_logps, r2l: item.r2l_token_logps, lmL2R: item.lm.l2r.scores, lmR2L: item.lm.r2l.scores,
                rule: rule)
            XCTAssertEqual(decision.winner, item.app_rerank.winner, item.id)
            for (a, b) in zip(decision.scores, item.app_rerank.scores) { XCTAssertEqual(a, b, accuracy: 1e-5, item.id) }
        }
    }
}
