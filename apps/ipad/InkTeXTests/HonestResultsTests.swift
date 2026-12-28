import InkTeXCAS
import XCTest
@testable import InkTeX

/// What the app says about a page, and that it never says more than it knows.
final class HonestResultsTests: XCTestCase {
    private func equation(_ latex: String, x: Double, y: Double) -> PageObject {
        var object = PageObject(kind: .equation, strokes: [RawStroke(points: [.init(x: x, y: y, timeMs: nil), .init(x: x + 200, y: y + 40, timeMs: nil)])])
        object.refined = EquationReading(latex: latex, confidence: 0.9, phase: .refined, timings: .init(), changedFromGreedy: false)
        return object
    }

    /// Lines below each other.
    private func page(_ lines: [String]) -> PageContent {
        PageContent(objects: lines.enumerated().map { equation($1, x: 60, y: 60 + 90 * Double($0)) })
    }

    private func review(_ lines: [String]) -> PageReview { PageReview(page(lines)) }

    // MARK: Exercises

    func testAnswers() {
        for latex in [#"x=\frac{11}{2}"#, "x>-3", #"x_{1}=2,5"#, #"\theta = \pi"#] { XCTAssertTrue(Working.isAnswer(latex), latex) }
        for latex in ["x^{2}=9", "2x=11", "y=2x+1", "x=", "f(x)=3"] { XCTAssertFalse(Working.isAnswer(latex), latex) }
    }

    /// No arrow from `x = 11/2` to `x² = 9`, and no mistake carried over.
    func testANewExerciseBelowAnAnswer() {
        let page = page(["2x=11", #"x=\frac{11}{2}"#, "x^{2}=9", "x=3"]), ids = page.objects.map(\.id)
        let review = PageReview(page)
        XCTAssertEqual(review.starts, [ids[2]])
        XCTAssertEqual(review.marks[ids[1]]?.level, .correct)
        XCTAssertEqual(review.marks[ids[3]]?.level, .incomplete)
        XCTAssertEqual(review.undecided, 0)
        XCTAssertEqual(review.unjudged, [])
    }

    func testLinesWithoutAMarkAreCounted() {
        XCTAssertEqual(review(["x^2-5x+6=0"]).unjudged.count, 1, "an exercise with no step")
        XCTAssertEqual(review(["3x=12", "x=4"]).unjudged.count, 0, "its step says enough")
        XCTAssertEqual(review(["z=x^2-y^2", "w=x+y"]).unjudged.count, 2)
    }

    // MARK: Verdicts

    func testTheVerdictOnlyPraisesWhatWasChecked() {
        func title(_ lines: [String]) -> String? { PageVerdict(review(lines))?.title }
        XCTAssertNil(PageVerdict(PageReview()))
        XCTAssertEqual(title(["3x=12", "x=4"]), "All steps correct")
        XCTAssertEqual(title(["3x=12", "x=5"]), "1 mistake")
        XCTAssertEqual(title(["x^2=9", "x=3"]), "Almost there")
        XCTAssertEqual(title(["x^2-5x+6=0"]), "1 line read, no step to check yet")
        XCTAssertEqual(title(["z=x^2-y^2", "w=x+y"]), "1 line not judged")
    }

    func testCheckAnswersInAnyCase() {
        XCTAssertEqual(NotebookHint.report(PageReview(PageContent())), "I found no equations on this page.")
        XCTAssertEqual(NotebookHint.report(review(["3x=12", "x=4"])), "I checked every step, and all are right.")
        XCTAssertEqual(NotebookHint.report(review(["3x=12", "x=5"])), "1 slip, underlined. Tap it for a hint.")
        XCTAssertEqual(
            NotebookHint.report(review(["x^2-5x+6=0"])), "I can't judge 1 line yet. Below the ink stands how I read it.")
    }

    // MARK: The Notebook's hints

    func testHintsStartWithAQuestion() throws {
        XCTAssertEqual(NotebookHint.question(.partialDistribution, about: "2(x+3)"), "Look at $2(x+3)$. Did you multiply each term?")
        XCTAssertEqual(NotebookHint.question(.partialDistribution, about: "2"), "Look at the $2$. Did you multiply each term?")
        XCTAssertEqual(NotebookHint.question(nil), "Is this step right?")
        let page = page(["x^2=9", "x=3"])
        let mark = try XCTUnwrap(PageReview(page).marks[page.objects[1].id])
        XCTAssertFalse(NotebookHint.text(mark, tap: 1).contains("-3"), "the first tap must not tell the answer")
        XCTAssertFalse(NotebookHint.text(mark, tap: 1).contains("minus"))
        XCTAssertEqual(NotebookHint.text(mark, tap: 2), "What about the minus root?")
        XCTAssertTrue(NotebookHint.text(mark, tap: 3).contains("3"))
    }

    func testSlipsAndSigns() throws {
        let page = PageContent(objects: [
            equation("2(x+3)=14", x: 60, y: 60), equation("2x+3=14", x: 60, y: 150), equation("2x=11", x: 60, y: 240),
            equation("x^{2}=9", x: 560, y: 60), equation("x=3", x: 560, y: 150),
        ])
        let ids = page.objects.map(\.id), review = PageReview(page), paper = CGSize(width: 1000, height: 700)
        let slips = NotebookSlip.all(page, review, paper: paper, vocabulary: [], mode: .streamHuman)
        XCTAssertEqual(Array(slips.keys), [ids[1]])
        let slip = try XCTUnwrap(slips[ids[1]])
        XCTAssertEqual(slip.verdict.errorLine, 2)
        XCTAssertGreaterThan(slip.frame.minY, page.objects[1].bounds.midY)
        XCTAssertTrue(page.objects[1].bounds.insetBy(dx: -20, dy: -45).contains(slip.frame), "\(slip.frame)")

        let signs = NotebookSign.all(page, review, paper: paper)
        XCTAssertEqual(signs.map(\.id), [ids[2], ids[4]])
        XCTAssertEqual(signs.map(\.kind), [.carried, .unfinished])
        for sign in signs { XCTAssertFalse(page.objects.contains { $0.bounds.intersects(sign.frame) }) }
    }

    /// Without the page model lines are still found, but only as lines.
    func testLinesWithoutThePageModel() async throws {
        let strokes = [boxStroke(100, 100), boxStroke(140, 100), boxStroke(100, 300)]
        let analysis = try await LineAnalyzer().analyze(strokes)
        XCTAssertEqual(analysis.groups.map(\.strokes), [[0, 1], [2]])
        XCTAssertEqual(analysis.groups.map(\.kind), [.equation, .equation])
    }

    // MARK: Start

    func testTheFirstStartOpensInFullPageOnce() throws {
        let name = "first-start-\(UUID())", defaults = try XCTUnwrap(UserDefaults(suiteName: name))
        defer { defaults.removePersistentDomain(forName: name) }
        defaults.set(AppPage.notebook.rawValue, forKey: AppPage.key)
        defaults.set(WritingMode.equation.rawValue, forKey: WritingMode.key)
        FirstStart.prepare(defaults)
        XCTAssertEqual(defaults.string(forKey: AppPage.key), AppPage.inktex.rawValue)
        XCTAssertEqual(defaults.string(forKey: WritingMode.key), WritingMode.page.rawValue)
        // From then on the app remembers.
        defaults.set(WritingMode.equation.rawValue, forKey: WritingMode.key)
        FirstStart.prepare(defaults)
        XCTAssertEqual(defaults.string(forKey: WritingMode.key), WritingMode.equation.rawValue)
    }

    func testVersion() {
        XCTAssertTrue(AppVersion.text.hasPrefix("0.2.0 ("), AppVersion.text)
        XCTAssertNotEqual(AppVersion.text, "0.2.0 (1)", "the build number comes from the commits")
        XCTAssertGreaterThanOrEqual(AppVersion.commit.count, 7, AppVersion.commit)
    }
}
