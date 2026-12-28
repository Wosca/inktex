import CoreGraphics
import InkTeXCAS
import XCTest
@testable import InkTeX

final class PageReviewTests: XCTestCase {
    private func equation(_ latex: String, x: Double, y: Double, refined: Bool = true, alternatives: [String] = []) -> PageObject {
        var object = PageObject(kind: .equation, strokes: [RawStroke(points: [.init(x: x, y: y, timeMs: nil), .init(x: x + 200, y: y + 40, timeMs: nil)])])
        let reading = EquationReading(latex: latex, confidence: 0.9, phase: refined ? .refined : .greedy, timings: .init(), changedFromGreedy: false, alternatives: alternatives)
        if refined { object.refined = reading } else { object.greedy = reading }
        return object
    }

    func testColumnsAreCheckedOnTheirOwn() {
        let page = PageContent(objects: [
            equation("2(x+3)=14", x: 50, y: 50), equation("x^{2}=9", x: 500, y: 60), equation("2x+3=14", x: 50, y: 150),
            equation("x=3", x: 500, y: 160), equation("3x=6", x: 50, y: 600),
        ])
        let review = PageReview(page)
        XCTAssertEqual(page.objects.map { review.marks[$0.id]?.level }, [nil, nil, .wrong, .incomplete, nil])
        XCTAssertEqual(review.mistakes, 1)
        XCTAssertEqual(review.warnings, 1)
    }

    func testQuickReadingsAreNotJudged() {
        let page = PageContent(objects: [equation("3x=12", x: 0, y: 0), equation("x=9", x: 0, y: 90, refined: false)])
        let review = PageReview(page)
        XCTAssertEqual(review.marks, [:])
        XCTAssertEqual(review.undecided, 1)
    }

    func testStruckOutLinesAreSkipped() {
        var page = PageContent(objects: [
            equation("3x=12", x: 0, y: 0), equation("x=9", x: 0, y: 90), equation("x=4", x: 0, y: 180),
            PageObject(kind: .mark, strokes: [RawStroke(points: [.init(x: 0, y: 100, timeMs: nil), .init(x: 190, y: 120, timeMs: nil)])]),
        ])
        page.relations = [.init(from: 3, to: 1, kind: .strikes)]
        let review = PageReview(page)
        XCTAssertNil(review.marks[page.objects[1].id])
        XCTAssertEqual(review.marks[page.objects[2].id]?.level, .correct)
    }

    func testGraphLabelsAreNoSteps() {
        func drawing(_ points: [(Double, Double)]) -> PageObject { PageObject(kind: .drawing, strokes: [RawStroke(points: points.map { .init(x: $0.0, y: $0.1, timeMs: nil) })]) }
        var label = PageObject(kind: .equation, strokes: [RawStroke(points: [.init(x: 300, y: 80, timeMs: nil), .init(x: 360, y: 110, timeMs: nil)])])
        label.edit = "y=2x+1"
        let page = PageContent(objects: [
            drawing([(50, 202), (200, 200), (350, 199)]), drawing([(199, 60), (200, 340)]),
            drawing(stride(from: -45.0, through: 90, by: 3).map { (200 + $0, 170 + $0) }), label,
        ])
        let review = PageReview(page)
        XCTAssertEqual(review.marks[label.id]?.level, .wrong)
        XCTAssertEqual(review.marks[label.id]?.kind, .graphLabel)
        XCTAssertEqual(review.ghosts.map(\.id), [label.id])
        XCTAssertEqual(review.graphs.count, 1)
    }

    /// The step after a slip is right in itself and points to the line with the slip.
    func testFollowThrough() {
        let page = PageContent(objects: [equation("3(x-2)=2x+5", x: 0, y: 0), equation("3x-2=2x+5", x: 0, y: 90), equation("x-2=5", x: 0, y: 180)])
        let review = PageReview(page), ids = page.objects.map(\.id)
        XCTAssertEqual(ids.map { review.marks[$0]?.level }, [nil, .wrong, .correct])
        XCTAssertEqual(review.marks[ids[1]]?.kind, .partialDistribution)
        XCTAssertEqual(review.marks[ids[1]]?.correction, "3x-6=2x+5")
        XCTAssertEqual(review.origins, [ids[2]: ids[1]])
        XCTAssertEqual(review.kept(on: PageContent(objects: [page.objects[2]])).origins, [:])
    }

    func testAnotherReadingOfTheInk() {
        let misread = equation("x=S", x: 0, y: 90, alternatives: ["x=8", "x=5"])
        let page = PageContent(objects: [equation("2x=10", x: 0, y: 0), misread])
        XCTAssertEqual(PageReview(page).marks[misread.id]?.level, .misread)
        XCTAssertEqual(PageReview(page).marks[misread.id]?.suggestion, "x=5")
        // What the user typed is what the user means.
        var typed = page
        typed.objects[1].edit = "x=8"
        XCTAssertEqual(PageReview(typed).marks[misread.id]?.level, .wrong)
    }

    func testTheLineUnderThePenIsSpared() {
        let page = PageContent(objects: [equation("2x+6=14", x: 0, y: 0), equation("2x=1", x: 0, y: 90)])
        let review = PageReview(page), last = page.objects[1].id
        XCTAssertEqual(review.marks[last]?.level, .wrong)
        XCTAssertNil(review.sparing(last, shown: PageReview()).marks[last])
        XCTAssertEqual(review.sparing(last, shown: review), review)
        XCTAssertEqual(review.sparing(nil, shown: PageReview()), review)
        XCTAssertTrue(review.isFinal)
        XCTAssertFalse(review.sparing(last, shown: PageReview()).isFinal)
    }

    /// The old mark belongs to the old text, and the lines below may follow from the new one.
    func testALineTypedAnewLosesItsMark() {
        var page = PageContent(objects: [
            equation("2x+6=14", x: 0, y: 0), equation("2x=1", x: 0, y: 90), equation("x=4", x: 0, y: 180), equation("3y=6", x: 500, y: 0), equation("y=2", x: 500, y: 90),
        ])
        let review = PageReview(page), ids = page.objects.map(\.id)
        XCTAssertEqual(review.marks[ids[1]]?.level, .wrong)
        XCTAssertNotNil(review.marks[ids[2]])
        XCTAssertEqual(review.kept(on: page), review)
        page.objects[1].edit = "2x=8"
        let kept = review.kept(on: page)
        XCTAssertEqual(kept.marks.mapValues(\.level), [ids[4]: .correct])
        XCTAssertFalse(kept.isFinal)
        XCTAssertEqual(ids.map { PageReview(page).marks[$0]?.level }, [nil, .correct, .correct, nil, .correct])
        XCTAssertEqual(PageReview(page).undecided, 0)
    }

    func testAlternativesAreNearlyAsLikely() {
        func beam(_ id: Int, _ latex: String, _ l2r: Double, _ r2l: Double, isWinner: Bool = false) -> BeamCandidate {
            BeamCandidate(id: id, latex: latex, l2rScore: l2r, r2lScore: r2l, combinedScore: 0, isWinner: isWinner, wasPromotedByR2L: false)
        }
        let beams = [beam(0, "x=8", -0.1, -0.1, isWinner: true), beam(1, "x=5", -0.6, -0.5), beam(2, "x=S", -0.3, -0.2), beam(3, "x=8", -0.3, -0.3), beam(4, "x=0", -3, -2)]
        XCTAssertEqual(RecognitionResult.alternatives(beams), ["x=S", "x=5"])
        XCTAssertEqual(RecognitionResult.alternatives([]), [])
    }

    func testWhatAMarkSays() {
        XCTAssertEqual(CheckMark(level: .correct).spoken, "Correct")
        XCTAssertEqual(CheckMark(level: .correct, follows: 1).style, "follows")
        XCTAssertEqual(CheckMark(level: .correct, note: "This can be simplified to $2x$.").spoken, "Correct. This can be simplified to 2 x.")
        XCTAssertEqual(CheckMark(level: .wrong, hint: "Check $\\frac{1}{2}$.", kind: .partialDistribution).spoken, "Mistake. \(MistakeKind.partialDistribution.title). Check 1 over 2.")
        XCTAssertEqual(CheckMark(level: .correct, note: "a").style, "noted")
        XCTAssertEqual(CheckMark(level: .wrong, hint: "Check the sign of $3$.", follows: 1).remark, "Check the sign of $3$.")
        // The page must not give the answer away, neither to the eye nor to VoiceOver.
        let unfinished = CheckMark(level: .incomplete, hint: "$x=-3$ also works.")
        XCTAssertEqual(unfinished.remark, "Right so far, but something is missing. Can you find it?")
        XCTAssertFalse(unfinished.spoken.contains("3"))
        XCTAssertEqual(unfinished.explanation, "$x=-3$ also works.")
        XCTAssertEqual(CheckMark(level: .wrong, hint: "", follows: 1).style, "")
    }

    func testTheCheckerIsTimed() {
        var snapshot = PerfSnapshot()
        (snapshot.checkMs, snapshot.checkedLines) = (0.42, 6)
        XCTAssertEqual(PerfText(snapshot: snapshot).check, "0.42 ms, 6 lines")
        (snapshot.checkMs, snapshot.checkedLines) = (12.4, 1)
        XCTAssertEqual(PerfText(snapshot: snapshot).check, "12 ms, 1 line")
    }
}
