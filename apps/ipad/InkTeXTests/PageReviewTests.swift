import CoreGraphics
import XCTest
@testable import InkTeX

final class PageReviewTests: XCTestCase {
    private let axes = [[CGPoint(x: 50, y: 202), CGPoint(x: 200, y: 200), CGPoint(x: 350, y: 199)], [CGPoint(x: 199, y: 60), CGPoint(x: 200, y: 340)]]

    /// A curve in axes with the origin at (200, 200) and 30 points per unit, with some wobble.
    private func curve(_ range: ClosedRange<Double>, up: Double = 30, _ f: (Double) -> Double) -> [CGPoint] {
        stride(from: range.lowerBound, through: range.upperBound, by: 0.1).map {
            CGPoint(x: 200 + $0 * 30 + sin($0 * 7), y: 200 - f($0) * up + 1.5 * cos($0 * 5))
        }
    }

    private func check(_ latex: String, _ curves: [CGPoint]...) -> (level: CheckMark.Level?, hint: String?, ghosts: Int) {
        let result = GraphChecker.check(ink: axes + curves, labels: [.init(id: 1, bounds: CGRect(x: 300, y: 80, width: 60, height: 30), latex: latex)])
        return (result.marks[1]?.level, result.marks[1]?.hint, result.ghosts.count)
    }

    func testGraphLabels() {
        let parabola = curve(-2.1...2.1) { $0 * $0 }, falling = curve(-1.5...3) { 1 - $0 }, rising = curve(-3...2) { 1 + $0 }
        let sine = curve(-4.5...4.5, up: 60) { sin($0) }, cosine = curve(-4.5...4.5, up: 60) { cos($0) }
        for (latex, line) in [
            ("y=x^{2}", parabola), ("y=\\frac{1}{2}x^{2}", parabola), ("y=1-x", falling), ("y=-2x+3", falling), ("y=2x+1", rising), ("f(x)=\\sin x", sine),
            ("y=\\cos x", cosine), ("y=2\\cos(2x)", cosine), ("y=e^{x}", curve(-3...1.4) { exp($0) }), ("y=\\frac{1}{x}", curve(0.3...4) { 1 / $0 }),
            ("y=\\sqrt{x}", curve(0...4.5) { max($0, 0).squareRoot() }),
        ] {
            let result = check(latex, line)
            XCTAssertEqual(result.level, .correct, "\(latex) \(result.hint ?? "")")
        }
        for (latex, line, hint) in [
            ("y=2x+1", falling, "Your line falls, but a slope of $2$ rises. This looks like $y=-2x+1$."),
            ("y=\\cos x", sine, "Your curve goes through the origin, but this starts at $1$. This looks like $y=\\sin x$."),
            ("y=-x^{2}", parabola, "Your curve opens upwards, but this parabola opens downwards. This looks like $y=x^{2}$."),
            ("y=x^{2}", rising, "Your line is straight, but this is a parabola. This looks like $y=x+1$."),
            ("y=2x-1", rising, "Your line crosses the $y$ axis in the wrong place: it should be at $-1$. This looks like $y=2x+1$."),
        ] {
            let result = check(latex, line)
            XCTAssertEqual(result.level, .wrong, latex)
            XCTAssertEqual(result.hint, hint)
            XCTAssertEqual(result.ghosts, 1, latex)
        }
    }

    func testSwappedLabels() {
        let labels: [GraphChecker.Label] = [
            .init(id: 1, bounds: CGRect(x: 300, y: 90, width: 40, height: 20), latex: "y=-x"),
            .init(id: 2, bounds: CGRect(x: 300, y: 290, width: 40, height: 20), latex: "y=x"),
        ]
        let result = GraphChecker.check(ink: axes + [curve(-3...3) { $0 }, curve(-3...3) { -$0 }], labels: labels)
        XCTAssertEqual(result.marks[1]?.hint, "Swap this label with $y=x$.")
        XCTAssertEqual(result.marks[2]?.hint, "Swap this label with $y=-x$.")
    }

    func testAxisNames() {
        func mark(_ latex: String, _ x: Double, _ y: Double) -> CheckMark.Level? {
            GraphChecker.check(ink: axes, labels: [.init(id: 1, bounds: CGRect(x: x, y: y, width: 12, height: 12), latex: latex)]).marks[1]?.level
        }
        XCTAssertEqual(mark("x", 355, 210), .correct)
        XCTAssertEqual(mark("y", 210, 50), .correct)
        XCTAssertEqual(mark("y", 355, 210), .wrong)
        XCTAssertEqual(mark("x", 210, 50), .wrong)
    }

    func testAxesInOneStroke() {
        let corner = [CGPoint(x: 60, y: 60), CGPoint(x: 62, y: 180), CGPoint(x: 60, y: 300), CGPoint(x: 180, y: 302), CGPoint(x: 320, y: 300)]
        let graphs = GraphChecker.findGraphs([corner, [CGPoint(x: 60, y: 300), CGPoint(x: 200, y: 150)]])
        XCTAssertEqual(graphs.count, 1)
        XCTAssertEqual(graphs.first?.axes.origin, CGPoint(x: 60, y: 300))
        XCTAssertEqual(graphs.first?.curves.count, 1)
    }

    func testNoGraphWithoutAxes() {
        XCTAssertTrue(GraphChecker.findGraphs([curve(-2...2) { $0 * $0 }, axes[0]]).isEmpty)
        // A plus sign and a box.
        let small = [[CGPoint(x: 0, y: 10), CGPoint(x: 20, y: 10)], [CGPoint(x: 10, y: 0), CGPoint(x: 10, y: 20)]]
        XCTAssertTrue(GraphChecker.findGraphs(small).isEmpty)
        let box = [[CGPoint(x: 0, y: 0), CGPoint(x: 200, y: 0), CGPoint(x: 200, y: 100), CGPoint(x: 0, y: 100), CGPoint(x: 0, y: 0)]]
        XCTAssertTrue(GraphChecker.findGraphs(box).isEmpty)
    }

    // MARK: Pages

    private func equation(_ latex: String, x: Double, y: Double, refined: Bool = true) -> PageObject {
        var object = PageObject(kind: .equation, strokes: [RawStroke(points: [.init(x: x, y: y, timeMs: nil), .init(x: x + 200, y: y + 40, timeMs: nil)])])
        let reading = EquationReading(latex: latex, confidence: 0.9, phase: refined ? .refined : .greedy, timings: .init(), changedFromGreedy: false)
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
        XCTAssertEqual(PageReview(page), PageReview())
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
}
