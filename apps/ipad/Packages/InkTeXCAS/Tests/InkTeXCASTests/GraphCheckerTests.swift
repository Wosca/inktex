import Foundation
import XCTest
#if canImport(CoreGraphics)
import CoreGraphics
#endif
@testable import InkTeXCAS

final class GraphCheckerTests: XCTestCase {
    private let axes = [[CGPoint(x: 50, y: 202), CGPoint(x: 200, y: 200), CGPoint(x: 350, y: 199)], [CGPoint(x: 199, y: 60), CGPoint(x: 200, y: 340)]]

    /// A curve in axes with the origin at (200, 200) and 30 points per unit, with some wobble.
    private func curve(_ range: ClosedRange<Double>, up: Double = 30, _ f: (Double) -> Double) -> [CGPoint] {
        stride(from: range.lowerBound, through: range.upperBound, by: 0.1).map { (t: Double) -> CGPoint in
            let x: Double = 200 + t * 30 + sin(t * 7), y: Double = 200 - f(t) * up + 1.5 * cos(t * 5)
            return CGPoint(x: x, y: y)
        }
    }

    private func upright(_ x: Double) -> [CGPoint] { [CGPoint(x: 200 + 30 * x, y: 70), CGPoint(x: 201 + 30 * x, y: 200), CGPoint(x: 200 + 30 * x, y: 330)] }
    private func dashes(_ y: Double) -> [[CGPoint]] {
        (0..<12).map { (i: Int) -> [CGPoint] in
            let x = 60 + 24 * Double(i), height = 200 - 30 * y
            return [CGPoint(x: x, y: height), CGPoint(x: x + 14, y: height + 1)]
        }
    }

    /// A label with its middle at a place in units.
    private func label(_ id: UInt64, _ latex: String, _ x: Double, _ y: Double, width: Double = 30, height: Double = 14) -> GraphChecker.Label {
        .init(id: id, bounds: CGRect(x: 200 + 30 * x - width / 2, y: 200 - 30 * y - height / 2, width: width, height: height), latex: latex)
    }

    private func check(_ latex: String, _ curves: [CGPoint]...) -> (level: CheckMark.Level?, hint: String?, ghosts: Int) {
        let result = GraphChecker.check(ink: axes + curves, labels: [.init(id: 1, bounds: CGRect(x: 300, y: 80, width: 60, height: 30), latex: latex)])
        return (result.marks[1]?.level, result.marks[1]?.hint, result.ghosts.count)
    }

    func testEquationsOfCurves() {
        let parabola = curve(-2.1...2.1) { $0 * $0 }, falling = curve(-1.5...3) { 1 - $0 }, rising = curve(-3...2) { 1 + $0 }
        let sine = curve(-4.5...4.5, up: 60) { sin($0) }, cosine = curve(-4.5...4.5, up: 60) { cos($0) }
        for (latex, line) in [
            ("y=x^{2}", parabola), ("y=\\frac{1}{2}x^{2}", parabola), ("y=1-x", falling), ("y=-2x+3", falling), ("y=2x+1", rising), ("f(x)=\\sin x", sine),
            ("y=\\cos x", cosine), ("y=2\\cos(2x)", cosine), ("y=e^{x}", curve(-3...1.4) { exp($0) }), ("y=\\frac{1}{x}", curve(0.3...4) { 1 / $0 }),
            ("y=\\sqrt{x}", curve(0...4.5) { max($0, 0).squareRoot() }), ("x+y=1", falling), ("2x-y=-1", rising), ("s(t)=t^{2}", parabola), ("y\\geq x+1", rising),
            ("y=2", curve(-4...4) { _ in 2 }), ("y=(x-1)^{2}-1", curve(-0.8...2.8) { ($0 - 1) * ($0 - 1) - 1 }),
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
            ("y=(x+1)^{2}-1", curve(-0.8...2.8) { ($0 - 1) * ($0 - 1) - 1 }, "The vertex of your parabola is right of the $y$ axis, but this one has it on the other side. This looks like $y=\\left(x-1\\right)^{2}-1$."),
        ] {
            let result = check(latex, line)
            XCTAssertEqual(result.level, .wrong, latex)
            XCTAssertEqual(result.hint, hint)
            XCTAssertEqual(result.ghosts, 1, latex)
        }
    }

    func testCircles() {
        func circle(_ x: Double, _ y: Double) -> [CGPoint] {
            (0...60).map { (i: Int) -> CGPoint in
                let angle = Double(i) / 9.6, right = x + 1.5 * cos(angle), up = y + 1.5 * sin(angle)
                return CGPoint(x: 200 + 30 * right, y: 200 - 30 * up)
            }
        }
        XCTAssertEqual(check("x^{2}+y^{2}=4", circle(0, 0)).level, .correct)
        XCTAssertEqual(check("(x-1)^{2}+(y-1)^{2}=2", circle(1, 1)).level, .correct)
        XCTAssertEqual(check("(x+2)^{2}+(y+1)^{2}=2", circle(2, 1)).hint, "The centre of $(x-a)^{2}+(y-b)^{2}=r^{2}$ is $(a,b)$: check the signs.")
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
        XCTAssertNil(mark("t", 355, 210))
    }

    /// The hint for one more label at a parabola `y = x^2 - 2x`; an empty text if it is marked correct.
    private func onParabola(_ latex: String, _ x: Double, _ y: Double, extra: [[CGPoint]] = []) -> String? {
        let ink = axes + [curve(-0.9...2.9) { $0 * $0 - 2 * $0 }] + extra
        let result = GraphChecker.check(ink: ink, labels: [label(1, "y=x^{2}-2x", 3.4, 3), label(2, latex, x, y)])
        XCTAssertEqual(result.marks[1]?.level, .correct)
        XCTAssertTrue(result.labels.contains(2) || result.marks[2] == nil)
        return result.marks[2].map { $0.hint ?? "" }
    }

    func testPoints() {
        XCTAssertEqual(onParabola("(1,-1)", 1, -1.4), "")
        XCTAssertEqual(onParabola("V(1,-1)", 1, -1.4), "")
        XCTAssertEqual(onParabola("(-1,-1)", 1, -1.4)?.hasPrefix("This is the vertex"), true)
        XCTAssertEqual(onParabola("(2.5,1.25)", 3.1, 1.2), "")
        XCTAssertEqual(onParabola("(2.5,2)", 3.1, 1.2), "This point is not on $y=x^{2}-2x$: put $x=2.5$ in.")
        XCTAssertEqual(onParabola("(1.25,2.5)", 3.1, 1.2), "Write the $x$ value first and the $y$ value second.")
        let dot = [[CGPoint(x: 110, y: 140), CGPoint(x: 112, y: 141)]]
        XCTAssertNil(onParabola("(-3,2)", -2.7, 2.4, extra: dot))
        XCTAssertEqual(onParabola("(3,2)", -2.7, 2.4, extra: dot), "This point lies left of the $y$ axis, so its $x$ value is negative.")
        XCTAssertEqual(onParabola("(-3,-2)", -2.7, 2.4, extra: dot), "This point lies above the $x$ axis, so its $y$ value is positive.")
    }

    func testPointsInOrder() {
        let dots = [[CGPoint(x: 230, y: 170), CGPoint(x: 232, y: 171)], [CGPoint(x: 320, y: 110), CGPoint(x: 322, y: 111)]]
        let result = GraphChecker.check(ink: axes + dots, labels: [label(1, "(3,1)", 1, 1.5), label(2, "(1,3)", 4, 3.5)])
        XCTAssertEqual(result.marks[1]?.hint, "This point lies left of $(1,3)$, but its $x$ value is larger.")
        XCTAssertEqual(result.marks[2]?.hint, "This point lies right of $(3,1)$, but its $x$ value is smaller.")
    }

    func testIntercepts() {
        XCTAssertNil(onParabola("2", 2, -0.6))
        XCTAssertEqual(onParabola("3", 2, -0.6), "The curve crosses the axis here, but at $x=3$ this function is $3$, not $0$.")
        let line = curve(-2.5...1.5) { 2 + $0 }
        func start(_ text: String) -> String? {
            GraphChecker.check(ink: axes + [line], labels: [label(1, "y=x+2", 2.6, 3.4), label(2, text, -0.6, 2)]).marks[2]?.hint
        }
        XCTAssertNil(start("2"))
        XCTAssertEqual(start("1"), "The curve crosses the axis here, so this should be the value at $x=0$.")
    }

    func testAsymptotes() {
        let branches = [curve(1.35...4.5) { 1 / ($0 - 1) }, curve(-4.5...0.7) { 1 / ($0 - 1) }]
        func mark(_ latex: String, _ line: [CGPoint], _ x: Double) -> CheckMark? {
            GraphChecker.check(ink: axes + branches + [line], labels: [label(1, "y=\\frac{1}{x-1}", 3, 2.6), label(2, latex, x, 4)]).marks[2]
        }
        XCTAssertEqual(mark("x=1", upright(1), 1.6)?.level, .correct)
        XCTAssertEqual(mark("x=2", upright(1), 1.6)?.hint, "$y=\\frac{1}{x-1}$ has a value at $x=2$. The vertical asymptote is where the function is not defined.")
        XCTAssertEqual(mark("x=2", upright(1), 1.6)?.correction, "x=1")
        XCTAssertEqual(mark("x=-1", upright(1), 1.6)?.hint, "This line is right of the $y$ axis, so $x$ is positive on it.")

        let raised = [curve(0.4...4.5) { 1 / $0 + 2 }] + dashes(2)
        func level(_ latex: String) -> CheckMark? {
            GraphChecker.check(ink: axes + raised, labels: [label(1, "y=\\frac{1}{x}+2", 3, 3.6), label(2, latex, -3, 2.3)]).marks[2]
        }
        XCTAssertEqual(level("y=2")?.level, .correct)
        XCTAssertEqual(level("y=1")?.correction, "y=2")
        XCTAssertEqual(level("y=-2")?.hint, "This line is above the $x$ axis, so $y$ is positive on it.")
    }

    func testSymmetryAndSlope() {
        XCTAssertEqual(onParabola("x=1", 1.6, 3.6, extra: [upright(1)]), "")
        XCTAssertEqual(onParabola("x=2", 1.6, 3.6, extra: [upright(1)]), "The line of symmetry goes through the vertex of $y=x^{2}-2x$.")
        func slope(_ text: String) -> CheckMark? {
            GraphChecker.check(ink: axes + [curve(-3...2) { 1 + $0 }], labels: [label(1, "y=2x+1", 2.6, 3.4), label(2, text, 1.8, 1.8)]).marks[2]
        }
        XCTAssertEqual(slope("m=2")?.level, .correct)
        XCTAssertEqual(slope("m=1")?.hint, "The slope is the number in front of $x$ in $y=2x+1$.")
        let alone = GraphChecker.check(ink: axes + [curve(-2...3) { 1 - $0 }], labels: [label(1, "m=1", 1.2, 0.8)])
        XCTAssertEqual(alone.marks[1]?.hint, "This line falls from left to right, so its slope is negative.")
    }

    func testNumbersOnTheAxes() {
        let numbers = [("-2", -2.0), ("-1", -1), ("1", 1), ("2", 2), ("3", 3)].enumerated().map { label(UInt64($0 + 10), $1.0, $1.1, -0.6, width: 10) }
        let up = [("1", 1.0), ("2", 2), ("3", 3)].enumerated().map { label(UInt64($0 + 20), $1.0, -0.6, $1.1, width: 10) }
        func hint(_ latex: String, _ f: (Double) -> Double) -> String? {
            let result = GraphChecker.check(ink: axes + [curve(-3...2) { f($0) }], labels: numbers + up + [label(1, latex, 2.6, 3.4)])
            XCTAssertEqual(result.marks.keys.filter { $0 != 1 }, [])
            XCTAssertEqual(result.labels.count, 9)
            return result.marks[1].map { $0.hint ?? "" }
        }
        XCTAssertEqual(hint("y=x+1") { $0 + 1 }, "")
        XCTAssertEqual(hint("y=x+2") { $0 + 1 }, "By your numbers this curve crosses the $y$ axis near $1$, but this function starts at $2$. This looks like $y=x+1$.")

        func wrong(_ all: [(String, Double)]) -> [UInt64: String?] {
            GraphChecker.check(ink: axes, labels: all.enumerated().map { label(UInt64($0), $1.0, $1.1, -0.6, width: 10) }).marks.mapValues(\.hint)
        }
        XCTAssertEqual(wrong([("-1", 1), ("2", 2)]), [0: "Right of the origin the numbers are positive."])
        XCTAssertEqual(wrong([("1", 1), ("3", 2), ("2", 3), ("4", 4)]).count, 2)
        XCTAssertEqual(wrong([("1", 1), ("2", 2), ("3", 3), ("6", 4)]), [3: "This number breaks the even steps of the axis."])
        XCTAssertEqual(wrong([("1", 1), ("10", 2), ("100", 3), ("1000", 4)]), [:])
    }

    func testAxesInOneStroke() {
        let corner = [CGPoint(x: 60, y: 60), CGPoint(x: 62, y: 180), CGPoint(x: 60, y: 300), CGPoint(x: 180, y: 302), CGPoint(x: 320, y: 300)]
        let graphs = Graph.find(in: [corner, [CGPoint(x: 60, y: 300), CGPoint(x: 200, y: 150)]])
        XCTAssertEqual(graphs.count, 1)
        XCTAssertEqual(graphs.first?.axes.origin, CGPoint(x: 60, y: 300))
        XCTAssertEqual(graphs.first?.curves.count, 1)
    }

    func testNoGraphWithoutAxes() {
        XCTAssertTrue(Graph.find(in: [curve(-2...2) { $0 * $0 }, axes[0]]).isEmpty)
        // A plus sign and a box.
        let small = [[CGPoint(x: 0, y: 10), CGPoint(x: 20, y: 10)], [CGPoint(x: 10, y: 0), CGPoint(x: 10, y: 20)]]
        XCTAssertTrue(Graph.find(in: small).isEmpty)
        let box = [[CGPoint(x: 0, y: 0), CGPoint(x: 200, y: 0), CGPoint(x: 200, y: 100), CGPoint(x: 0, y: 100), CGPoint(x: 0, y: 0)]]
        XCTAssertTrue(Graph.find(in: box).isEmpty)
        XCTAssertEqual(GraphChecker.check(ink: small + box, labels: [label(1, "y=x", 0, 0)]), GraphChecker.Result())
    }

    /// Working next to a graph stays working.
    func testStepsAreNoLabels() {
        let labels = [label(1, "2x+3=7", 2, 4.6), label(2, "x=2", 3, -4.5), label(3, "F=ma", 0, 5), label(4, "x^{2}+5x", -3, 5)]
        XCTAssertEqual(GraphChecker.check(ink: axes + [curve(-2.1...2.1) { $0 * $0 }], labels: labels).labels, [])
    }
}
