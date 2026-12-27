import Foundation
import XCTest
#if canImport(CoreGraphics)
import CoreGraphics
#endif
@testable import InkTeXCAS

/// Every kind of mistake with the words and the corrected step that the page shows for it.
final class MistakeKindTests: XCTestCase {
    private struct Example {
        let kind: MistakeKind, page: Page, hint: String, correction: String?
    }

    private func examples() throws -> [Example] {
        try Page.read("kinds/kinds.txt").map { line in
            let parts = line.components(separatedBy: " ## "), front = parts[0].components(separatedBy: " :: ")
            let words = parts[1].components(separatedBy: " => ")
            return Example(kind: try XCTUnwrap(MistakeKind(rawValue: front[0]), line), page: try XCTUnwrap(Page("w :: " + front[1]), line), hint: words[0], correction: words.count > 1 ? words[1] : nil)
        }
    }

    func testEveryKindHasItsWords() throws {
        let examples = try examples()
        for example in examples {
            let mark = StepChecker(milliseconds: Page.patience).check(example.page.lines).compactMap { $0 }.first { $0.kind != nil }
            XCTAssertEqual(mark?.kind, example.kind, example.page.text)
            XCTAssertEqual(mark?.hint, example.hint, example.page.text)
            XCTAssertEqual(mark?.correction, example.correction, example.page.text)
        }
        // Those on graphs have a test of their own.
        XCTAssertEqual(Set(examples.map(\.kind)).union([.graphLabel, .axisLabel]), Set(MistakeKind.allCases))
    }

    func testKindsOnGraphs() {
        let axes = [[CGPoint(x: 50, y: 202), CGPoint(x: 200, y: 200), CGPoint(x: 350, y: 199)], [CGPoint(x: 199, y: 60), CGPoint(x: 200, y: 340)]]
        let line = stride(from: -3.0, through: 3, by: 0.1).map { CGPoint(x: 200 + 30 * $0, y: 200 - 30 * $0) }
        let result = GraphChecker.check(ink: axes + [line], labels: [
            .init(id: 1, bounds: CGRect(x: 300, y: 80, width: 60, height: 30), latex: "y=-x"), .init(id: 2, bounds: CGRect(x: 345, y: 205, width: 12, height: 12), latex: "y"), .init(id: 3, bounds: CGRect(x: 206, y: 55, width: 12, height: 12), latex: "x"),
        ])
        XCTAssertEqual(result.marks[1]?.kind, .graphLabel)
        XCTAssertEqual(result.marks[2]?.kind, .axisLabel)
    }

    /// The heading is short, and the words for a mistake are a sentence with closed formulas.
    func testWords() throws {
        for kind in MistakeKind.allCases {
            XCTAssertFalse(kind.title.isEmpty)
            XCTAssertLessThan(kind.title.count, 30, kind.title)
        }
        for example in try examples() {
            XCTAssertEqual(example.hint.filter { $0 == "$" }.count % 2, 0, example.hint)
            XCTAssert([".", "?", "$", ":"].contains { example.hint.hasSuffix($0) }, example.hint)
            XCTAssertLessThan(example.hint.count, 260, example.hint)
            // What is shown as the right step can be read again.
            if example.kind != .sets, let correction = example.correction { XCTAssertNil(MathLine(latex: correction).obstacle, correction) }
        }
    }
}
