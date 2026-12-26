import Foundation
import XCTest
@testable import InkTeXCAS

/// Reads one expression.
func parse(_ latex: String, _ reading: Reading = []) -> Expr? {
    guard let line = try? LineParser.parse(latex, reading: reading), line.steps.count == 1, let chain = line.steps[0].claim.chain, chain.sides.count == 1 else { return nil }
    return chain.left?.expr
}

/// The value with x = 2, y = 3, a = 5; not a number if it cannot be read or has none.
func value(_ latex: String, x: Double = 2, _ reading: Reading = []) -> Double {
    guard let expr = parse(latex, reading) else { return .nan }
    var env = Env()
    for (name, value) in ["x": x, "y": 3, "a": 5, "n": 4] { env.push(name, Lanes(value)) }
    return expr.lanes(&env).v[0]
}

/// The normal form that the algebra gives.
func simplified(_ latex: String) -> String? {
    let algebra = Algebra()
    return parse(latex).flatMap(algebra.form).map { algebra.expr($0).latex }
}

func agree(_ a: Expr?, _ b: String) -> Bool {
    guard let a, let b = parse(b) else { return false }
    return [.equal, .equalInPart].contains(Compare.values(a, b))
}

/// One page of working in one line of text: `-cw :: 2(x+3)=14 ;; 2x+6=14 ;; x=5`, with ` | ` before other readings of the ink.
struct Page {
    let marks: String
    let lines: [MathLine]
    let text: String

    init?(_ text: String) {
        let parts = text.components(separatedBy: " :: ")
        guard parts.count == 2 else { return nil }
        (marks, self.text) = (parts[0].trimmingCharacters(in: .whitespaces), parts[1])
        lines = parts[1].components(separatedBy: ";;").map { line in
            let readings = line.components(separatedBy: " | ").map { $0.trimmingCharacters(in: .whitespaces) }
            return MathLine(latex: readings[0], alternatives: Array(readings.dropFirst()))
        }
    }

    static func all(_ text: String) -> [Page] { text.split(separator: "\n").compactMap { Page(String($0)) } }

    static func letters(_ marks: [CheckMark?]) -> String {
        marks.map { mark in
            switch mark?.level {
            case nil: return "-"
            case .correct?: return "c"
            case .wrong?: return "w"
            case .incomplete?: return "i"
            case .misread?: return "m"
            }
        }.joined()
    }
}

/// Checks every page of a table.
func check(_ table: String, count: Int? = nil, file: StaticString = #filePath, line: UInt = #line) {
    let pages = Page.all(table)
    XCTAssertEqual(pages.count, table.split(separator: "\n").count, "a page cannot be read", file: file, line: line)
    for page in pages {
        let marks = StepChecker().check(page.lines)
        XCTAssertEqual(Page.letters(marks), page.marks, page.text + "  " + marks.compactMap { $0?.hint }.joined(separator: " / "), file: file, line: line)
    }
}
