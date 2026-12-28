import Foundation
import XCTest
@testable import InkTeXCAS

/// Reads one expression.
func parse(_ latex: String, _ reading: Reading = []) -> Expr? {
    guard let line = try? LineParser.parse(latex, reading: reading), line.steps.count == 1, let chain = line.steps[0].claim.chain, chain.sides.count == 1 else { return nil }
    return chain.left?.expr
}

/// The value with x = 2, y = 3, a = 5; not a number if it cannot be read or has none.
func valueOf(_ latex: String, x: Double = 2, _ reading: Reading = []) -> Double {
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

/// One page of working in one line of text: `-cw :: 2(x+3)=14 ;; 2x+6=14 ;; x=5 ## Check`, with ` | ` before other readings of the ink
/// and ` ## ` before a part of the text that the page shows.
struct Page {
    let marks: String
    let lines: [MathLine]
    let text: String
    let words: String?

    init?(_ line: String) {
        let halves = line.components(separatedBy: " ## "), parts = halves[0].components(separatedBy: " :: ")
        guard parts.count == 2, halves.count <= 2 else { return nil }
        words = halves.count == 2 ? halves[1] : nil
        (marks, text) = (parts[0].trimmingCharacters(in: .whitespaces), parts[1])
        lines = parts[1].components(separatedBy: ";;").map { line in
            let readings = line.components(separatedBy: " | ").map { $0.trimmingCharacters(in: .whitespaces) }
            return MathLine(latex: readings[0], alternatives: Array(readings.dropFirst()))
        }
    }

    static func all(_ text: String) -> [Page] { text.split(separator: "\n").compactMap { Page(String($0)) } }

    private static let folder = Bundle.module.resourceURL!.appendingPathComponent("Pages")

    /// The lines of a file, without remarks.
    static func read(_ file: String) throws -> [String] {
        try String(contentsOf: folder.appendingPathComponent(file), encoding: .utf8).split(whereSeparator: \.isNewline).map(String.init).filter { !$0.hasPrefix("#") }
    }

    /// Every page of the tables, by file.
    static func tables() throws -> [(name: String, pages: [Page])] {
        try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil).filter { $0.pathExtension == "txt" }.sorted { $0.path < $1.path }.map { file in
            (file.deletingPathExtension().lastPathComponent, try read(file.lastPathComponent).map { line in try XCTUnwrap(Page(line), "\(file.lastPathComponent): \(line)") })
        }
    }

    static func corpus() throws -> [Page] { try tables().flatMap(\.pages) }

    /// Every so many pages of all tables, for tests that need long for each. A debug build is about ten times slower and takes fewer.
    static func sample(every step: Int, inDebug: Int) throws -> [Page] {
        #if DEBUG
        let step = inDebug
        #endif
        return try corpus().enumerated().filter { $0.offset % step == 0 }.map(\.element)
    }

    /// The time for one line, so that the marks do not depend on how busy the machine is.
    static let patience = 5000.0

    /// What differs from the marks and words that are expected.
    func fault() -> String? {
        let marks = StepChecker(milliseconds: Page.patience).check(lines), found = Page.letters(marks)
        let texts = marks.compactMap { $0 }.flatMap { [$0.hint, $0.correction, $0.note, $0.kind?.title].compactMap { $0 } }
        if found != self.marks { return "\(text) gives \(found), not \(self.marks): \(texts.joined(separator: " / "))" }
        if let words, !texts.contains(where: { $0.contains(words) }) { return "\(text) says \(texts), not \(words)" }
        return oddWording(marks)
    }

    /// A text that looks broken, whatever it says.
    func oddWording(_ marks: [CheckMark?]) -> String? {
        zip(marks, lines).lazy.compactMap { mark, line in mark.flatMap { Wording.fault($0, line: line.latex, page: text) } }.first.map { "\(text): \($0)" }
    }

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
    for fault in pages.compactMap({ $0.fault() }) { XCTFail(fault, file: file, line: line) }
}
