import Foundation
import XCTest
@testable import InkTeXCAS

/// What would look broken next to a line, or say nothing, whatever the mathematics is.
enum Wording {
    /// Everything that the checker writes on its own. Other commands are fine if they stand on the page.
    private static let commands: Set<String> = Set("""
        frac sqrt left right cdot times div pm mp approx equiv neq leq geq sim mid infty circ prime partial overline hat bar vec dot ddot overrightarrow \
        begin end text mathrm mathbf mathbb operatorname binom sum int prod lim to in quad setminus cup cap emptyset varnothing lfloor rfloor triangle cdots ldots Rightarrow \
        sin cos tan cot sec csc tg arcsin arccos arctan sinh cosh tanh arg ln log lg exp det gcd bmod pmod Re Im \
        pi alpha beta gamma delta epsilon varepsilon eta theta vartheta kappa lambda mu nu xi rho varrho sigma tau phi varphi chi psi omega \
        Gamma Delta Theta Lambda Phi Psi Sigma Omega
        """.split(separator: " ").map(String.init))

    /// The first thing that is off in the texts of a mark, for a line of a page with these lines.
    static func fault(_ mark: CheckMark, line: String, page: String) -> String? {
        for text in [mark.hint, mark.note].compactMap({ $0 }) {
            if let fault = fault(inText: text, page: page) { return "\(fault) in: \(text)" }
        }
        guard let correction = mark.correction else { return nil }
        if let fault = fault(inFormula: correction, page: page) { return "\(fault) in the correction \(correction)" }
        return plain(correction) == plain(line) ? "the correction is the line itself: \(correction)" : nil
    }

    static func fault(inText text: String, page: String = "") -> String? {
        let parts = text.components(separatedBy: "$")
        if parts.count % 2 == 0 { return "a formula without an end" }
        guard let last = text.last, ".?:".contains(last) else { return "no end of the sentence" }
        for (i, part) in parts.enumerated() {
            if i % 2 == 1 {
                if let fault = fault(inFormula: part, page: page) { return fault }
            } else {
                if part.contains(where: { "\\^_{}".contains($0) }) { return "LaTeX outside of a formula" }
                if part.isEmpty, i > 0, i + 1 < parts.count { return "two formulas without a word in between" }
            }
        }
        for i in stride(from: 1, to: parts.count - 2, by: 2) where [", not ", ", and here it is "].contains(parts[i + 1]) && plain(parts[i]) == plain(parts[i + 2]) {
            return "\(parts[i]) twice where two different things belong"
        }
        return nil
    }

    static func fault(inFormula formula: String, page: String = "") -> String? {
        if formula.allSatisfy(\.isWhitespace) { return "an empty formula" }
        if formula.contains("$") { return "a dollar sign" }
        var depth = 0, pairs = 0, rest = Substring(formula)
        while let c = rest.popFirst() {
            if c == "{" { depth += 1 } else if c == "}" { depth -= 1 }
            if depth < 0 { return "a brace too many" }
            guard c == "\\" else { continue }
            let name = String(rest.prefix { $0.isASCII && $0.isLetter })
            rest = rest.dropFirst(max(1, name.count))
            if name == "left" { pairs += 1 } else if name == "right" { pairs -= 1 }
            if pairs < 0 { return "\\right without \\left" }
            if !name.isEmpty, !commands.contains(name), !page.contains("\\" + name) { return "the unknown command \\\(name)" }
        }
        if depth > 0 { return "an open brace" }
        if pairs > 0 { return "\\left without \\right" }
        return ["--", "+-", "-+"].first { formula.contains($0) && !page.contains($0) }.map { "the signs \($0)" }
    }

    /// The same for two ways to write one formula: `\frac12\cdot x` and `\frac{1}{2}x`
    private static func plain(_ formula: String) -> String {
        var text = formula.filter { !$0.isWhitespace }
        for (old, new) in [("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"), ("\\left", ""), ("\\right", ""), ("\\,", ""), ("\\cdot", ""), ("\\times", "")] { text = text.replacingOccurrences(of: old, with: new) }
        text = text.replacingOccurrences(of: #"\\frac(\w)(\w)"#, with: #"\\frac{$1}{$2}"#, options: .regularExpression)
        text = text.replacingOccurrences(of: #"([\^_])\{(\w)\}"#, with: "$1$2", options: .regularExpression)
        return String(text.drop { $0 == "=" })
    }
}

final class WordingTests: XCTestCase {
    /// Every page of the tables is looked at like this in `PageTests` as well.
    func testTextsAreWellFormed() throws {
        for page in try Page.sample(every: 12, inDebug: 120) {
            let marks = StepChecker(milliseconds: Page.patience).check(page.lines)
            if let fault = page.oddWording(marks) { XCTFail(fault) }
        }
    }

    func testBrokenTextsAreFound() {
        for text in ["Check $2x: it is $4$.", "Check $\\frac{1}{2$ again.", "This is \\frac{1}{2}.", "It is $5$, not $5$.", "It is $\\frac12$, not $\\frac{1}{2}$.", "Take $\\pmi$ out.", "Here $x$$y$ is left.", "Check the sign",
                     "The value before is $7$, and here it is $7$.", "Write $\\left(x+1$ instead.", "Put $x+-2$ in.", "There is $ $ left."] {
            XCTAssertNotNil(Wording.fault(inText: text), text)
        }
        for text in ["Check $\\frac{8}{2}$: it is $4$, not $5$.", "The sign of $3$ changes.", "Is $x=2$ in $\\left(1,3\\right)$?", "Write $\\left\\{1,\\,2\\right\\}$ for both.", "The probability is at most $100\\%$."] {
            XCTAssertNil(Wording.fault(inText: text), text)
        }
        let mark = CheckMark(level: .wrong, hint: "Check $\\frac{8}{2}$ again.", correction: "x=\\frac{8}{2}")
        XCTAssertNotNil(Wording.fault(mark, line: "x = \\dfrac82", page: ""))
        XCTAssertNil(Wording.fault(mark, line: "x=5", page: ""))
    }
}
