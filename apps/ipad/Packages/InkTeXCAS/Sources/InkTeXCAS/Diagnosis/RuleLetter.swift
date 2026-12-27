import Foundation

extension Mistake {
    /// A rule with the letter of the page: `(t^{n})' = nt^{n-1}` instead of `(x^{n})' = nx^{n-1}` if `a` is differentiated by t.
    func about(_ letter: String, in a: Expr) -> Mistake {
        guard letter != "x", hint.contains("x"), !a.depends(on: "x") else { return self }
        var result = self
        result.hint = hint.components(separatedBy: "$").enumerated().map { i, part in i % 2 == 1 ? Self.renamed(part, letter) : part }.joined(separator: "$")
        return result
    }

    private static func renamed(_ formula: String, _ letter: String) -> String {
        // \frac{dx}{dt} is about the x of the page.
        guard !["dx", "x^{\\prime}", "\\dot{x}", "x("].contains(where: formula.contains) else { return formula }
        var result = "", isCommand = false
        for c in formula {
            isCommand = c == "\\" || isCommand && c.isLetter
            if !isCommand, c.isLetter, result.hasSuffix(letter), letter.hasPrefix("\\") { result += " " }
            result += c == "x" && !isCommand ? letter : String(c)
        }
        return result
    }
}
