import Foundation

/// Which other readings of the ink are worth a try. A recogniser that knows the rules of algebra likes to offer the right line for a wrong one,
/// so only signs that look alike count, not terms that come or go.
enum Misreading {
    /// Signs that look alike in handwriting. Digits stand first.
    private static let alike: [Set<String>] = [
        ["5", "S", "s"], ["1", "7"], ["6", "8"], ["0", "8"], ["0", "6"], ["3", "5"], ["5", "6"], ["5", "8"], ["4", "9"], ["7", "9"], ["8", "9"], ["2", "7"], ["-", "="], ["x", "z", "y"], ["1", "l", "I", "|", "/", "i", "!", ")", "("], ["2", "z", "Z", "\\alpha"], ["6", "b", "G"], ["9", "g", "q", "y", "a", "4"], ["0", "O", "o", "D", "\\theta", "\\sigma", "a", "6", "\\circ", "\\degree"],
        ["4", "y", "u", "H", "+"], ["3", "8", "B", "\\beta", "z", "\\epsilon", "E", "5"], ["8", "g", "\\delta", "S"], ["7", "T", "J", "?", ")", "\\rangle"],
        ["x", "X", "\\times", "\\chi", "n", "*", "\\cdot", "r", "k"], ["u", "v", "\\mu", "\\nu", "r", "w", "n", "\\upsilon"], ["n", "h", "\\eta", "m", "r", "\\pi"], ["a", "\\alpha", "d", "u", "o", "e", "q"],
        ["c", "C", "(", "<", "e", "L", "\\subset"], ["p", "P", "\\rho", "D"], ["w", "W", "\\omega", "m"], ["k", "K", "\\kappa", "h", "R"], ["t", "+", "f", "T", "\\tau"], ["i", "j", ";", "\\prime", "l"], ["e", "l", "\\ell", "\\epsilon", "2"],
        ["f", "F", "\\int", "\\phi", "p"], ["y", "\\gamma", "Y", "j", "v", "\\psi"], ["\\Delta", "A"], ["=", "\\equiv", "\\approx", ":"], ["<", "\\leq", "L"], [">", "\\geq"], ["U", "V", "\\cup"], ["N", "M"], ["q", "g"], ["\\lambda", "\\pi", "n"],
        ["(", "["], [")", "]"], ["\\cdot", ".", ","], ["+", "\\pm", "\\mp"], ["\\phi", "\\Phi", "\\varnothing", "\\emptyset"], ["r", "\\Gamma", "\\gamma"], ["s", "\\delta", "8"], ["b", "h", "\\hbar", "k"], ["P", "R", "D"], ["Q", "O", "0"],
    ]

    /// - Parameter isSlip: The line as it is read is a typical slip, so a digit that looks like another one is no reason to doubt it.
    static func isLikely(_ written: String, _ other: String, isSlip: Bool = false) -> Bool {
        guard let a = signs(written), let b = signs(other), a != b else { return Lexer.tokens(written) != Lexer.tokens(other) && signs(written) != nil && signs(written) == signs(other) }
        if a.count == b.count {
            let pairs = zip(a, b).filter { $0 != $1 }
            if isSlip, pairs.contains(where: { ExpressionParser.isNumber($0) && ExpressionParser.isNumber($1) }) { return false }
            return pairs.count <= 2 && pairs.allSatisfy { p, q in alike.contains { $0.contains(p) && $0.contains(q) } }
        }
        // A minus, a point or a prime is easily missed or seen where there is none.
        let (short, long) = a.count < b.count ? (a, b) : (b, a)
        guard long.count == short.count + 1, let at = long.indices.first(where: { $0 >= short.count || long[$0] != short[$0] }), long[(at + 1)...].elementsEqual(short[at...]) else { return false }
        return [".", ",", "\\prime", "\\cdot", "|", "\\ldots", "\\degree"].contains(long[at])
    }

    /// `3+4 = T` and `\frac{d}{dx}x^{3} = 3x^{z}`: whoever names a result writes the name first, so the letter may be a digit.
    static func endsInLetter(_ line: Line, _ latex: String) -> Bool {
        guard line.steps.count == 1, let chain = line.steps[0].claim.chain, chain.isEquation, chain.exprs.count == 2 else { return false }
        if let tokens = Lexer.tokens(latex), tokens.count > 3, tokens[tokens.count - 2] == "=", ExpressionParser.isName(tokens[tokens.count - 1]) { return chain.exprs.contains { $0.variables.isEmpty && $0.steps > 0 } }
        return chain.exprs[0].usesCalculus || chain.exprs[0].variables.isEmpty && chain.exprs[0].steps > 0
    }

    /// Every sign of a line, digits one by one. Where it stands, as an exponent or an index, is left out: `x2` may be `x^{2}`.
    private static func signs(_ latex: String) -> [String]? {
        Lexer.tokens(latex)?.flatMap { token -> [String] in
            if ["{", "}", "^", "_"].contains(token) { return [] }
            return ExpressionParser.isNumber(token) ? token.map(String.init) : [token]
        }
    }
}
