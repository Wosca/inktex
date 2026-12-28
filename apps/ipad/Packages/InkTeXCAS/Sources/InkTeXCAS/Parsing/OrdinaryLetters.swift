import Foundation

/// `e` may be a length and `i` an interest rate. The line that says so counts for the page.
enum OrdinaryLetters {
    private static let sides: Set<String> = ["a", "b", "c", "d", "f", "g", "h", "l", "m", "p", "q", "r", "s"]

    /// `e^{2} = a^{2}-b^{2}`, `e^{2} = 25-9`: the square of a length, not of Euler's number. A page with `e^{x}` or a logarithm knows only the latter.
    static func isLength(_ tokens: [String], _ context: NameContext) -> Bool {
        guard tokens.contains("e"), !context.hasEuler, !context.variables.contains("e"), tokens.contains("="), !tokens.contains(where: { other.contains($0) || $0.first == "\"" }) else { return false }
        // Every power is a square, or half of one in a root.
        for i in tokens.indices where tokens[i] == "^" { guard i + 1 < tokens.count, tokens[i + 1] == "2" || tokens[(i + 1)...].starts(with: ["{", "2", "}"]) else { return false } }
        let places = tokens.indices.filter { tokens[$0] == "e" }, squares = places.filter { $0 + 1 < tokens.count && tokens[$0 + 1] == "^" }
        guard !squares.isEmpty else { return false }
        let letters = Set(tokens.filter(ExpressionParser.isName)).subtracting(["e"])
        if !letters.isEmpty {
            // e^{2} = a^{2}-b^{2}, d^{2} = e^{2}+c^{2}
            return letters.isSubset(of: sides) && tokens.indices.contains { letters.contains(tokens[$0]) && $0 + 1 < tokens.count && tokens[$0 + 1] == "^" } && (tokens.contains("+") || tokens.contains("-"))
        }
        guard squares.count == 1, places.count == 1, let size = size(tokens, context) else { return false }
        // e^{2} = 7.39 and the slip e^{2} = 2\cdot 2.72
        if abs(size - 7.389) < 0.15 || abs(size - 5.4366) < 0.05 { return false }
        let isCalculation = tokens.filter { ["+", "-", "^"].contains($0) }.count > 1
        return size > 0 && (isCalculation || abs(size - 7.389) > 1.1)
    }

    /// The lengths in `e^{2} = a^{2}-b^{2}` and the rate in `1+i`, which are positive
    static func sizes(_ line: Line, _ latex: String) -> Set<String> {
        guard latex.contains("e") || latex.contains("+i") else { return [] }
        let names = line.steps.flatMap(\.claim.exprs).variables
        if names.contains("i"), latex.contains("1+i") { return ["i"] }
        return names.contains("e") && names.isSubset(of: sides.union(["e"])) && latex.contains("^") ? names : []
    }

    private static let other: Set<String> = ["\\ln", "\\log", "\\lg", "\\exp", "\\lim", "\\int", "\\sum", "\\prod", "\\sin", "\\cos", "\\tan", "\\prime", "\\infty", "\\pi", "\\approx"]

    /// 16 for `e^{2}+9 = 25`
    private static func size(_ tokens: [String], _ context: NameContext) -> Double? {
        var context = context
        context.variables.insert("e")
        var parser = LineParser(context: context, reading: [])
        guard let chain = (try? parser.claim(tokens))?.0.chain, chain.exprs.count > 1, chain.exprs.count == chain.sides.count, let i = chain.exprs.firstIndex(where: { $0.depends(on: "e") }) else { return nil }
        let k = i == 0 ? 1 : i - 1
        func gap(_ e: Expr) -> Double {
            var env = Env()
            return (chain.exprs[i].replacing("e", with: e) - chain.exprs[k]).lanes(&env).v[0]
        }
        let (none, one) = (gap(.zero), gap(.one))
        return none.isFinite && one.isFinite && none != one ? none / (none - one) : nil
    }

    /// `1000(1+i)^{2} = 1102.5`, `K_{n} = K_{0}(1+i)^{n}`: money grows, and `i` is no imaginary unit.
    static func isRate(_ tokens: [String], _ context: NameContext) -> Bool {
        guard tokens.contains("i"), !context.hasImaginary, !context.variables.contains("i"), !tokens.contains("z"), !tokens.contains("w"), !tokens.contains("\\pi"), !tokens.contains("e") else { return false }
        let places = tokens.indices.filter { tokens[$0] == "i" }
        guard places.allSatisfy({ i in i > 2 && Array(tokens[(i - 2)..<i]) == ["1", "+"] && ["(", "{", "="].contains(tokens[i - 3]) }) || places == [tokens.count - 1] && tokens.suffix(3) == ["1", "+", "i"] else { return false }
        let letters = Set(tokens.filter(ExpressionParser.isName)).subtracting(["i", "n", "k", "t"])
        // q = 1+i
        if !letters.isEmpty { return letters.isSubset(of: ["K", "C", "P", "A", "F", "B", "S", "R", "V", "q", "r"]) && (letters.contains("q") || tokens.contains("^")) }
        guard places.count == 1, tokens.contains("="), !tokens.contains("n"), let rate = rate(tokens, context) else { return false }
        let hasAmount = tokens.contains { Double($0.replacingOccurrences(of: ",", with: ".")).map { $0 >= 10 } ?? false }, hasDecimals = tokens.contains { $0.contains(".") || $0.contains(",") && $0.count > 1 }
        return rate > 0 && rate < 1 && (hasAmount || hasDecimals)
    }

    /// 0.05 for `1000(1+i)^{2} = 1102.5`
    private static func rate(_ tokens: [String], _ context: NameContext) -> Double? {
        var context = context
        context.variables.insert("i")
        var parser = LineParser(context: context, reading: [])
        guard let chain = (try? parser.claim(tokens))?.0.chain, chain.exprs.count == 2, chain.sides.count == 2 else { return nil }
        func gap(_ x: Double) -> Double {
            var env = Env()
            return (chain.exprs[0] - chain.exprs[1]).replacing("i", with: .decimal(Rational(x, places: 6) ?? .zero, places: 6)).lanes(&env).v[0]
        }
        var (low, high) = (0.0, 1.0)
        guard gap(low) * gap(high) < 0 else { return nil }
        for _ in 0..<18 { let middle = (low + high) / 2; if gap(low) * gap(middle) <= 0 { high = middle } else { low = middle } }
        return (low + high) / 2
    }
}
