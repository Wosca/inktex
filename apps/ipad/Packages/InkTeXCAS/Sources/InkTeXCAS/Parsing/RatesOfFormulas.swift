import Foundation

/// `\frac{dy}{dx}4\cos x = -4\sin x`: many write `\frac{dy}{dx}` in front of a function where `\frac{d}{dx}` is meant.
/// Without a `y` in the line or above it, there is nothing else it could be, but `\frac{dy}{dx}x^{2} = 3` may still be an equation for `y`.
struct RatesOfFormulas {
    private(set) var tokens: [String]
    /// What to know about it, if some `\frac{dy}{dx}` was read as `\frac{d}{dx}`.
    private(set) var note: String?

    private static let starts: Set<String> = ["\\Rightarrow", "\\Leftrightarrow", "\\therefore", "\\rightarrow", "\\because", ",", ";", "\\quad"]

    init(_ tokens: [String], _ context: NameContext, _ reading: Reading, _ seen: inout Reading) {
        self.tokens = tokens
        guard tokens.count > 6, tokens.contains("d") else { return }
        for i in tokens.indices.reversed() where i == 0 || Relation(rawValue: tokens[i - 1]) != nil || Self.starts.contains(tokens[i - 1]) {
            guard let rate = Self.rate(tokens, i), Self.isOnlyRate(rate.name, tokens), let body = Self.body(tokens, rate) else { continue }
            // y = 4\cos x above \frac{dy}{dx}4\cos x: the formula is that of y.
            var isKnown = context.functions[rate.name] != nil || context.dependent.contains(rate.name) || context.letters.contains(rate.name)
            if isKnown, let formula = context.formulas[rate.name] {
                var other: Reading = []
                if let own = try? ExpressionParser.parse(Array(tokens[body]), context: context, reading: reading, seen: &other), own == formula || own.neat == formula.neat { isKnown = false }
            }
            seen.insert(isKnown ? .rateIsOperator : .rateIsFactor)
            guard isKnown ? reading.contains(.rateIsOperator) : !reading.contains(.rateIsFactor) else { continue }
            self.tokens.replaceSubrange(i..<rate.end, with: ["\\frac", "{", "d"] + rate.power + ["}", "{", "d", rate.letter] + rate.power + ["}"])
            let power = rate.power.joined()
            note = "In front of a function, write $\\frac{d\(power)}{d\(rate.letter)\(power)}$. $\\frac{d\(power)\(rate.name)}{d\(rate.letter)\(power)}$ is the derivative of $\(rate.name)$."
        }
    }

    private typealias Rate = (name: String, letter: String, power: [String], end: Int)

    /// Whether `y` only stands in `\frac{dy}{dx}` in front of a formula and in `\frac{dy}{dx} =` on its own.
    private static func isOnlyRate(_ name: String, _ tokens: [String]) -> Bool {
        let rates = tokens.indices.filter { $0 == 0 || Relation(rawValue: tokens[$0 - 1]) != nil || starts.contains(tokens[$0 - 1]) }.compactMap { rate(tokens, $0) }.filter { $0.name == name }
        return tokens.filter { $0 == name }.count == rates.count && rates.allSatisfy { $0.end == tokens.count || Relation(rawValue: tokens[$0.end]) != nil || body(tokens, $0) != nil }
    }

    /// `\frac{dy}{dx}`, `\frac{d^{2}y}{dx^{2}}` and `dy/dx`
    private static func rate(_ tokens: [String], _ i: Int) -> Rate? {
        func isRate(_ name: String, _ letter: String) -> Bool { name != letter && name != "d" && letter != "d" && ExpressionParser.isName(name) && ExpressionParser.isName(letter) }
        func at(_ k: Int) -> String { i + k < tokens.count ? tokens[i + k] : "" }
        if at(0) == "d", at(2) == "/", at(3) == "d", isRate(at(1), at(4)) { return (at(1), at(4), [], i + 5) }
        guard at(0) == "\\frac", at(1) == "{", at(2) == "d" else { return nil }
        if at(4) == "}", at(5) == "{", at(6) == "d", at(8) == "}", isRate(at(3), at(7)) { return (at(3), at(7), [], i + 9) }
        for n in ["2", "3"] {
            for power in [["^", "{", n, "}"], ["^", n]] {
                let whole = ["\\frac", "{", "d"] + power + [at(3 + power.count), "}", "{", "d", at(7 + power.count)] + power + ["}"], end = i + whole.count
                if end <= tokens.count, Array(tokens[i..<end]) == whole, isRate(at(3 + power.count), at(7 + power.count)) { return (at(3 + power.count), at(7 + power.count), power, end) }
            }
        }
        return nil
    }

    /// The factors behind it, if they are a formula and not a place as in `\frac{dy}{dx}(2)`.
    private static func body(_ tokens: [String], _ rate: Rate) -> Range<Int>? {
        var end = rate.end, depth = 0
        while end < tokens.count {
            let token = tokens[end]
            if ExpressionParser.opening.contains(token) { depth += 1 } else if ExpressionParser.closing.contains(token) { depth -= 1 }
            if depth < 0 || depth == 0 && (["+", "-"].contains(token) || Relation(rawValue: token) != nil || starts.contains(token)) { break }
            end += 1
        }
        guard end > rate.end, case let first = tokens[rate.end], case let body = tokens[rate.end..<end], body.contains(rate.letter), !body.contains("d"), !body.contains("\\int"), !body.contains(where: { $0.first == "\"" }) else { return nil }
        if first == "(" || first == "[" {
            guard let last = tokens[rate.end..<end].firstIndex(of: first == "(" ? ")" : "]"), case let inside = tokens[(rate.end + 1)..<last], inside.contains(rate.letter), inside.count > 1 else { return nil }
            return rate.end..<end
        }
        return ExpressionParser.isNumber(first) || ExpressionParser.isName(first) || ["\\frac", "\\sqrt", "\\pi"].contains(first) || first.first == "\\" && Lexer.functionNames.contains(String(first.dropFirst())) ? rate.end..<end : nil
    }
}
