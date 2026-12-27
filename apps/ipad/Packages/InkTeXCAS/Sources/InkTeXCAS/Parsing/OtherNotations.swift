import Foundation

/// Notations of other countries and other books, put into the usual one where the page leaves no doubt:
/// `C_{5}^{2}`, `5\text{ choose }2`, `\partial_{x}(x^{2}y)`, `D_{x}(x^{2})` and `f^{iv}(x)`.
struct OtherNotations {
    private let tokens: [String]
    private let context: NameContext

    static func plain(_ tokens: [String], _ context: NameContext) -> [String] {
        guard tokens.contains(where: { ["_", "^"].contains($0) || $0.first == "\"" }) else { return tokens }
        let reader = OtherNotations(tokens: tokens, context: context), hasCombinations = reader.hasCombinations
        var result: [String] = [], i = 0
        while i < tokens.count {
            if let (new, end) = reader.derivative(i) ?? reader.fourth(i) ?? reader.chosen(i) ?? reader.arrangement(i) ?? (hasCombinations ? reader.combination(i) : nil) {
                result += new
                i = end
            } else {
                result.append(tokens[i])
                i += 1
            }
        }
        return result
    }

    // MARK: Counting

    private static func binomial(_ n: [String], _ k: [String]) -> [String] { ["\\binom", "{"] + n + ["}", "{"] + k + ["}"] }

    /// `5\text{ choose }2`, `5\text{ über }2`, `5\text{ nCr }2` and `\text{nCr}(5,2)`
    private func chosen(_ i: Int) -> ([String], Int)? {
        let words = ["\"choose", "\"über", "\"ueber", "\"ncr"]
        if tokens[i] == "\"ncr", i + 1 < tokens.count, tokens[i + 1] == "(", let end = tokens[i...].firstIndex(of: ")") {
            let parts = tokens[(i + 2)..<end].flatMap { $0.split(separator: ",").map(String.init) }
            return parts.count == 2 && parts.allSatisfy(Self.isCount) ? (Self.binomial([parts[0]], [parts[1]]), end + 1) : nil
        }
        guard i + 2 < tokens.count, words.contains(tokens[i + 1]), Self.isCount(tokens[i]), Self.isCount(tokens[i + 2]), i == 0 || !["^", "_", "\\frac"].contains(tokens[i - 1]) else { return nil }
        return (Self.binomial([tokens[i]], [tokens[i + 2]]), i + 3)
    }

    private static func isCount(_ token: String) -> Bool { Int(token) != nil || ["n", "k", "m", "r", "N", "K"].contains(token) }

    /// What stands in `_{5}` or `^{2}`, and where it ends.
    private func script(_ sign: String, _ i: Int) -> ([String], Int)? {
        guard i + 1 < tokens.count, tokens[i] == sign else { return nil }
        guard tokens[i + 1] == "{" else { return ([tokens[i + 1]], i + 2) }
        guard let end = tokens[(i + 2)...].firstIndex(of: "}"), end > i + 2, end < i + 7 else { return nil }
        return (Array(tokens[(i + 2)..<end]), end + 1)
    }

    /// The numbers of `C_{5}^{2}` or `C^{5}_{2}`: the larger one is the number of things to choose from, and `n` comes before `k`.
    private func pair(_ i: Int) -> (n: [String], k: [String], end: Int)? {
        guard let first = script("_", i + 1) ?? script("^", i + 1), let second = script(tokens[i + 1] == "_" ? "^" : "_", first.1) else { return nil }
        let (a, b) = (first.0, second.0)
        guard (a + b).allSatisfy({ Self.isCount($0) || $0 == "+" || $0 == "-" }) else { return nil }
        if a.count == 1, b.count == 1, let p = Int(a[0]), let q = Int(b[0]) { return max(p, q) > 2 && max(p, q) < 200 ? (p >= q ? a : b, p >= q ? b : a, second.1) : nil }
        let isTurned = !a.contains("n") && b.contains("n")
        guard a.contains("n") != b.contains("n") else { return nil }
        return (isTurned ? b : a, isTurned ? a : b, second.1)
    }

    /// Whether every `C` of the line has two numbers, and none is a constant or a point of the page: `C_{3}^{2}` may also be a square.
    private var hasCombinations: Bool {
        let places = tokens.indices.filter { tokens[$0] == "C" }
        // C_{3}^{2}(3) is a value of a function.
        func hasArgument(_ end: Int) -> Bool { end + 2 < tokens.count && tokens[end] == "(" && Int(tokens[end + 1]) != nil && tokens[end + 2] == ")" && (end + 3 == tokens.count || tokens[end + 3] != "^") }
        return !places.isEmpty && places.allSatisfy { pair($0).map { !hasArgument($0.end) } == true } && !context.hasConstants
    }

    private func combination(_ i: Int) -> ([String], Int)? {
        guard tokens[i] == "C", let (n, k, end) = pair(i) else { return nil }
        return (Self.binomial(n, k), end)
    }

    /// `A_{5}^{2} = 20`, `V_{5}^{2} = 20`, `P_{5}^{2} = 20`: here the order counts. As these letters mean many things, the value has to fit.
    private func arrangement(_ i: Int) -> ([String], Int)? {
        guard ["A", "V", "P"].contains(tokens[i]), let (n, k, end) = pair(i), let all = Int(n[0]), let some = Int(k[0]), some < 8, tokens.count > end + 1, tokens[end] == "=" else { return nil }
        let factors = ((all - some + 1)...all).map(String.init), value = factors.reduce(1.0) { $0 * Double($1)! }
        guard Double(tokens[end + 1]) == value || tokens[(end + 1)...].starts(with: factors.reversed().prefix(2).joined(separator: " \\cdot ").split(separator: " ").map(String.init)) else { return nil }
        return (factors.reversed().flatMap { [$0, "\\cdot"] }.dropLast(), end)
    }

    // MARK: Derivatives

    /// `\partial_{x}`, `\partial_{x}^{2}`, `\partial_{xy}` and `D_{x}` as `\frac{\partial}{\partial x}` and so on.
    private func derivative(_ i: Int) -> ([String], Int)? {
        let isPartial = tokens[i] == "\\partial"
        guard isPartial || tokens[i] == "D" && !context.variables.contains(where: { $0.first == "D" }), let (names, close) = script("_", i + 1), (1...3).contains(names.count), names.allSatisfy(["x", "y", "z", "t", "s", "r", "u", "v", "w", "\\theta", "\\phi", "\\varphi"].contains) else { return nil }
        var all = names, end = close
        if names.count == 1, let (power, after) = script("^", close), power.count == 1, let n = Int(power[0]), n > 1, n < 5 { (all, end) = (Array(repeating: names[0], count: n), after) }
        guard end < tokens.count else { return nil }
        // D_{x} may be a coordinate of the point D.
        guard isPartial || ["(", "["].contains(tokens[end]) && tokens[end...].contains(names[0]) else { return nil }
        let sign = isPartial ? "\\partial" : "d"
        var below: [String] = [], at = all.count - 1
        while at >= 0 {
            let count = all[...at].reversed().prefix { $0 == all[at] }.count
            below += [sign, all[at]] + (count > 1 ? ["^", "{", String(count), "}"] : [])
            at -= count
        }
        let above = [sign] + (all.count > 1 ? ["^", "{", String(all.count), "}"] : [])
        // \partial_{x}f as \frac{\partial f}{\partial x}
        let isPlain = ExpressionParser.isLetter(tokens[end]) && (end + 1 == tokens.count || !["(", "_", "^", "\\prime"].contains(tokens[end + 1]))
        return (["\\frac", "{"] + above + (isPlain ? [tokens[end]] : []) + ["}", "{"] + below + ["}"], isPlain ? end + 1 : end)
    }

    /// `f^{iv}(x)` as `f^{(4)}(x)`
    private func fourth(_ i: Int) -> ([String], Int)? {
        guard ["f", "g", "h", "y", "u"].contains(tokens[i]) || context.functions[tokens[i]] != nil, let (content, end) = script("^", i + 1), end < tokens.count, ["(", "="].contains(tokens[end]),
              [["i", "v"], ["I", "V"], ["(", "i", "v", ")"], ["(", "I", "V", ")"], ["\"iv"]].contains(content) else { return nil }
        return ([tokens[i], "^", "{", "(", "4", ")", "}"], end)
    }
}
