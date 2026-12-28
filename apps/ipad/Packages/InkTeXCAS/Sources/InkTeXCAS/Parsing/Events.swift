import Foundation

/// `P(A\cap B)`, `P(X=2)`, `E(X^{2})` and `V(\text{cone})` are numbers with long names: what stands in the brackets is not worked out.
enum Events {
    private static let marks: Set<String> = ["\\cap", "\\cup", "\\setminus", "|", "\\mid", "\\land", "\\wedge", "\\lor", "\\vee", "\\neg"]
    private static let probabilities = [["P", "r"], ["P"], ["p"], ["\\Pr"], ["\\mathbb{P}"]]
    private static let moments = [["V", "a", "r"], ["C", "o", "v"], ["S", "D"], ["E"], ["V"], ["\"var"], ["\"cov"], ["\"sd"], ["\\mathbb{E}"], ["\\mathbb{V}"], ["\\sigma"]]
    private static let first = Set((probabilities + moments).map { $0[0] })

    /// The tokens with every such quantity as a single name.
    static func named(_ tokens: [String]) -> [String] {
        guard tokens.count > 3, tokens.contains(where: { first.contains($0) || $0.first == "\"" }), tokens.contains("(") || tokens.contains("[") || tokens.contains("\\{") else { return tokens }
        var result: [String] = [], i = 0
        while i < tokens.count {
            if result.last != "_", result.last != "^", let end = end(tokens, at: i) {
                result.append("\\event{" + written(tokens[i...end]) + "}")
                i = end + 1
            } else {
                result.append(tokens[i])
                i += 1
            }
        }
        return result
    }

    /// The closing bracket of a quantity that starts here.
    private static func end(_ tokens: [String], at start: Int) -> Int? {
        // V(\text{cone}), but x(\text{given}) is a remark.
        if start + 3 < tokens.count, tokens[start].count == 1, tokens[start].first!.isUppercase, tokens[start + 1] == "(", tokens[start + 3] == ")", tokens[start + 2].first == "\"" {
            if case .remark = Words.role(String(tokens[start + 2].dropFirst())) { return nil }
            return start + 3
        }
        guard first.contains(tokens[start]) else { return nil }
        func open(_ names: [[String]]) -> Int? {
            guard let name = names.first(where: { tokens[start...].starts(with: $0) }) else { return nil }
            var i = start + name.count
            // P_{B}(A)
            if i + 1 < tokens.count, tokens[i] == "_" { i = tokens[i + 1] == "{" ? (tokens[i...].firstIndex(of: "}") ?? i) + 1 : i + 2 }
            return i < tokens.count && ["(", "[", "\\{"].contains(tokens[i]) ? i : nil
        }
        let isProbability = probabilities.contains { $0[0] == tokens[start] }
        guard let open = open(isProbability ? probabilities : moments), let close = ["(": ")", "[": "]", "\\{": "\\}"][tokens[open]] else { return nil }
        var depth = 0
        for i in open..<tokens.count {
            if tokens[i] == tokens[open] { depth += 1 }
            if tokens[i] == close { depth -= 1 }
            if depth == 0 { return (isProbability ? isEvent : isVariable)(tokens[(open + 1)..<i]) ? i : nil }
        }
        return nil
    }

    /// Something that is no number and no variable: `X=2`, `A\cap B`, `\text{red}`, `\{1,2\}`. One bar is a condition, two are an absolute value.
    private static func isEvent(_ inside: ArraySlice<String>) -> Bool {
        guard inside.count < 40 else { return false }
        if inside.contains(where: { $0.first == "\"" || $0 == "\\{" }) || isLetter(inside) { return true }
        // P(2|4) is a point.
        guard inside.contains(where: ExpressionParser.isName) else { return false }
        let found = inside.filter(marks.contains)
        return !found.isEmpty && !(found.allSatisfy { $0 == "|" } && found.count > 1) || inside.contains { Relation(rawValue: $0) != nil }
    }

    /// `A`, `+` and `\bar{X}`, but `P(x)` and `P(X)` are polynomials, and `P(V)` is more likely the pressure for a volume.
    private static func isLetter(_ inside: ArraySlice<String>) -> Bool {
        let text = inside.joined()
        if ChanceParser.testResult(text) != nil { return true }
        var name = text
        for end in ["\\prime", "^{\\prime}", "^{c}", "^{C}", "^c", "^{\\complement}"] where name.hasSuffix(end) { name.removeLast(end.count) }
        for bar in ["\\bar{", "\\overline{"] where name.hasPrefix(bar) && name.hasSuffix("}") { name = String(name.dropFirst(bar.count).dropLast()) }
        return name.count == 1 && name.first!.isUppercase && (name != text || "ABCDEFGH".contains(name))
    }

    /// `X`, `X^{2}`, `2X+1`: something with a random variable.
    private static func isVariable(_ inside: ArraySlice<String>) -> Bool { inside.contains { ["X", "Y", "Z", "\\bar{X}"].contains($0) } }

    /// The tokens as LaTeX again.
    private static func written(_ tokens: ArraySlice<String>) -> String {
        tokens.reduce(into: "") { text, token in
            if token.first == "\"" { return text += "\\text{\(text.isEmpty ? token.dropFirst().capitalized : String(token.dropFirst()))}" }
            let isCommand = text.last?.isLetter == true && text.lastIndex(of: "\\").map { text[text.index(after: $0)...].allSatisfy(\.isLetter) } == true
            text += (isCommand && token.first?.isLetter == true ? " " : "") + token
        }
    }
}
