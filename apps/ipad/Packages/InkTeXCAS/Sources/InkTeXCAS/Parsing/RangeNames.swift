import Foundation

/// The ways to say what values a function has: `W = [1, \infty)`, `W_{f}`, `R(f)`, `\text{Range: }y \geq 1`.
enum RangeNames {
    private static let letters: Set<String> = ["W", "R", "\\mathbb{W}"], words: Set<String> = ["\"range", "\"range of f", "\"image", "\"im", "\"ran", "\"rng"]

    /// The same line with `W = \ldots` or `W_{f} = \ldots` in front of a set.
    static func normal(_ tokens: [String], _ context: NameContext) -> [String] {
        guard let first = tokens.first, letters.contains(first) || words.contains(first), !context.functions.isEmpty || first != "R", let end = tokens.prefix(8).firstIndex(where: { $0 == "=" || $0 == ":" }), end > 0, end + 1 < tokens.count else { return tokens }
        let inner = tokens[1..<end].filter { !["_", "{", "}", "(", ")"].contains($0) }, rest = withoutCalls(Array(tokens[(end + 1)...]))
        guard inner.isEmpty || inner.count == 1 && (context.functions[inner[0]] != nil || ["f", "g", "h", "y"].contains(inner[0])), first != "W" || tokens[end] == ":" || end > 1 else { return tokens }
        let name = ["W"] + (inner.isEmpty ? [] : ["_", "{"] + inner + ["}"])
        let relations = rest.indices.filter { Relation(rawValue: rest[$0]) != nil }
        if rest[0] != "\\{", let at = relations.first {
            // \text{Range: }y \geq 1
            guard relations.allSatisfy({ Relation(rawValue: rest[$0])!.isInequality || rest[$0] == "\\neq" }) else { return tokens }
            return at > 0 && rest.contains("y") ? name + ["=", "\\{", "y", "|"] + rest + ["\\}"] : tokens
        }
        return ["[", "(", "\\{", "\\mathbb{R}", "\\left[", "\\left(", "\\lbrack", "]", "\\left]", "\\rbrack"].contains(rest[0]) ? name + ["="] + rest : tokens
    }

    /// `y \geq 1` for `f(x) \geq 1`
    private static func withoutCalls(_ tokens: [String]) -> [String] {
        guard let at = tokens.indices.dropLast(3).first(where: { ["f", "g", "h"].contains(tokens[$0]) && tokens[$0 + 1] == "(" && tokens[$0 + 3] == ")" }) else { return tokens }
        return tokens[..<at] + ["y"] + tokens[(at + 4)...]
    }

    /// The function in `W_{f}`, or an empty text for `W` alone. `nil` if this is no range.
    static func function(of name: String) -> String? {
        for letter in letters {
            if name == letter { return "" }
            if name.hasPrefix(letter + "_{") { return String(name.dropFirst(letter.count + 2).dropLast()) }
        }
        return nil
    }
}
