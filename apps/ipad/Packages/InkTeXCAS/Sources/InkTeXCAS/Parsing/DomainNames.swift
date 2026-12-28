import Foundation

/// The ways to say that a line is about a domain: `D(f) = [3, \infty)`, `\text{dom} f = \ldots`, `D_{f} = x \geq 3`.
enum DomainNames {
    private static let letters: Set<String> = ["D", "\\mathbb{D}", "\\mathcal{D}"], words: Set<String> = ["\"dom", "\"domain", "\"domain of definition", "\"definition set"]

    /// The same line with `D_{f} = \ldots` in front of a set, and with `\text{domain}:` in front of a condition.
    static func normal(_ tokens: [String], _ context: NameContext) -> [String] {
        if let text = tokens.first, text.hasPrefix("\"domain "), case let rest = "\"" + text.dropFirst(8), exceptions([rest] + tokens.dropFirst()) != nil { return ["\"domain", ":", rest] + tokens.dropFirst() }
        guard let first = tokens.first, letters.contains(first) || words.contains(first), let end = tokens.prefix(8).firstIndex(where: { $0 == "=" || $0 == ":" }), end > 0, end + 1 < tokens.count else { return tokens }
        let isLetter = letters.contains(first), isEqual = tokens[end] == "=", rest = Array(tokens[(end + 1)...])
        guard let name = function(Array(tokens[1..<end]), context) else { return tokens }
        let relations = rest.compactMap { Relation(rawValue: $0) }, isCondition = !relations.isEmpty && relations.allSatisfy { $0.isInequality || $0 == .unequal } && rest[0] != "\\{"
        if isCondition {
            // D = 36-4c > 0 is a discriminant, and D: 3x > 9 may be the fourth exercise.
            let isAnswer = rest.count > 1 && context.functions.values.contains(rest[0]) && Relation(rawValue: rest[1]) != nil
            let isAbout = !isLetter || (isEqual || name.isEmpty ? !context.functions.isEmpty && (isAnswer || !isEqual) : true)
            return isAbout ? ["\"domain", ":"] + rest : tokens
        }
        guard isEqual || !isLetter && !name.isEmpty else { return tokens }
        return [isLetter ? first : "D"] + (name.isEmpty ? [] : ["_", "{"] + name + ["}"]) + ["="] + rest
    }

    /// What the domain belongs to: nothing for `D` alone, `f` for `D_{f}`, `D(f)` and `Df`.
    private static func function(_ tokens: [String], _ context: NameContext) -> [String]? {
        if tokens.isEmpty { return [] }
        if tokens[0] == "_" { return tokens.dropFirst().filter { $0 != "{" && $0 != "}" } }
        let name = tokens.count == 3 && tokens[0] == "(" && tokens[2] == ")" ? tokens[1] : tokens.count == 1 ? tokens[0] : ""
        return context.functions[name] != nil || ["f", "g", "h", "y"].contains(name) ? [name] : nil
    }

    /// The function in `D_{f}`, or an empty text for `D` alone. `nil` if this is no domain.
    static func function(of name: String) -> String? {
        for letter in letters {
            if name == letter { return "" }
            if name.hasPrefix(letter + "_{") { return String(name.dropFirst(letter.count + 2).dropLast()) }
        }
        return nil
    }

    /// `D_{f} = [3, \infty)`
    static func isDomain(_ claim: Claim) -> Bool {
        guard case .member(let side, _, false) = claim else { return false }
        return side.expr.name.flatMap(function) != nil
    }

    private static let exceptions: Set<String> = ["all real numbers except", "all real numbers except for", "all reals except", "all reals except for", "all real numbers but", "all real numbers without", "all numbers except", "every real number except", "all x except", "any real number except", "all values except", "all except", "everything except", "r except"]

    /// The numbers behind `\text{all real numbers except }`.
    static func exceptions(_ tokens: [String]) -> [String]? {
        guard let first = tokens.first, first.first == "\"", tokens.count > 1, exceptions.contains(String(first.dropFirst())) else { return nil }
        var rest = Array(tokens.dropFirst())
        if rest.count > 2, ExpressionParser.isName(rest[0]), rest[1] == "=" { rest.removeFirst(2) }
        return rest.map { $0.first == "\"" && Words.and.contains(String($0.dropFirst())) ? "," : $0 }
    }
}
