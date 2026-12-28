import Foundation

/// Equations that are called A and B: `A:\ 2x+y = 5` and `x-y = 1 \quad (B)`, and what is done with them in `A+B:\ 3x = 6` or `3x = 6 \quad (A+B)`.
enum LetteredEquations {
    /// The letters in `A`, `(A)+(B)`, `A-2B` or `3\cdot A+B`
    private static func letters(_ tokens: ArraySlice<String>) -> [String]? {
        guard !tokens.isEmpty, tokens.count < 14 else { return nil }
        let parts = tokens.split(omittingEmptySubsequences: false) { $0 == "+" || $0 == "-" }.map { part in part.filter { !["(", ")", "\\cdot", "\\times"].contains($0) } }
        let names = parts.compactMap { part -> String? in
            guard let name = part.last, name.utf8.count == 1, ExpressionParser.isLetter(name), part.count == 1 || part.count == 2 && ExpressionParser.isNumber(part[0]) else { return nil }
            return name
        }
        return names.count == parts.count && Set(names).count == names.count ? names : nil
    }

    /// Where `\quad (A)` or `(A+B)` starts behind an equation. Next to a number it is a factor, unless the letters are names or the first one appears where names are usual.
    private static func end(_ tokens: [String], _ known: Set<String>) -> (start: Int, names: [String])? {
        guard tokens.last == ")", let relation = tokens.firstIndex(where: { Relation(rawValue: $0) != nil }) else { return nil }
        var depth = 0, start = tokens.count
        for i in tokens.indices.reversed() {
            if tokens[i] == ")" { depth += 1 } else if tokens[i] == "(" { depth -= 1 }
            if depth == 0, tokens[i] == "(" { start = i } else if depth == 0, tokens[i] != "+", tokens[i] != "-" { break }
        }
        guard start > relation + 1, start < tokens.count, let names = letters(tokens[start...]) else { return nil }
        let before = tokens[start - 1], isKnown = known.isSuperset(of: names)
        guard names.allSatisfy({ $0.first!.isUppercase }) || isKnown && before == "\\quad" else { return nil }
        let isFirst = names.count == 1 && "ABCDE".contains(names[0]) && !tokens[..<start].contains(names[0]) && Set(tokens[..<relation].filter(ExpressionParser.isName)).count > 1
        guard before == "\\quad" || ExpressionParser.isNumber(before) && (isKnown || isFirst) else { return nil }
        return (before == "\\quad" ? start - 1 : start, names)
    }

    /// `A` for `(A)\ 2x+y = 5`. With one letter in it, `(A)\ x = 2` may be an answer to choose.
    private static func start(_ tokens: [String]) -> String? {
        guard tokens.count > 6, tokens[0] == "(", tokens[2] == ")", "ABCDE".contains(tokens[1]), !tokens[3...].contains(tokens[1]), let relation = tokens.firstIndex(where: { Relation(rawValue: $0) != nil }), relation > 3, ExpressionParser.isNumber(tokens[3]) || ExpressionParser.isName(tokens[3]) || tokens[3] == "-",
              Set(tokens[3...].filter(ExpressionParser.isName)).count > 1 else { return nil }
        return tokens[1]
    }

    /// `A` for `2x+y = 5 \quad (A)` and for `(A)\ 2x+y = 5`
    static func name(_ tokens: [String], _ known: Set<String>) -> String? {
        if let names = end(tokens, known)?.names { return names.count == 1 ? names[0] : nil }
        return start(tokens)
    }

    /// Without names behind the equation, and with `(1)+(2):` for `A+B:`, which says that the line comes from two others.
    static func plain(_ tokens: [String], _ known: Set<String>) -> [String] {
        if let start = end(tokens, known)?.start { return Array(tokens[..<start]) }
        if start(tokens) != nil { return Array(tokens[3...]) }
        guard known.count > 1, let relation = tokens.firstIndex(where: { Relation(rawValue: $0) != nil }) else { return tokens }
        // A+B:\ 3x = 6, or (A)+(B)\ 3x = 6 without a colon
        let brackets = tokens[..<relation].lastIndex(of: ")").map { $0 + 1 }, end = tokens[..<relation].firstIndex(of: ":") ?? brackets.flatMap { tokens[0] == "(" && $0 > 6 && $0 < relation ? $0 : nil }
        guard let end, let names = letters(tokens[..<end]), names.count > 1, known.isSuperset(of: names) else { return tokens }
        return ["(", "1", ")", "+", "(", "2", ")", ":"] + tokens[(tokens[end] == ":" ? end + 1 : end)...]
    }
}
