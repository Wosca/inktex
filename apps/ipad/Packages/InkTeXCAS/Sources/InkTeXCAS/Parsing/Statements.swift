import Foundation

/// What is drawn around a whole statement and between two of them.
enum Statements {
    /// Stands behind words with a colon in the middle of a line, until it is known what follows them.
    static let colon = "\":"

    /// `(x = 4)`, `\{x = 4, y = 2\}` without the brackets, `\mapsto x = 4` as a conclusion, and `x = 4 \text{ Check: }2\cdot 4 = 8` as two statements.
    static func plain(_ tokens: [String]) -> [String] {
        guard tokens.contains(where: isRelation) else { return tokens.filter { $0 != colon } }
        var tokens = parted(tokens)
        if tokens[0] == "\\mapsto" { tokens[0] = "\\Rightarrow" }
        while tokens.count > 3, ["\\leftarrow", "\\Leftarrow"].contains(tokens[tokens.count - 1]) { tokens.removeLast() }
        while tokens.count > 4, let first = tokens.first, ["(", "[", "{", "\\{"].contains(first), let end = close(tokens) {
            let inner = tokens[1..<end]
            // (x = 2): y = 7
            guard end + 1 == tokens.count || tokens[end + 1] == ":", isStatement(inner) else { break }
            tokens = Array(inner) + tokens[(end + 1)...] + (first == "(" && end + 1 == tokens.count && isNumberedValue(inner) ? ["\"rejected"] : [])
        }
        return tokens
    }

    private static func isRelation(_ token: String) -> Bool { Relation(rawValue: token) != nil }

    /// `x = 4, y = 2`, but not `x \mid x > 2` or a statement with its verdict.
    private static func isStatement(_ inner: ArraySlice<String>) -> Bool {
        var depth = 0, isFound = false
        for token in inner {
            if ExpressionParser.opening.contains(token) { depth += 1 } else if ExpressionParser.closing.contains(token) { depth -= 1 }
            if depth == 0, token == "|" || token == ":" || token.first == "\"" && !Words.conclusions.contains(String(token.dropFirst())) { return false }
            if depth == 0, isRelation(token) { isFound = true }
        }
        return isFound && inner.last.map { !isRelation($0) } == true
    }

    /// `x_{2} = -5`: in brackets, it stands there only because it came out as well.
    private static func isNumberedValue(_ inner: ArraySlice<String>) -> Bool {
        guard let first = inner.first, ExpressionParser.isName(first), inner.dropFirst().first == "_", let equals = inner.firstIndex(of: "=") else { return false }
        return !inner[(equals + 1)...].contains { ExpressionParser.isName($0) || isRelation($0) || [",", ";", "\\vee"].contains($0) }
    }

    /// Where the bracket at the start closes.
    private static func close(_ tokens: [String]) -> Int? {
        var depth = 0
        for (i, token) in tokens.enumerated() {
            if ExpressionParser.opening.contains(token) { depth += 1 } else if ExpressionParser.closing.contains(token) { depth -= 1 }
            if depth == 0 { return i }
        }
        return nil
    }

    private static func parted(_ tokens: [String]) -> [String] {
        guard tokens.contains(colon) else { return tokens }
        let parts = tokens.split(separator: colon, omittingEmptySubsequences: false)
        var result = Array(parts[0])
        for part in parts.dropFirst() {
            let role = result.last.map { Words.role(String($0.dropFirst())) }
            if part.contains(where: isRelation), let start = result.lastIndex(where: { $0.first != "\"" }), !isRelation(result[start]), result[...start].contains(where: isRelation), result.count == start + 2, role == .remark || role == .unknown || role == .quantity,
               case let word = String(result[start + 1].dropFirst()), !Words.and.contains(word), !Words.or.contains(word), !Words.cases.contains(word), !Words.domains.contains(word), Words.verdict(word) == nil {
                result = result[...start] + [";"]
            }
            result += part
        }
        return result
    }
}
