import Foundation

/// Points in the ways they are written: `(3, 2)`, `(3|2)`, `(3;2)`, `S(3|2)`.
enum Points {
    /// Commas between the coordinates of every point.
    static func normal(_ tokens: [String]) -> [String] {
        guard tokens.contains("|") || tokens.contains(";"), tokens.contains("(") else { return tokens }
        var result: [String] = [], i = 0
        while i < tokens.count {
            if tokens[i] == "(", let end = close(tokens, i), tokens[end] == ")", let inner = coordinates(Array(tokens[(i + 1)..<end]), isAtStart: result.isEmpty && end + 1 < tokens.count && tokens[end + 1] == "=") {
                result += ["("] + inner + [")"]
                i = end + 1
            } else {
                result.append(tokens[i])
                i += 1
            }
        }
        return result
    }

    private static func close(_ tokens: [String], _ start: Int) -> Int? {
        var depth = 0
        for i in start..<tokens.count {
            if ExpressionParser.opening.contains(tokens[i]) || tokens[i].hasPrefix("\\begin{") { depth += 1 }
            if ExpressionParser.closing.contains(tokens[i]) || tokens[i].hasPrefix("\\end{") { depth -= 1 }
            if depth == 0 { return i }
        }
        return nil
    }

    private static func coordinates(_ inner: [String], isAtStart: Bool) -> [String]? {
        if inner.contains(";") {
            // (2,5;3) has decimal commas.
            var parts = LineParser.split(inner, at: [";"]).map(\.tokens)
            guard parts.count > 1, parts.allSatisfy({ !$0.isEmpty }) else { return nil }
            for k in parts.indices { while let at = parts[k].firstIndex(of: ","), at > 0, at + 1 < parts[k].count, Int(parts[k][at - 1]) != nil, Int(parts[k][at + 1]) != nil { parts[k].replaceSubrange((at - 1)...(at + 1), with: [parts[k][at - 1] + "." + parts[k][at + 1]]) } }
            return Array(parts.joined(separator: [","]))
        }
        let parts = LineParser.split(inner, at: ["|"]).map(\.tokens)
        guard (2...3).contains(parts.count), parts.allSatisfy({ !$0.isEmpty }) else { return nil }
        // P(A|B) is a probability, and (2-|x|) has a size in it.
        let areNumbers = parts.allSatisfy { part in part.contains(where: ExpressionParser.isNumber) && !part.contains(where: ExpressionParser.isName) && !["+", "-", "\\cdot"].contains(part.last!) }
        let areNames = isAtStart && parts.allSatisfy { $0.count == 1 && ExpressionParser.isName($0[0]) } && Set(parts).count == parts.count
        return areNumbers || areNames ? Array(parts.joined(separator: [","])) : nil
    }

    /// `P(3, 2)` for a point with a capital letter: its name and where its coordinates start.
    static func named(_ tokens: [String], _ context: NameContext) -> (name: [String], point: [String])? {
        guard tokens.count > 5, tokens.last == ")", let start = tokens.prefix(6).firstIndex(of: "("), start > 0, close(tokens, start) == tokens.count - 1, let first = tokens.first, first.utf8.count == 1, first.first!.isUppercase, context.functions[first] == nil, context.several[first] == nil else { return nil }
        let index = tokens[1..<start], parts = LineParser.split(Array(tokens[(start + 1)..<(tokens.count - 1)]), at: [","]).map(\.tokens)
        guard index.isEmpty || index.first == "_", (2...3).contains(parts.count), parts.allSatisfy({ $0.contains(where: ExpressionParser.isNumber) || $0.count == 1 }), parts.contains(where: { $0.contains(where: ExpressionParser.isNumber) }) else { return nil }
        return (Array(tokens[..<start]), Array(tokens[start...]))
    }

    /// `(x, y) = (3, 2)` says that `x = 3` and `y = 2`.
    static func equations(_ chain: Chain) -> Claim? {
        guard chain.isEquation, case .matrix(let names) = chain.exprs[0], names.count > 1, case .matrix(let values) = chain.exprs[1], names.count == values.count, names[0].count == 1, values[0].count == 1 else { return nil }
        let letters = names.compactMap { $0[0].name }
        guard letters.count == names.count, Set(letters).count == letters.count, values.variables.isDisjoint(with: letters) else { return nil }
        return .all(zip(letters, values).map { .chain(Chain(.variable($0), .equal, $1[0])) })
    }
}

private extension Sequence where Element == [Expr] {
    var variables: Set<String> { reduce(into: []) { $0.formUnion($1.variables) } }
}
