import Foundation

/// Points in the ways they are written: `(3, 2)`, `(3|2)`, `(3;2)`, `S(3|2)`.
enum Points {
    /// Commas between the coordinates of every point.
    static func normal(_ tokens: [String]) -> [String] {
        let tokens = withoutWords(withCenter(tokens))
        if let points = withSlashes(tokens) { return points }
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

    /// `\text{Circle with center }(2,-3)\text{ and radius }4` as `M(2,-3), r = 4`
    private static func withCenter(_ tokens: [String]) -> [String] {
        func last(_ token: String) -> String? { token.first == "\"" ? token.dropFirst().split(separator: " ").last { !["is", "at", "ist", "the"].contains($0) }.map(String.init) : nil }
        guard tokens.contains(where: { ["center", "centre", "mittelpunkt", "radius"].contains(last($0)) }) else { return tokens }
        var result: [String] = [], i = 0
        while i < tokens.count {
            let word = last(tokens[i]), isCenter = ["center", "centre", "mittelpunkt"].contains(word)
            var next = i + 1
            while next < tokens.count, [":", "=", "\"is", "\"at"].contains(tokens[next]) { next += 1 }
            guard isCenter || word == "radius", next < tokens.count else {
                result.append(tokens[i])
                i += 1
                continue
            }
            let isNamed = isCenter ? tokens[next].count == 1 && tokens[next].first!.isUppercase : tokens[next...].starts(with: ["r", "="])
            guard isNamed || (isCenter ? tokens[next] == "(" : ExpressionParser.isNumber(tokens[next]) || tokens[next] == "\\sqrt") else { return tokens }
            if let end = result.last, end != ",", end != ";" { result.append(",") }
            if !isNamed { result += isCenter ? ["M"] : ["r", "="] }
            i = next
        }
        return result
    }

    /// `\text{Points }A(1|2)` as `A(1|2)`
    private static func withoutWords(_ tokens: [String]) -> [String] {
        guard tokens.contains(where: { words.contains($0) }) else { return tokens }
        return tokens.indices.filter { i in
            guard words.contains(tokens[i]) else { return true }
            var rest = tokens[(i + 1)...].drop { $0 == ":" }
            if let name = rest.first, name.count == 1, name.first!.isUppercase { rest = rest.dropFirst() }
            if rest.first == "_" { rest = rest.dropFirst(rest.dropFirst().first == "{" ? 4 : 2) }
            if rest.first == "=" { rest = rest.dropFirst() }
            return rest.first != "("
        }.map { tokens[$0] }
    }

    private static let words: Set<String> = ["\"point", "\"points", "\"punkt", "\"punkte", "\"vertex", "\"vertices", "\"corners", "\"eckpunkte", "\"ecken", "\"triangle", "\"dreieck", "\"quadrilateral", "\"viereck", "\"puntos", "\"punto", "\"triángulo"]

    /// `P(1/2), Q(3/-4)`, if nothing else stands on the line
    private static func withSlashes(_ tokens: [String]) -> [String]? {
        guard tokens.contains("/"), tokens.contains("(") else { return nil }
        func isNumber(_ part: [String]) -> Bool { let size = part.first == "-" ? Array(part.dropFirst()) : part; return size.count == 1 && ExpressionParser.isNumber(size[0]) }
        var result: [String] = []
        for (k, part) in LineParser.split(tokens, at: [",", ";"]).map(\.tokens).enumerated() {
            guard let start = part.firstIndex(of: "("), part.last == ")", let first = part.first, first.count == 1, first.first!.isUppercase, start == 1 || part[1] == "_", case let inner = LineParser.split(Array(part[(start + 1)..<(part.count - 1)]), at: ["/"]).map(\.tokens), inner.count == 2, inner.allSatisfy(isNumber) else { return nil }
            result += (k > 0 ? [","] : []) + part[...start] + inner[0] + [","] + inner[1] + [")"]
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
        guard tokens.count > 5, tokens.last == ")", let start = tokens.prefix(8).firstIndex(of: "("), start > 0, close(tokens, start) == tokens.count - 1, let first = tokens.first, first.utf8.count == 1, first.first!.isUppercase, context.functions[first] == nil, context.several[first] == nil else { return nil }
        let index = tokens[1..<start], parts = LineParser.split(Array(tokens[(start + 1)..<(tokens.count - 1)]), at: [","]).map(\.tokens)
        guard index.isEmpty || index.first == "_" && !index.contains("="), (2...3).contains(parts.count), parts.allSatisfy({ $0.contains(where: ExpressionParser.isNumber) || $0.count == 1 }), parts.contains(where: { $0.contains(where: ExpressionParser.isNumber) }) else { return nil }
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
