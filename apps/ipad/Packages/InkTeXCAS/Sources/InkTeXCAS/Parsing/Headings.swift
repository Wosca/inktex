import Foundation

/// What is worked out may stand in front of the calculation, with a colon: `5!:\ 5\cdot4\cdot3\cdot2\cdot1 = 120`, `\log_{2}8:\ 2^{3} = 8`.
extension LineParser {
    /// The line without its heading, or `nil` if the colon divides. `f(2):\ 2^{2}+1 = 5` is `f(2) = 2^{2}+1 = 5`.
    func withoutHeading(_ tokens: [String]) -> [String]? {
        var depth = 0
        let colons = tokens.indices.filter { i in
            if ExpressionParser.opening.contains(tokens[i]) { depth += 1 } else if ExpressionParser.closing.contains(tokens[i]) { depth -= 1 }
            return tokens[i] == ":" && depth == 0 && i > 0 && i + 3 < tokens.count
        }
        // f(2):2 = 2.5 divides.
        if let first = colons.first, isValue(tokens[..<first]), !tokens[first...].contains(where: ExpressionParser.isName) {
            let next = tokens[(first + 1)...], end = next.firstIndex { Relation(rawValue: $0) != nil } ?? next.endIndex
            return next[..<end].contains(where: Self.operations.contains) ? tokens[..<first] + ["="] + next : nil
        }
        for (n, colon) in colons.prefix(3).enumerated() {
            if let kept = withoutHeading(Array(tokens[..<colon]), Array(tokens[(colon + 1)...]), tokens, isFirst: n == 0) { return kept }
        }
        return nil
    }

    private func withoutHeading(_ front: [String], _ rest: [String], _ tokens: [String], isFirst: Bool) -> [String]? {
        let isStatement = Self.split(front, at: ["=", "\\approx", "<", ">"]).count > 1
        guard Self.split(front, at: [","]).count == 1, !front.contains(where: { $0.first == "\"" }), rest.contains(where: Self.operations.contains), !rest.contains(where: { ExpressionParser.isName($0) && $0 != "e" }) else { return nil }
        let statements = chains(rest).map { ($0, Self.holds($0)) }
        guard !statements.isEmpty else { return nil }
        let hasRelation = statements.contains { !$0.0.relations.isEmpty }, isTrue = hasRelation && statements.allSatisfy(\.1), whole = chains(tokens)
        // \text{lcm}(4,6) = 12:\ 12:4 = 3,\ 12:6 = 2
        if isStatement { return isTrue && !chains(front).isEmpty && chains(front).allSatisfy(Self.holds) && !whole.allSatisfy(Self.holds) ? front + [","] + rest : nil }
        guard let value = value(front) else { return isTerm(front) ? nil : hasRelation ? named(front, rest, isTrue: isTrue) : nil }
        if hasRelation, let first = whole.first, whole.count == 1 || !isTrue, Self.holds(first) { return nil }
        let sides = statements.flatMap(\.0.exprs), hasUnit = front.contains(where: UnitReader.isUnit), isPlain = front.allSatisfy { ExpressionParser.isNumber($0) || UnitReader.isUnit($0) || $0 == "-" }
        func isValue(_ e: Expr) -> Bool { [.equal, .equalAfterRounding].contains(Compare.values(value, e)) }
        // 5!:\ 5\cdot 4\cdot 3\cdot 2\cdot 1, with the result on the next line
        if !hasRelation { return !isPlain && sides.count == 1 && sides[0].factors.count != 2 && isValue(sides[0]) ? rest : nil }
        // 37:5:\ 7\cdot 5 = 35
        if isTrue, !isFirst { return sides.contains(where: isValue) || value.fractionValue?.isInteger == false ? rest : nil }
        // 72\text{ km/h}:\ 72:3.6 = 20\text{ m/s}
        if isTrue { return !isPlain || sides.contains(where: isValue) || hasUnit && sides[0].contains(where: { $0 == value }) ? rest : nil }
        // 5!:\ 5\cdot 4\cdot 3\cdot 2\cdot 1 = 100: nearer to the product than to the quotient
        guard !isPlain, let slip = statements.first(where: { !$0.1 })?.0, slip.relations.allSatisfy(\.claimsEquality), let a = Self.number(slip.exprs[0]), let b = Self.number(slip.exprs[slip.exprs.count - 1]), a * b > 0, let v = Self.number(value) else { return nil }
        let isNamed = front.contains { ["\\gcd", "\\lcm", "\\log", "\\lg", "\\ln", "\\binom"].contains($0) }
        guard isNamed || slip.exprs.contains(where: { $0.factors.contains(where: isValue) || isValue($0) }) else { return nil }
        return abs(log(b / a)) * 2 < abs(log(abs(b * a / v))) ? rest : nil
    }

    private static let operations: Set<String> = ["+", "-", "\\cdot", "\\times", "\\frac", "^", ":", "/", "\\sqrt", "\\div"]

    /// `x` or `3x`: something that can well be divided.
    private func isTerm(_ front: [String]) -> Bool { front.count < 3 && front.allSatisfy { ExpressionParser.isNumber($0) || ["x", "y", "z", "n", "k", "t"].contains($0) } }

    /// `f(2)` or `f'(2)` for a function of the page
    private func isValue(_ front: ArraySlice<String>) -> Bool {
        guard let name = front.first, context.functions[name] != nil, front.last == ")", let bracket = front.firstIndex(of: "("), bracket + 2 < front.endIndex else { return false }
        return front[front.index(after: front.startIndex)..<bracket].allSatisfy { ["\\prime", "^", "{", "}"].contains($0) } && !front[bracket...].contains { ExpressionParser.isName($0) || $0 == "," || $0 == "|" } && front.filter { $0 == "(" }.count == 1
    }

    /// `\vec{a}\cdot\vec{b}:\ 1\cdot 3+2\cdot 4 = 11`
    private func named(_ front: [String], _ rest: [String], isTrue: Bool) -> [String]? {
        // P(X = 2):\ \binom{5}{2}\cdot 0.5^{5} = 0.3125
        if front.count == 1, front[0].hasPrefix("\\event") { return front + ["="] + rest }
        return isTrue || front.contains { $0.hasPrefix("\\vec") || $0 == "\\det" } ? rest : nil
    }

    /// Without units, which change nothing here
    private func chains(_ tokens: [String]) -> [Chain] {
        var trial = LineParser(context: context, reading: reading)
        guard let (claim, conditions) = try? trial.claim(tokens.filter { !UnitReader.isUnit($0) }) else { return [] }
        let chains = ([claim] + conditions).flatMap(\.chains)
        return chains.allSatisfy { chain in chain.sides.count == chain.exprs.count && chain.exprs.allSatisfy { Self.number($0) != nil } } ? chains : []
    }

    private func value(_ tokens: [String]) -> Expr? {
        guard let chain = chains(tokens).first, chain.sides.count == 1 else { return nil }
        return chain.exprs[0]
    }

    private static func number(_ e: Expr) -> Double? {
        guard e.variables.isEmpty else { return nil }
        var env = Env()
        let value = e.lanes(&env).v[0]
        return value.isFinite ? value : nil
    }

    private static func holds(_ chain: Chain) -> Bool {
        zip(chain.relations, zip(chain.exprs, chain.exprs.dropFirst())).allSatisfy { relation, pair in
            if relation.claimsEquality { return [.equal, .equalAfterRounding].contains(Compare.values(pair.0, pair.1)) }
            guard let a = number(pair.0), let b = number(pair.1) else { return false }
            switch relation {
            case .less: return a < b
            case .lessOrEqual: return a <= b
            case .greater: return a > b
            case .greaterOrEqual: return a >= b
            default: return a != b
            }
        }
    }
}
