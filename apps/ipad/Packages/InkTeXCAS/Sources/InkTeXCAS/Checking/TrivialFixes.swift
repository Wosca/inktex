import Foundation

/// Changes that make a line right only because nothing is left of what it said.
extension Line {
    /// How many sides are zero.
    var zeros: Int { steps.flatMap(\.claim.exprs).filter(\.isZero).count }

    /// How often something cancels itself: `a-a`, `\frac{a}{a}`, `1^{n}`, an integral from `a` to `a`, or `a = a`.
    var emptyParts: Int {
        func isSame(_ a: Expr, _ b: Expr) -> Bool { a == b || a.factors.count == b.factors.count && Set(a.factors) == Set(b.factors) }
        var count = 0
        for chain in steps.flatMap(\.claim.chains) {
            for (a, b) in zip(chain.exprs, chain.exprs.dropFirst()) where !a.variables.isEmpty && isSame(a, b) { count += 1 }
            for e in chain.exprs {
                _ = e.contains { node in
                    switch node {
                    case .sum(let terms):
                        let plus = terms.filter { !$0.unsigned.isNegative }, minus = terms.filter(\.unsigned.isNegative).map(\.unsigned.1)
                        if plus.contains(where: { a in minus.contains { isSame(a.unsigned.1, $0) } }) { count += 1 }
                    case .quotient(let a, let b): if isSame(a, b) { count += 1 }
                    case .power(.one, _): count += 1
                    case .integral(_, _, let from?, let to?): if from == to { count += 1 }
                    default: break
                    }
                    return false
                }
            }
        }
        return count
    }

    /// Powers with the exponent 1, which nobody writes: `I^{1}` for `I^{-1}`
    var firstPowers: Int {
        var count = 0
        for e in steps.flatMap(\.claim.exprs) { _ = e.contains { if case .power(_, .one) = $0 { count += 1 }; return false } }
        return count
    }

    /// `ug = g^{-1}u`, `xy = -yx` or `\sigma\tau\sigma^{-1}`: the order of the factors matters here, so these are no numbers.
    func hasOrderedProducts(with above: [Line]) -> Bool {
        func base(_ e: Expr) -> Expr { if case .power(let a, _) = e { return a } else { return e } }
        var orders: [Set<Expr>: [Expr]] = [:]
        for e in ([self] + above).flatMap(\.steps).flatMap(\.claim.chains).flatMap(\.exprs) {
            let isOrdered = e.contains { node in
                guard case .product(let all) = node else { return false }
                let factors = all.filter { !$0.variables.isEmpty }, bases = factors.map(base)
                guard bases.count > 1 else { return false }
                // I p I^{-1}
                for (i, a) in bases.enumerated() where i + 2 <= bases.count { if bases[(i + 1)...].dropFirst().contains(a), !bases[(i + 1)...].prefix(1).contains(a), factors.contains(where: { base($0) == a && $0 != a }) { return true } }
                let key = Set(bases)
                guard key.count == bases.count else { return false }
                defer { orders[key] = orders[key] ?? bases }
                return orders[key].map { $0 != bases } ?? false
            }
            if isOrdered { return true }
        }
        return false
    }

    /// `f(-x)`: how often an unknown function takes something with a minus sign.
    func negativeArguments(besides known: Set<String>) -> Int {
        var count = 0
        for e in steps.flatMap(\.claim.chains).flatMap(\.exprs) {
            _ = e.contains { node in
                if case .apply(let name, _, let all) = node, !known.contains(name) { count += all.filter(\.unsigned.isNegative).count }
                return false
            }
        }
        return count
    }
}

extension Chain {
    /// Whether an inequality holds for every value that was tried, so that it cannot be called wrong.
    var seemsTrue: Bool {
        guard relations.contains(where: \.isInequality), !exprs.contains(where: { $0.hasUnknownFunction || $0.hasMatrixLetters }) else { return false }
        var isTried = false
        for region in Env.Region.allCases {
            var env = Env.sample(variables, in: region)
            let values = exprs.map { $0.lanes(&env) }
            for lane in 0..<8 {
                for (i, relation) in relations.enumerated() where i + 1 < values.count {
                    let (a, b) = (values[i].v[lane], values[i + 1].v[lane])
                    guard a.isFinite, b.isFinite else { continue }
                    isTried = true
                    let noise = 1e-9 * max(1, abs(a), abs(b))
                    switch relation {
                    case .less: if a > b - noise { return false }
                    case .lessOrEqual: if a > b + noise { return false }
                    case .greater: if a < b + noise { return false }
                    case .greaterOrEqual: if a < b - noise { return false }
                    case .equal: if abs(a - b) > noise { return false }
                    default: break
                    }
                }
            }
        }
        return isTried
    }
}
