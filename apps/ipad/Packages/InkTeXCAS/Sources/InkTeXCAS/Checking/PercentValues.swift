import Foundation

/// Values such as `p = 3\%`. In `Z = \frac{K\cdot p}{100}` the letter stands for the 3, in `Z = K\cdot p` for 3 %.
extension Derivation {
    /// Makes the values with a percent sign fit the formula they go into.
    mutating func fitPercentages(_ line: inout Line) {
        for step in line.steps { for chain in step.claim.chains { if let (name, value) = Self.percentage(in: chain) { shares[name] = value } } }
        guard !shares.isEmpty else { return }
        let new = line.steps.flatMap(\.claim.chains), old = (claim?.written.chains ?? []) + known.reversed() + trail.claims.reversed().flatMap(\.written.chains)
        for (name, value) in shares {
            guard let share = value.percentage, let formula = (new + old).first(where: { $0.variables.contains(name) && !$0.isValue(of: name) }) else { continue }
            let (from, to) = formula.isInHundredths(name) ? (value, share) : (share, value)
            func put(_ chain: inout Chain) { if chain.isValue(of: name), chain.sides[1]?.expr == from { chain.sides[1] = Side(to) } }
            func put(_ strand: inout Strand<Claim>) { (strand.written, strand.truth) = (strand.written.mapChains(put), strand.truth?.mapChains(put)) }
            for i in line.steps.indices { line.steps[i].claim = line.steps[i].claim.mapChains(put) }
            for i in known.indices { put(&known[i]) }
            for i in worked.indices { worked[i].claim = worked[i].claim.mapChains(put) }
            for i in trail.claims.indices { put(&trail.claims[i]) }
            if claim != nil { put(&claim!) }
            origin = origin?.mapChains(put)
            for path in [\Derivation.found, \.given, \.scope.values, \.trail.values] where self[keyPath: path][name] == from { self[keyPath: path][name] = to }
        }
    }

    private static func percentage(in chain: Chain) -> (String, Expr)? {
        guard let name = chain.solvedName, let value = chain.right?.expr, value.percentage?.rational != nil else { return nil }
        return (name, value)
    }
}

private extension Chain {
    /// `p = 3\%` or `p = 3`
    func isValue(of name: String) -> Bool { solvedName == name && right?.expr.variables.isEmpty == true }

    /// Whether a letter stands for the number in front of the percent sign
    func isInHundredths(_ name: String) -> Bool {
        if exprs.contains(where: { $0.isInHundredths(name) }) { return true }
        // p = \frac{W\cdot 100}{G}
        if solvedName == name, let value = right?.expr, value.hasFactorHundred, !value.contains(where: { $0.percentage != nil }) { return true }
        // \frac{W}{p} = \frac{G}{100}
        guard isEquation, case .quotient(_, let b) = exprs[0], case .quotient(_, let d) = exprs[1] else { return false }
        return b.name == name && d == .number(100) || d.name == name && b == .number(100)
    }
}

private extension Claim {
    func mapChains(_ change: (inout Chain) -> Void) -> Claim {
        switch self {
        case .chain(var chain):
            change(&chain)
            return .chain(chain)
        case .any(let all): return .any(all.map { $0.mapChains(change) })
        case .all(let all): return .all(all.map { $0.mapChains(change) })
        default: return self
        }
    }
}

extension Expr {
    /// Whether a letter stands for the number in front of the percent sign: `\frac{K\cdot p\cdot t}{100\cdot 360}`, `\frac{W\cdot 100}{p}`
    func isInHundredths(_ name: String) -> Bool {
        func isHundred(_ e: Expr) -> Bool { e == .power(10, 2) || e.fractionValue?.int.map { $0 >= 100 && $0 % 100 == 0 } == true }
        return contains { part in
            if case .quotient(let a, let b) = part, b.factors.contains(where: isHundred), a.depends(on: name) { return true }
            // T = \frac{70}{p}
            if case .quotient(let a, .variable(name)) = part, let years = a.fractionValue?.double, (69...72).contains(years) { return true }
            func isUnder(_ e: Expr) -> Bool { if case .quotient(_, let b) = e { return b.depends(on: name) } else { return false } }
            func isHundredth(_ e: Expr) -> Bool { if case .quotient(_, let b) = e { return b.factors.contains(where: isHundred) } else { return e.fractionValue == Rational(1, 100) } }
            let factors = part.factors, others = factors.filter { $0.depends(on: name) }
            if factors.count > 1, !others.isEmpty, factors.contains(where: isHundredth), !others.contains(where: isUnder) { return true }
            return others.contains(where: isUnder) && factors.contains { if case .quotient(let a, _) = $0 { return a.factors.contains(.number(100)) } else { return $0 == .number(100) } }
        }
    }
}
