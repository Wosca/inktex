import Foundation

/// Calculations with one solution that is known by its name: `x_{1}^{2} = 9` below `x_{1} = 3, x_{2} = -2`.
extension Judge {
    /// `nil` if the line is about something else. Without the index it would be another equation for `x`.
    func numberedCalculation(_ step: Step) -> Finding? {
        let chains = step.claim.chains
        if case .any = step.claim { return nil }
        guard !chains.isEmpty, chains.allSatisfy({ knownNumber(in: $0) != nil }) else { return nil }
        return chains.reduce(Finding.correct()) { Finding.worse($0, worked($1, step)) }
    }

    /// The only letter of a calculation, if the page has a value for it.
    private func knownNumber(in chain: Chain) -> String? {
        guard chain.modulus == nil, chain.sides.count > 1, chain.sides.count == chain.exprs.count, chain.left?.expr.name == nil, chain.variables.count == 1, let name = chain.variables.first, name.contains("_{"), state.given[name] == nil,
              let value = state.trail.values[name], !value.hasPlusMinus, !state.trail.mistaken.contains(name), number(value).isFinite, !chain.exprs.contains(where: { $0.hasMatrix || $0.usesCalculus || $0.hasOpenPart || $0.hasPlusMinus }) else { return nil }
        return name
    }

    private func worked(_ chain: Chain, _ step: Step) -> Finding {
        guard let name = knownNumber(in: chain), let value = state.trail.values[name] else { return .silent }
        let sides = chain.exprs.map { $0.replacing(name, with: value) }, isRough = value.hasDecimals
        let holds = chain.relations.indices.allSatisfy { i in
            let p = number(sides[i]), q = number(sides[i + 1]), gap = abs(p - q), size = max(1, abs(p))
            switch chain.relations[i] {
            case .approximately: return gap <= 1e-2 * size
            case let relation where relation.claimsEquality: return gap <= (isRough ? 1e-2 : 1e-9) * size
            case .unequal: return gap > 1e-9 * size
            case .less: return p < q
            case .lessOrEqual: return p <= q
            case .greater: return p > q
            case .greaterOrEqual: return p >= q
            default: return false
            }
        }
        if holds { return .correct() }
        // 13.7 for the square of 3.7 comes from more digits than there are here. 0.5 for |-0.2| does not.
        let isFar = chain.relations.indices.contains { i in chain.relations[i].claimsEquality && abs(number(sides[i]) - number(sides[i + 1])) > 0.1 * max(abs(number(sides[i])), abs(number(sides[i + 1]))) }
        guard !isRough || isFar else { return .silent }
        var judge = self
        judge.startOver()
        // x_{2}^{2} = 9 for x_{2} = -2
        guard case .wrong(let mistake, _, _) = judge.judge(.chain(Chain(sides.map { Side($0) }, chain.relations)), step) else { return .silent }
        return .wrong(mistake, correction: nil)
    }

    /// `D_{n} = nD_{n-1}+(-1)^{n}` below `D_{n}-nD_{n-1} = (-1)^{n}D_{0}`: that a sequence starts with 1 may be known without being written down.
    func knowsStart(_ new: Claim, _ old: Claim) -> Bool {
        let gone = old.variables.subtracting(new.variables)
        guard !gone.isEmpty, gone.count < 3, gone.allSatisfy({ name in
            guard let end = name.range(of: "_{"), Int(name[end.upperBound...].dropLast()) != nil else { return false }
            return old.variables.contains { $0.hasPrefix(name[..<end.upperBound]) && $0[end.upperBound...].contains(where: \.isLetter) }
        }) else { return false }
        let values = Dictionary(uniqueKeysWithValues: gone.map { ($0, Expr.one) })
        return fit(old.map { $0.replacing(values) }, new) == .same
    }
}
