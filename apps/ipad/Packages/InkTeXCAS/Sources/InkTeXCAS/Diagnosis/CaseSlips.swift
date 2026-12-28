import Foundation

/// Slips in taking an equation apart into cases: `(x-2)(x+3) = 0` as `x-2 = 0 \text{ or } x-3 = 0`.
extension EquationDiagnosis {
    func split(_ left: Expr, _ right: Expr, _ cases: [Chain]) -> Found? {
        guard cases.count > 1, cases.allSatisfy({ $0.isEquation && $0.sides.count == 2 }) else { return nil }
        func says(_ chain: Chain, _ l: Expr, _ r: Expr) -> Bool { Self.ratio(l, r, chain.exprs[0], chain.exprs[1]) != nil }
        for (product, value) in [(left, right), (right, left)] {
            var factors: [Expr] = []
            for f in product.unsigned.1.factors where !f.variables.isEmpty {
                if case .power(let base, let n) = f, n.int ?? 0 > 1 { factors.append(base) } else { factors.append(f) }
            }
            guard factors.count > 1, value.variables.isEmpty else { continue }
            if !value.isZero {
                let isTaken = cases.allSatisfy { part in factors.contains { says(part, $0, value) || says(part, $0, .zero) } }
                return isTaken ? Found(mistake: Self.notZero(value)) : nil
            }
            return zero(factors, cases, says)
        }
        guard let (parts, hint) = halves(left, right) else { return nil }
        guard let wrong = cases.first(where: { part in !parts.contains { says(part, $0.0, $0.1) } }) else { return nil }
        let written = parts.map { "\($0.0.latex)=\($0.1.latex)" }.joined(separator: "\\text{ or }")
        let open = parts.filter { part in !cases.contains { says($0, part.0, part.1) } }
        var best: Found?
        for part in open where wrong.exprs[0] == part.0 || open.count == 1 {
            // Two signs that changed at once are no slip on one line.
            if let found = explain(Chain(part.0, .equal, part.1), .relation(wrong)), found.mistake.weight > best?.mistake.weight ?? 4 { best = found }
        }
        let keeps = wrong.exprs[1] == parts[0].1 && wrong.exprs[0] != parts[0].0
        return Found(mistake: keeps || best == nil ? Mistake(hint.kind, hint.hint, weight: 7) : best!.mistake, written: written)
    }

    /// `(x-2)(x+3) = 0`
    private func zero(_ factors: [Expr], _ cases: [Chain], _ says: (Chain, Expr, Expr) -> Bool) -> Found? {
        guard let wrong = cases.first(where: { part in !factors.contains { says(part, $0, .zero) } }) else { return nil }
        let written = factors.map { "\($0.latex)=0" }.joined(separator: "\\text{ or }")
        let open = factors.filter { f in !cases.contains { says($0, f, .zero) } }
        // The factor that the case was meant to be
        let meant = open.first { f in form(f).flatMap { f in form(wrong.exprs[0]).map { g in f.top.terms.keys.contains { !$0.isOne && g.top.terms[$0] == f.top.terms[$0] } } } ?? false } ?? open.first
        guard let meant else { return Found(mistake: Mistake(.zeroProduct, "\(Self.equation(wrong.exprs[0], wrong.exprs[1])) does not come from any of the factors. Set each factor to zero as it stands.", weight: 7), written: written) }
        if wrong.exprs[1].isZero || form(wrong.exprs[0]) == form(meant) {
            return Found(mistake: Mistake(.zeroProduct, "The factor is \(meant.inline). Set it to zero as it stands: \(Self.equation(meant, .zero)).", weight: 8), written: written)
        }
        if let found = explain(Chain(meant, .equal, .zero), .relation(wrong)), found.mistake.weight >= 3 { return Found(mistake: found.mistake, written: written) }
        return Found(mistake: Mistake(.zeroProduct, "Set each factor to zero as it stands: \(Self.equation(meant, .zero)).", weight: 7), written: written)
    }

    /// The two cases of `|u| = c` and `u^{2} = c`.
    private func halves(_ left: Expr, _ right: Expr) -> ([(Expr, Expr)], Mistake)? {
        if case .power(let u, .two) = left, case .power(let v, .two) = right, !u.variables.isEmpty, !v.variables.isEmpty {
            return ([(u, v), (u, .negative(v))], Mistake(.missingPlusMinus, "Taking the root gives two cases: \(Self.equation(u, v)) or \(Self.equation(u, .negative(v)))."))
        }
        for name in left.variables.union(right.variables).sorted().prefix(2) {
            guard let path = Isolation(left, right, for: name, algebra), let k = path.steps.lastIndex(where: { $0.undo(.one).hasPlusMinus }) else { continue }
            let u = path.lefts[k + 1], value = path.rights[k + 1]
            let parts = [1, -1].map { (u, algebra.neat(value.withSign($0))) }
            if case .function(.abs, _) = path.lefts[k].unsigned.1 {
                return (parts, Mistake(.absoluteValue, "What stands between the bars stays as it is. Only the other side gets both signs: \(Self.equation(u, parts[0].1)) or \(Self.equation(u, parts[1].1))."))
            }
            return (parts, Mistake(.missingPlusMinus, "Taking the root gives two cases: \(Self.equation(u, parts[0].1)) or \(Self.equation(u, parts[1].1))."))
        }
        return nil
    }
}
