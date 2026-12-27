import Foundation

/// Equations in a new letter, `u^{2}-5u+4 = 0` for `x^{4}-5x^{2}+4 = 0` with `u = x^{2}`, and solutions that still have letters in them.
extension Judge {
    func substitutedEquation(_ chain: Chain, _ before: Derivation) -> Finding? {
        guard chain.isEquation, chain.sides.count == 2, chain.exprs.count == 2, chain.solvedName == nil, chain.variables.count == 1, let u = chain.variables.first, before.latex.hasPrefix(u), case .power(.variable(let x), let n)? = before.scope.values[u], x != u, let k = n.int, k > 1,
              let old = (before.known + [before.origin, before.claim?.written].compactMap { $0?.chain }).last(where: { $0.isEquation && $0.exprs.count == 2 && $0.variables == [x] && $0.solvedName == nil }), let form = algebra.form(old.exprs[0] - old.exprs[1]), form.isPolynomial else { return nil }
        let parts = form.top.coefficients(in: algebra.atom(.variable(x))).map { $0.constant ?? .zero }, places = parts.indices.reversed().filter { !parts[$0].isZero }
        // x^{3} has no place in an equation for x^{2}.
        guard places.count > 1, places.allSatisfy({ $0 % k == 0 }), let highest = places.first, highest > k else { return nil }
        let right = Chain(tidy(.total(places.map { Expr(parts[$0]) * .raise(.variable(u), Expr($0 / k)) })), .equal, .zero)
        if EquationDiagnosis.ratio(right.exprs[0], .zero, chain.exprs[0], chain.exprs[1]) != nil { return .correct() }
        if EquationDiagnosis.ratio(old.exprs[0], old.exprs[1], chain.exprs[0].replacing(u, with: .variable(x)), chain.exprs[1].replacing(u, with: .variable(x))) != nil {
            return .wrong(Mistake(.substitution, "With $\(u)=\(x)^{\(k)}$, the power $\(x)^{\(highest)}$ is $(\(x)^{\(k)})^{\(highest / k)}$. Write that with $\(u)$.", weight: 8), correction: right.latex)
        }
        guard region(u).compare(.chain(right), .chain(chain))?.isEqual == false, let found = explain(.chain(right), .chain(chain)), found.mistake.weight >= 4 else { return nil }
        return .wrong(found.mistake, correction: right.latex)
    }

    /// `\frac{du}{dx} = 2` for `u = x^{2}+1`. Under another name a number could be the slope at one place.
    func constantSlope(_ chain: Chain, _ before: Derivation) -> Finding? {
        // \frac{dw}{dz} = 0 asks where that is so.
        guard chain.sides.count == 2, chain.exprs.count == 2, chain.exprs[1].variables.isEmpty, !chain.exprs[1].isZero else { return nil }
        let name: String, x: String
        switch chain.exprs[0] {
        case .derivative(.variable(let u), let by, 1): (name, x) = (u, by)
        case .apply(let u, 1, let places) where places.count < 2 && places.allSatisfy({ $0.name != nil }): (name, x) = (u, places.first?.name ?? "x")
        case .quotient(.variable(let up), .variable(let down)) where Expr.isDifferential(up) && Expr.isDifferential(down): (name, x) = (String(up.dropFirst()), String(down.dropFirst()))
        default: return nil
        }
        guard ["u", "v", "w"].contains(name), let body = before.scope.values[name] ?? before.scope.functions[name]?.body, body.variables == [x], before.found[x] == nil, before.given[x] == nil, before.scope.values[x] == nil, case let slope = shorter(body.differentiated(by: x)), slope.variables == [x], !slope.isUndefined else { return nil }
        var mistake = Mistake(.derivative, "Differentiate $\(name)=\(body.latex)$ again: the result still has $\(x)$ in it.", weight: 7)
        if case .different(let found?) = identity.compare(.derivative(body, by: x, order: 1), chain.exprs[1]), found.isExplained, found.mistake.weight >= 5 { mistake = found.mistake }
        return .wrong(mistake, correction: chain.left!.latex + "=" + slope.latex)
    }

    /// `x = \pm\sqrt{2a}` below `x^{2}-a = 0`
    func solutionWithLetters(_ chain: Chain, _ before: Derivation) -> Finding? {
        guard chain.isEquation, chain.sides.count == 2, let x = chain.solvedName, x.first?.isLowercase == true, let value = chain.right?.expr, value.hasPlusMinus, !value.variables.isEmpty, !value.depends(on: x), let current = before.claim, current.fault == nil, let old = current.written.chain, old.isEquation, old.exprs.count == 2, old.solvedName == nil, old.variables == value.variables.union([x]), old.exprs.contains(where: { $0.contains { if case .power(let a, .two) = $0 { return a.depends(on: x) } else { return false } } }) else { return nil }
        for sign in [1, -1] {
            let put = old.replacing([x: value.withSign(sign)])
            guard case .different = Compare.values(put.exprs[0], put.exprs[1]) else { return nil }
        }
        let found = explain(.chain(old), .chain(chain)), put = old.replacing([x: value.withSign(1)]), sides = put.exprs.map { tidy($0) }
        if let found, found.mistake.weight >= 4 { return .wrong(found.mistake, correction: found.latex) }
        guard sides.allSatisfy({ $0.steps < 5 }) else { return nil }
        return .wrong(Mistake(.differentSolution, "Put it into the line above to check: the left side becomes $\(sides[0].latex)$, the right side is $\(sides[1].latex)$.", weight: 7), correction: found?.latex)
    }

    /// `x^{3}-2x^{2}-5x+6 = (x-1)(x+2)(x+3)`: nobody sets a sum equal to its own factors to solve it.
    func wrongFactors(_ chain: Chain, _ before: Derivation) -> Finding? {
        guard chain.isEquation, chain.sides.count == 2, chain.exprs.count == 2, chain.variables.count == 1, let x = chain.variables.first, chain.exprs[0].terms.count > 2, case .product(let all) = chain.exprs[1], all.filter({ $0.depends(on: x) }).count > 2 || all.contains(where: { if case .power = $0 { return true } else { return false } }), let p = algebra.form(chain.exprs[0]), let q = algebra.form(chain.exprs[1]), p.isPolynomial, q.isPolynomial else { return nil }
        let atom = algebra.atom(.variable(x))
        func numbers(_ f: Fraction) -> [Rational] { f.top.coefficients(in: atom).map { $0.constant ?? .zero } }
        guard let top = p.bottom.constant, let below = q.bottom.constant, case let a = numbers(p).compactMap({ $0.divided(by: top) }), case let b = numbers(q).compactMap({ $0.divided(by: below) }), a.count == b.count, a.count > 3, a.last == b.last, a != b, !a[0].isZero, !b[0].isZero,
              chain.exprs[0].terms.count == a.filter({ !$0.isZero }).count, all.allSatisfy({ factor in !factor.depends(on: x) || (algebra.form({ if case .power(let base, _) = factor { return base } else { return factor } }()).map { numbers($0).count == 2 } ?? false) }) else { return nil }
        if a[0] != b[0] { return .wrong(Mistake(.factoring, "The numbers in the brackets multiply to $\(b[0])$, but the last number on the left is $\(a[0])$.", weight: 7)) }
        return .wrong(Mistake(.factoring, "Multiply out to check: this gives $\(tidy(chain.exprs[1]).latex)$.", weight: 7))
    }
}
