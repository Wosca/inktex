import Foundation

/// Lines that nothing above leads to, but which cannot be true next to what stands on the page.
extension Judge {
    func contradiction(_ claim: Claim, _ step: Step, _ before: Derivation) -> Finding? {
        guard let chain = claim.chain, chain.modulus == nil, !before.hasOtherArithmetic, !before.hasMatrixLetters, step.conditions.isEmpty, chain.sides.count == chain.exprs.count, chain.exprs.count > 1, !chain.exprs.contains(where: { $0.hasMatrix || $0.hasPlusMinus }) else { return nil }
        if let finding = noValue(chain) ?? plainLink(chain) ?? farOff(chain) { return finding }
        guard chain.isEquation, chain.exprs.count == 2 else { return nil }
        return (hasOwnName(step, claim, in: before) ? nil : divided(chain, before) ?? zeroProduct(chain, before)) ?? fromRoots(chain, before)
    }

    /// `\arccos(2.25) = 1.32`, `\sin^{-1}(3.5) = 30^{\circ}`, `\log_{1}\frac{20}{3} = 2.74`
    private func noValue(_ chain: Chain) -> Finding? {
        for i in chain.relations.indices where chain.relations[i].claimsEquality {
            for (e, other) in [(chain.exprs[i], chain.exprs[i + 1]), (chain.exprs[i + 1], chain.exprs[i])] {
                guard e.variables.isEmpty, other.variables.isEmpty, !e.isComplex, !other.isComplex, !e.hasUnknownFunction, number(other).isFinite, !number(e).isFinite else { continue }
                var hint: String?
                _ = e.contains { node in
                    guard hint == nil else { return true }
                    switch node {
                    case .function(let f, let u) where f == .arcsin || f == .arccos:
                        let value = number(u)
                        if value.isFinite, abs(value) > 1 + 1e-9 { hint = "The \(f == .arcsin ? "sine" : "cosine") of an angle is never \(value > 1 ? "greater than $1$" : "less than $-1$"), so \(Expr.function(f, u).inline) has no value." }
                    case .log(let base, _) where number(base) == 1: hint = "$1$ cannot be the base of a logarithm: every power of $1$ is $1$."
                    default: break
                    }
                    return hint != nil
                }
                if let hint { return .wrong(Mistake(.domain, hint, weight: 7)) }
            }
        }
        return nil
    }

    /// `\frac{602}{29} \approx \frac{600}{30} = 19`: after the sign for "about", a plain calculation still has to be right.
    private func plainLink(_ chain: Chain) -> Finding? {
        guard chain.relations.count > 1, chain.relations.contains(.approximately) else { return nil }
        for i in chain.relations.indices where chain.relations[i] == .equal {
            let (a, b) = (chain.exprs[i], chain.exprs[i + 1])
            guard WrittenNumber(a) == nil, a.variables.isEmpty, !a.isComplex, a.percentage == nil, let new = WrittenNumber(b), b.percentage == nil, let shown = new.exact, let unit = new.unitExact, let exact = algebra.form(a)?.constant, exact != shown else { continue }
            guard let digits = exact.divided(by: unit), digits.isInteger else { continue }
            let gap = abs((exact - shown).double)
            // 48\cdot 52 = 2500
            if new.coarseUnit > new.unit, gap <= new.coarseUnit / 2 { continue }
            guard gap < 0.6 * max(abs(exact.double), abs(shown.double)) else { continue }
            let right = exact.isInteger || !a.hasDecimals && !b.hasDecimals ? exact.description : String(format: "%.\(max(0, min(8, Int(clamped: (-log10(new.unit)).rounded()))))f", exact.double)
            return .wrong(Mistake(.arithmetic, "Check \(a.inline): it is $\(right)$, not \(b.inline).", weight: 7), correction: right)
        }
        return nil
    }

    /// `x = 2\pi` below `2x = 2\pi`, although it solves the equation further up
    private func divided(_ new: Chain, _ before: Derivation) -> Finding? {
        guard let old = before.claim, old.line == line - 1, old.fault == nil, let above = old.written.chain, above.isEquation, above.exprs.count == 2, above.solvedName == nil, let x = new.solvedName, let value = new.right?.expr, above.variables == new.variables, above.exprs.contains(where: { $0.variables.contains(x) }),
              !(above.exprs + [value]).contains(where: { $0.usesCalculus || $0.hasUnknownFunction || $0.hasPlusMinus || $0.isComplex || $0.hasDecimals }), above.variables.isDisjoint(with: Cycles.counters) else { return nil }
        // b = 10-a below ab = 21 comes from a+b = 10.
        guard above.variables.count == 1 || !(before.known + before.trail.claims.flatMap { $0.written.chains }).contains(where: { $0 != above && $0.sides.count > 1 && !$0.variables.isDisjoint(with: above.variables) }) else { return nil }
        // 2x = 2\pi or \omega T = 2\pi, but not x+y = 5
        guard let k = above.exprs.firstIndex(where: { $0.depends(on: x) }), !above.exprs[1 - k].depends(on: x), case .product(let all) = above.exprs[k], all.filter({ $0.depends(on: x) }) == [.variable(x)], !above.exprs[1 - k].isZero, !isSolvedRow(new, above) else { return nil }
        let factor = Expr.times(all.filter { !$0.depends(on: x) }), right = Expr.quotient(above.exprs[1 - k], factor)
        guard case .different = identity.compare(right, value, explains: false), let shown = algebra.form(right).map(algebra.expr) else { return nil }
        return .wrong(Mistake(.oneSided, "Divide both sides of $\(above.latex)$ by \(factor.inline). This value does not fit that line.", weight: 6), correction: "\(Expr.variable(x).latex)=\(shown.latex)", follows: old.fault)
    }

    /// `\sin(kL) = 3` below `A\sin(kL) = 0`, `a(1+x) = 3` below `a+ax = 0`
    private func zeroProduct(_ new: Chain, _ before: Derivation) -> Finding? {
        guard let old = before.claim, old.line == line - 1, let above = old.written.chain, above.isEquation, above.exprs.count == 2, let k = above.exprs.firstIndex(where: \.isZero), !above.exprs[1 - k].isZero else { return nil }
        let whole = above.exprs[1 - k]
        guard let j = new.exprs.firstIndex(where: { $0.variables.isEmpty }), case let (value, side) = (new.exprs[j], new.exprs[1 - j]), !value.isZero, number(value).isFinite, abs(number(value)) > 1e-9, side.name == nil, !side.variables.isEmpty, side.variables.isSubset(of: whole.variables),
              ![whole, side].contains(where: { $0.usesCalculus || $0.hasUnknownFunction || $0.hasPlusMinus || $0.isComplex }) else { return nil }
        // \sqrt{x} = 3 below \sqrt{x} = 0, with \sqrt{x}(\sqrt{x}-3) = 0 further up: the other case
        if let x = single(.chain(new)), case let above = Judge(before, line: line, budget: budget), let problem = above.problem(x), problem != old.written, above.belongs(.chain(new), to: problem) { return nil }
        let rest = String(value.latex)
        if let p = algebra.form(whole), let q = algebra.form(side), !q.isZero, let ratio = algebra.form(.quotient(algebra.expr(p), algebra.expr(q))), ratio.constant != nil {
            return .wrong(Mistake(.arithmetic, "The line above says that this is $0$, not $\(rest)$.", weight: 6), correction: "\(side.latex)=0", follows: old.fault)
        }
        // 2x = 6 below 2x(y-3) = 0 is another case.
        guard whole.factors.count > 1, side.factors.allSatisfy({ whole.factors.contains($0) || $0.variables.isEmpty }), side.terms.count > 1 || side.contains(where: { if case .function = $0 { return true } else { return false } }) || side.factors.filter({ !$0.variables.isEmpty }).count > 1 else { return nil }
        return .wrong(Mistake(.zeroProduct, "A product is $0$ only where one of its factors is $0$, so this has to be $0$, not $\(rest)$.", weight: 6), correction: "\(side.latex)=0", follows: old.fault)
    }

    /// `x^{2}-6x+10 = 0` for the solutions `x_{1} = 2` and `x_{2} = 5`
    private func fromRoots(_ new: Chain, _ before: Derivation) -> Finding? {
        guard before.trail.claims.allSatisfy({ $0.written.chains.allSatisfy { $0.solvedName != nil || $0.variables.count > 1 } }), let x = new.variables.first, new.variables.count == 1, new.solvedName == nil else { return nil }
        let own = before.found.merging(before.scope.values) { $1 }.filter { $0.key.hasPrefix(x + "_{") && $0.value.variables.isEmpty }.sorted { $0.key < $1.key }
        guard own.count == 2, let p = own[0].value.rational, let q = own[1].value.rational, let all = solver.polynomial(new, x), all.count == 3 else { return nil }
        let sum = p + q, product = p * q, middle = all[1] / all[2], last = all[0] / all[2]
        let hasSum = abs(middle + sum.double) < 1e-9, hasProduct = abs(last - product.double) < 1e-9
        guard hasSum != hasProduct else { return nil }
        let right = Expr.sum([.power(.variable(x), .two), .multiply([Expr(-sum), .variable(x)]), Expr(product)]).neat.latex
        let names = "$\(own[0].key)", hint = hasProduct ? "\(names)+\(own[1].key)=\(sum)$, and the number in front of $\(x)$ is its opposite." : "\(names)\\cdot \(own[1].key)=\(product)$ is the number at the end."
        return .wrong(Mistake(.coefficient, hint, weight: 6), correction: "\(right)=0")
    }
}
