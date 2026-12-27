import Foundation

/// The cases of a product that is zero.
extension Judge {
    /// What is multiplied in front of `= 0`, without powers and numbers.
    func factors(_ claim: Claim) -> [Expr] {
        guard let chain = claim.chain, chain.isEquation, let product = chain.exprs[1].isZero ? chain.exprs[0] : chain.exprs[0].isZero ? chain.exprs[1] : nil else { return [] }
        let all = product.unsigned.1.factors.filter { !$0.variables.isEmpty }.map { e -> Expr in
            if case .power(let base, _) = e, !base.variables.isEmpty { return base }
            return e
        }
        return all.count > 1 ? all : []
    }

    private func zero(_ factor: Expr) -> Chain { Chain(factor, .equal, .zero) }

    /// `e^{x}+1 = 0` for `(e^{x}-2)(e^{x}+1) = 0`, and `x^{2} = -1` for `x^{2} = 4 \text{ or } x^{2} = -1`: a case, also without any solution.
    func isFactor(_ new: Claim, of old: Claim) -> Bool {
        guard let chain = new.chain, chain.isEquation, !isSolved(new) else { return false }
        // \cos x = 2 for \cos x = \frac{3\pm 5}{4}
        if let both = old.chain, both.isEquation, both.exprs.contains(where: \.hasPlusMinus) { return [1, -1].contains { sign in Solver.isMultiple(Chain(both.exprs[0].withSign(sign), .equal, both.exprs[1].withSign(sign)), chain) } }
        if case .any(let all) = old { return all.contains { $0.chain.map { Solver.isMultiple($0, chain) } == true } }
        return factors(old).contains { Solver.isMultiple(zero($0), chain) } || old.chain.map { splitsOff(chain, from: $0) } == true
    }

    /// `x^{2}+2x+4 = 0` for `x^{3}-8 = 0`: what is left after a long division.
    private func splitsOff(_ part: Chain, from whole: Chain) -> Bool {
        guard whole.isEquation, whole.exprs.count == 2, part.exprs.count == 2, let f = algebra.form(whole.exprs[0] - whole.exprs[1]), let g = algebra.form(part.exprs[0] - part.exprs[1]), f.isPolynomial, g.isPolynomial, g.atoms.count == 1, f.atoms == g.atoms, let x = g.atoms.first else { return false }
        let degree = g.top.degree(in: x)
        return degree > 1 && f.top.degree(in: x) > degree && (try? algebra.divide(f, g))?.isPolynomial == true
    }

    /// `x-3 = 0` for `(x-2)(x+3) = 0`: a factor that was copied wrongly, while its own case is still open.
    mutating func factorSlip(_ new: Claim) -> Finding? {
        guard let x = single(new), let chain = new.chain, chain.isEquation, !isSolved(new), let own = algebra.form(chain.exprs[0] - chain.exprs[1]), own.isPolynomial else { return nil }
        for (i, old) in state.trail.claims.enumerated().reversed() {
            guard let seen = view(old.written, x), case let all = factors(seen), !all.isEmpty else { continue }
            let later = state.trail.claims[(i + 1)...].compactMap { view($0.written, x) }
            guard let factor = all.first(where: { isLike($0, own.top) && !isDone($0, later, x) }), let whole = algebra.form(factor) else { return nil }
            let isWhole = chain.exprs.contains(where: \.isZero)
            var mistake = Mistake(.wrongSign, "The factor is \(factor.inline), so this case is $\(zero(factor).latex)$.", weight: 6), right = zero(factor)
            // e^{x} = 1 for e^{x}+1
            if !isWhole, let value = whole.top.terms[.one].map(Expr.init), chain.exprs[1].variables.isEmpty {
                let rest = tidy(factor - value)
                right = Chain(rest, .equal, tidy(value.negated))
                mistake = Mistake(.wrongSign, "\(EquationDiagnosis.equation(factor, .zero)) gives \(EquationDiagnosis.equation(rest, right.exprs[1])). The sign turns around.", weight: 6)
            }
            // The other case is not forgotten.
            for pending in state.pending where !pending.isExtra && pending.x == x && fit(pending.parent, seen) == .same { forget(pending) }
            fail(new, Strand(written: seen, truth: old.truth, fault: old.fault, line: old.line))
            return .wrong(mistake, correction: right.latex, follows: old.fault)
        }
        return nil
    }

    /// `x = 4` after `2x = 3` for `(2x-3)(x+4) = 0`: meant for the factor that is still open, with the wrong sign.
    mutating func openRootSlip(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard let x = single(new), case .values(_, let values) = target(new).asValues, values.count == 1, let value = values.first, !value.hasPlusMinus, !value.isZero else { return nil }
        for (i, old) in state.trail.claims.enumerated().reversed() {
            guard let seen = view(old.written, x), case let all = factors(seen), !all.isEmpty else { continue }
            let later = state.trail.claims[(i + 1)...].compactMap { view($0.written, x) }
            guard !later.isEmpty, !allows(seen, x, value), let factor = all.first(where: { solver.polynomial(zero($0), x)?.count == 2 && allows(.chain(zero($0)), x, value.negated) }), !isDone(factor, later, x) else { return nil }
            // It may just as well be a slip in the case that is being worked on.
            if !isSolved(current.written), explain(current.written, new)?.mistake.weight ?? 0 >= 5 { return nil }
            for pending in state.pending where !pending.isExtra && pending.x == x && fit(pending.parent, seen) == .same { forget(pending) }
            fail(new, Strand(written: seen, truth: old.truth, fault: old.fault, line: old.line))
            return .wrong(Mistake(.zeroProduct, "$\(x)=\(value.latex)$ does not make \(factor.inline) zero. Solve $\(factor.latex)=0$: the sign turns around.", weight: 8), correction: solutions(seen, x), follows: old.fault)
        }
        return nil
    }

    /// `x-2 = 6` or `x-2 = 0` below `(x-2)(x+3) = 6`: taken apart as if there were a zero. The second factor goes with the same slip.
    mutating func takenApart(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard let x = single(new), !isSolved(new), let chain = new.chain, chain.isEquation, chain.exprs.count == 2, chain.exprs[1].variables.isEmpty else { return nil }
        func isPart(_ claim: Claim, _ factors: [Expr]) -> Bool { claim.chain.map { part in part.isEquation && factors.contains(part.exprs[0]) } == true }
        for old in state.trail.claims.reversed() {
            guard let whole = old.written.chain, whole.isEquation, whole.exprs.count == 2 else { return nil }
            for (product, value) in [(whole.exprs[0], whole.exprs[1]), (whole.exprs[1], whole.exprs[0])] where value.variables.isEmpty && !value.isZero {
                let parts = product.factors.filter { $0.depends(on: x) }
                guard parts.count > 1, isPart(new, parts) else { continue }
                let roots = solver.solve(chain.exprs[0], chain.exprs[1], for: x).roots
                guard !roots.isEmpty, !roots.contains(where: { includes(old.written, x, $0.value) }) else { return nil }
                if let fault = current.fault, fault > old.line {
                    stand(Strand(written: new, truth: old.truth ?? old.written, fault: fault, line: line))
                    return .correct(follows: fault)
                }
                fail(new, Strand(written: old.written, truth: old.truth, fault: old.fault, line: old.line))
                return .wrong(EquationDiagnosis.notZero(value), correction: solutions(old.truth ?? old.written, x), follows: old.fault)
            }
            if !isSolved(old.written), old.fault == nil { return nil }
        }
        return nil
    }

    /// The other case stands there after all, even if it went wrong: the line that lacked it is complete.
    mutating func forget(_ pending: Derivation.Pending?) {
        guard let pending else { return }
        cleared.insert(pending.line)
        state.pending.removeAll { $0 == pending }
    }

    /// Whether one of the claims settles the case of a factor.
    private func isDone(_ factor: Expr, _ later: [Claim], _ x: String) -> Bool {
        let whole = Claim.chain(zero(factor)), hasSolutions = region(x).stretches(whole)?.isEmpty == false
        return later.contains { claim in
            switch fit(whole, claim) {
            case .same: return true
            case .wider: return hasSolutions
            default: return false
            }
        }
    }

    /// `x = \frac{1\pm 5}{2}` below `x = 1` for `(x-1)(x^{2}+x-6) = 0`: these values are meant for the quadratic factor, the only one that is still open.
    mutating func openFactorSlip(_ new: Claim) -> Finding? {
        guard let x = single(new), isSolved(new), case .values(_, let values) = target(new).asValues, values.contains(where: \.hasPlusMinus) || values.count > 1, values.count < 5 else { return nil }
        for (i, old) in state.trail.claims.enumerated().reversed() {
            guard let seen = view(old.written, x), case let all = factors(seen), !all.isEmpty else { continue }
            func claim(_ values: [Expr]) -> Claim { values.count == 1 ? .chain(Chain(.variable(x), .equal, values[0])) : .any(values.map { .chain(Chain(.variable(x), .equal, $0)) }) }
            let wrong = values.filter { !$0.branches.allSatisfy { allows(seen, x, $0) } }, known = values.filter { !wrong.contains($0) }
            guard wrong.count == 2 || wrong.count == 1 && wrong[0].hasPlusMinus else { return nil }
            let later = state.trail.claims[(i + 1)...].compactMap { view($0.written, x) } + (known.isEmpty ? [] : [claim(known)]), open = all.filter { !isDone($0, later, x) }
            guard open.count == 1, open.count < all.count, case let equation = zero(open[0]), solver.polynomial(equation, x)?.count == 3 else { return nil }
            let isReal = wrong.allSatisfy { $0.branches.allSatisfy { number($0).isFinite } }, found = isReal ? explain(.chain(equation), claim(wrong))?.mistake : nil
            let part = wrong.count == 1 ? equations.formulaPart(wrong[0], equation, x) : nil, mistake = found.flatMap { $0.weight >= 3 ? $0 : nil } ?? part?.mistake, right = known.isEmpty ? .chain(equation) : seen
            for pending in state.pending where !pending.isExtra && pending.x == x { cleared.insert(pending.line) }
            state.pending.removeAll { !$0.isExtra && $0.x == x }
            fail(new, Strand(written: right, truth: old.truth, fault: old.fault, line: old.line))
            return .wrong(mistake ?? Mistake(.differentSolution, "Put the values into \(EquationDiagnosis.equation(open[0], .zero)) to check. The two sides differ."), correction: isReal ? solutions(right, x) : known.isEmpty ? part?.latex : nil, follows: old.fault)
        }
        return nil
    }

    /// Whether only signs differ, or only the number without a letter.
    private func isLike(_ factor: Expr, _ own: Poly) -> Bool {
        guard let form = algebra.form(factor), form.isPolynomial, form.top.terms.count > 1, Set(form.top.terms.keys) == Set(own.terms.keys) else { return false }
        let a = form.top.terms, b = own.terms
        return a.allSatisfy { $0.value.magnitude == b[$0.key]!.magnitude } || a.allSatisfy { $0.key.isOne || $0.value == b[$0.key]! }
    }
}
