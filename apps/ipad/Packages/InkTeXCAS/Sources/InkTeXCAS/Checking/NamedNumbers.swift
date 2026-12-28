import Foundation

/// Complex numbers that have a name on the page: `|z| = 5` and `z^{2} = -7+24i` below `z = 3+4i`.
extension Judge {
    /// The first link of a line about such numbers. `nil` if it may be a new equation, or if nothing can be said.
    mutating func namedNumber(_ left: Expr, _ right: Expr, _ chain: Chain, _ step: Step) -> Finding? {
        guard let values = numbers(left) else { return nil }
        let known = left.replacing(values), other = right.replacing(values), verdict = identity.compare(known, other)
        if verdict.isEqual {
            state.usedNumbers.formUnion(values.keys)
            return .correct()
        }
        if isStillMissing(.chain(Chain(left, .equal, right))) { return nil }
        guard case .different(let diagnosis?) = verdict, known.variables.isEmpty && other.variables.isEmpty ? isResult(left, right, known, diagnosis, chain, step) : isSlip(known, other, diagnosis) else {
            // |z-1| = 2 with z = x+iy
            guard !known.variables.isEmpty, let claim = inParts(.chain(Chain(left, .equal, right))) else { return nil }
            if state.claim != nil { return follow(claim, step) }
            condition(claim.chain!)
            return .silent
        }
        let finding = note(verdict, known, other)
        guard finding != .silent else { return nil }
        state.usedNumbers.formUnion(values.keys)
        return finding.naming(chain.sides[0]!.latex)
    }

    /// What the letters of `e` stand for, if one of them is a complex number.
    private func numbers(_ e: Expr) -> [String: Expr]? {
        guard e.name == nil, !e.usesCalculus, !e.hasOpenPart, !e.hasMatrix, !e.hasPlusMinus else { return nil }
        var values: [String: Expr] = [:]
        for name in e.variables {
            guard let value = state.scope.values[name], !value.hasMatrix, !value.hasPlusMinus, !value.hasOpenPart, !value.usesCalculus, !value.depends(on: name) else { return nil }
            values[name] = value
        }
        return values.values.contains(where: \.isComplex) ? values : nil
    }

    /// `z^{2} = x^{2}+y^{2}+2xyi` with `z = x+iy`
    private func isSlip(_ known: Expr, _ new: Expr, _ diagnosis: Diagnosis) -> Bool {
        diagnosis.isExplained && diagnosis.mistake.weight >= 6 && !new.variables.isEmpty && new.variables.isSubset(of: known.variables)
    }

    /// Whether `left = right` states what comes out. `z^{2} = 3+4i` may as well be the next equation to solve.
    private func isResult(_ left: Expr, _ right: Expr, _ known: Expr, _ diagnosis: Diagnosis, _ chain: Chain, _ step: Step) -> Bool {
        var isNamed = diagnosis.isExplained && diagnosis.mistake.weight >= 6
        // z^{4} = 16 is an equation for z.
        if case .power(let z, let n) = left, z.name != nil, right.rational != nil, n.int != 2 || diagnosis.mistake.kind == .unlikeTerms { isNamed = false }
        if step.isLabelled || state.isInterrupted { return isNamed && right.steps > 0 }
        if isNamed || left.variables.count > 1 || chain.sides.count > 2 { return true }
        // |z|, \bar z, \arg z
        func isPart(_ e: Expr) -> Bool { if case .function(let name, let u) = e { return u.name != nil && [.abs, .conjugate, .arg, .re, .im].contains(name) } else { return false } }
        if left.factors.contains(where: isPart) { return true }
        // 9+24i+16: like terms that are not put together yet
        if right.terms.count > 2 || right.contains(where: { $0 == .power(.i, .two) }) { return true }
        // One of the two parts is right, or both but for the sign.
        let (p, q) = (known.complex([:]), right.complex([:]))
        func isNear(_ a: Double, _ b: Double) -> Bool { abs(abs(a) - abs(b)) <= 1e-9 * max(1, abs(a)) }
        return right.isComplex && (isNear(p.re, q.re) && abs(p.re) > 1e-9 || isNear(p.im, q.im) && abs(p.im) > 1e-9)
    }

    /// `z = x+iy` below `|z-1| = 2`, or `z = 3+4i` after results about another `z`, because the next exercise uses the same letter.
    mutating func renames(_ claim: Claim) -> Bool {
        if let chain = claim.chain, chain.sides.count == 2, let name = chain.solvedName, let old = state.claim?.written, old.variables.contains(name), old.chain?.solvedName == nil, let value = chain.right?.expr, value.isComplex, !value.variables.isEmpty, !value.depends(on: name) {
            define(claim)
            guard let claim = inParts(old) else { return false }
            let both = claim.chain.flatMap(bothParts) ?? claim
            state.claim = Strand(written: both, line: line)
            state.known = both.chains
            return true
        }
        guard let chain = claim.chain, chain.sides.count == 2, let name = chain.solvedName, state.usedNumbers.contains(name), let value = chain.right?.expr, value.variables.isEmpty, let old = state.scope.values[name], !identity.compare(old, value, explains: false).isEqual else { return false }
        startOver()
        state.usedNumbers = []
        define(claim)
        state.claim = Strand(written: claim, line: line)
        return true
    }

    /// `z = \sqrt{2}e^{i\frac{\pi}{4}}` below `z = 1+i`: with the same length or the same angle it is certainly meant as the same number.
    mutating func polarForm(_ chain: Chain) -> Finding? {
        guard chain.isEquation, let name = chain.solvedName, let old = state.scope.values[name], old.isComplex, old.variables.isEmpty, !old.isPolar, let new = chain.right?.expr, new.isPolar, new.variables.isEmpty else { return nil }
        let z = Expr.variable(name), size = state.carried.last { $0.whole == .function(.abs, z) }, angle = state.carried.last { $0.whole == .function(.arg, z) }
        let own = (size?.value ?? .function(.abs, old)) * (.e ^ ((angle?.value ?? .function(.arg, old)) * .i))
        if let line = [size?.line, angle?.line].compactMap({ $0 }).max(), identity.compare(own, new, explains: false).isEqual {
            define(.chain(chain))
            return .correct(follows: line)
        }
        let (p, q, r) = (old.complex([:]), own.complex([:]), new.complex([:]))
        func isPart(_ p: Complex) -> Bool { abs(p.size - r.size) < 1e-6 * p.size || abs(remainder(p.angle - r.angle, 2 * .pi)) < 1e-6 }
        guard r.isFinite, isPart(p) || isPart(q), case let verdict = identity.compare(old, new) else { return nil }
        if verdict.isEqual { return .correct() }
        guard case .different = verdict else { return nil }
        state.usedNumbers.insert(name)
        define(.chain(chain))
        return note(verdict, old, new).naming(chain.sides[0]!.latex)
    }

    /// `z = 2-i` after `x = 2` and `y = -1` with `z = x+iy`
    mutating func composed(_ chain: Chain) -> Finding? {
        guard chain.isEquation, let name = chain.solvedName, let value = state.scope.values[name], value.isComplex, !value.variables.isEmpty, let new = chain.right?.expr, new.variables.isEmpty, value.variables.allSatisfy({ state.found[$0] != nil }) else { return nil }
        let known = value.replacing(state.found), verdict = identity.compare(known, new)
        guard verdict.isEqual || { if case .different = verdict { return true } else { return false } }() else { return nil }
        let fault = state.claim?.fault
        state.scope.values[name] = known
        return verdict.isEqual ? .correct(follows: fault) : note(verdict, known, new).naming(name)
    }

    // MARK: Real and imaginary parts

    /// An equation with real and imaginary parts stands for two.
    mutating func partsStep(_ chain: Chain, _ step: Step) -> Finding? {
        guard let new = bothParts(chain) else { return nil }
        // (x+iy)^{2} = x^{2}-y^{2}+2xyi is no equation.
        switch state.claim == nil ? identity.compare(chain.exprs[0], chain.exprs[1]) : .unknown {
        case .equal: return nil
        case .different(let diagnosis?): if diagnosis.isExplained, diagnosis.mistake.weight >= 6 { return nil }
        default: break
        }
        let above = state.claim?.written.chains ?? [], slip = complexSquare(.chain(chain), state), result = follow(new, step)
        if case .wrong = result, let slip { return slip }
        guard case .wrong(var mistake, _, let follows) = result, above.count == 2, above.allSatisfy(\.isEquation) else { return result }
        let whole = (0..<2).map { side in
            let sum = above[0].exprs[side] + above[1].exprs[side] * .i
            return sum.variables.isEmpty ? tidy(sum) : sum
        }
        if mistake.weight < 5, new.chains.count == 2 {
            let wrong = [0, 1].filter { !Solver.isMultiple(above[$0], new.chains[$0]) }
            if wrong.count == 1 { mistake = Mistake(.complexNumber, "The \(wrong[0] == 0 ? "real" : "imaginary") parts do not follow from the line above, the \(wrong[0] == 0 ? "imaginary" : "real") parts do.", weight: 4) }
        }
        return .wrong(mistake, correction: Chain(whole[0], .equal, whole[1]).latex, follows: follows)
    }

    /// `3x = 6` and `-y = 1` for `3x-iy = 6+i`, where the letters are real
    func bothParts(_ chain: Chain) -> Claim? {
        let names = chain.variables
        guard chain.isEquation, !names.isEmpty, chain.exprs.contains(where: \.isComplex), chain.solvedName == nil else { return nil }
        let isKnown = state.scope.values.contains { ($0.key.first == "z" || $0.key.first == "w") && $0.value.isComplex && names.isSubset(of: $0.value.variables) }
        guard isKnown || [["x", "y"], ["a", "b"], ["u", "v"], ["c", "d"]].contains(names.sorted()) else { return nil }
        let split = ComplexDiagnosis(algebra: algebra, budget: budget)
        guard let a = split.split(chain.exprs[0]), let b = split.split(chain.exprs[1]), !(a.im.isZero && b.im.isZero) else { return nil }
        let equations = [Chain(a.re, .equal, b.re), Chain(a.im, .equal, b.im)].filter { $0.exprs[0] != $0.exprs[1] }
        guard !equations.isEmpty, equations.allSatisfy({ !$0.variables.isEmpty }) else { return nil }
        return equations.count == 1 ? .chain(equations[0]) : .all(equations.map { .chain($0) })
    }

    /// `\sqrt{(x-1)^{2}+y^{2}} = 2` for `|z-1| = 2` with `z = x+iy`
    func inParts(_ claim: Claim) -> Claim? {
        let values = state.scope.values.filter { $0.value.isComplex && !$0.value.variables.isEmpty && !$0.value.hasOpenPart && !$0.value.variables.contains { $0.first == "z" || $0.first == "w" } }
        guard !values.isEmpty, !claim.variables.isDisjoint(with: values.keys), claim.chain?.isEquation == true else { return nil }
        let parts = ComplexDiagnosis(algebra: algebra, budget: budget)
        let result = claim.map { e in parts.real(e.replacing(values)) }
        // Something like \operatorname{Re} is left where the parts are not known.
        return result.exprs.contains(where: { $0.contains { if case .function(let name, let u) = $0 { return name == .abs ? u.isComplex : [.re, .im, .conjugate, .arg].contains(name) } else { return false } } }) ? nil : result
    }
}
