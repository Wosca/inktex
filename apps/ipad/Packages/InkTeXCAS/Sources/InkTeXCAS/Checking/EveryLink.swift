import Foundation

/// Many rules look at the first link of a chain only: `y' = -\csc^{2}x = 7(-\csc^{2}x)`. Before the line gets its tick, the links behind it have to hold as well.
private extension Expr {
    /// `(2e^{2\pi i})^{0.5}` has two values.
    var isRootOfComplex: Bool {
        switch self {
        case .root(let a, _): return a.isComplex
        case .power(let a, let n): return a.isComplex && n.rational?.isInteger == false
        default: return false
        }
    }

    /// `-2\pm i` for `\pm i-2`
    var signLast: Expr {
        guard case .sum(let terms) = self, let i = terms.firstIndex(where: \.hasPlusMinus), i == 0, terms.count == 2, !terms[1].hasPlusMinus else { return self }
        return .sum([terms[1], terms[0]])
    }
}

extension Judge {
    mutating func checkedToTheEnd(_ line: Line, _ finding: Finding, below above: Strand<Claim>?) -> Finding {
        guard case .correct = finding else { return finding }
        var isOpen = false
        for chain in line.steps.flatMap(\.claim.chains) where chain.sides.count > 2 && chain.modulus == nil {
            if let step = line.steps.first, let result = strayRate(chain, step) { return result }
            for i in 1..<(chain.sides.count - 1) where chain.relations[i] == .equal && !Deadline.isOver {
                guard let a = chain.sides[i]?.expr, let b = chain.sides[i + 1]?.expr, a != b else { continue }
                isOpen = isOpen || isOff(a, b, below: above)
                guard let slip = slip(a, b) else { continue }
                guard case .wrong = slip else {
                    isOpen = true
                    continue
                }
                state.expression = Strand(written: chain.exprs.last!, truth: a, fault: self.line, line: self.line)
                if let name = chain.left?.expr.name, chain.exprs.last!.variables.isEmpty { state.scope.values[name] = chain.exprs.last! }
                return slip
            }
        }
        return isOpen ? .silent : finding
    }

    /// `y' = \frac{18-54}{27-18} = -1`: nothing can be said about the first link, but the last one is plain arithmetic.
    func falseNumbers(_ line: Line) -> Finding? {
        if let finding = falseTurn(line) { return finding }
        // x = 0:\ \sqrt{1} = -1 \text{ false}
        guard !state.hasOtherArithmetic, !state.hasMatrixLetters, !line.steps.contains(where: { $0.isNoted || Remarks.refuses($0.latex) }) else { return nil }
        for chain in line.steps.flatMap(\.claim.chains) where chain.sides.count > 2 && chain.modulus == nil {
            for i in 1..<(chain.sides.count - 1) where chain.relations[i] == .equal && !Deadline.isOver {
                guard let a = chain.sides[i]?.expr, let b = chain.sides[i + 1]?.expr, a != b, a.variables.isEmpty, b.variables.isEmpty else { continue }
                if let finding = offBranches(a, b) { return finding }
                guard !a.hasDecimals, !b.hasDecimals, !a.hasMatrix, !b.hasMatrix, !a.hasUnknownFunction, !b.hasUnknownFunction, let p = algebra.form(a)?.constant, let q = algebra.form(b)?.constant, p != q else { continue }
                // \frac{61}{2} = 30 may be rounded.
                if q.isInteger, !p.isInteger, abs(p.double - q.double) < 1 { continue }
                var other = self
                if case .wrong(let mistake, let correction, _) = other.rewrite(Strand(written: a, line: self.line), b, isCertain: true) { return .wrong(mistake, correction: correction) }
            }
        }
        return nil
    }

    /// `\frac{-4\pm2i}{2} = -1\pm i`
    private func offBranches(_ a: Expr, _ b: Expr) -> Finding? {
        guard a.hasPlusMinus, b.hasPlusMinus, a.isComplex || b.isComplex, a.variables.isEmpty, b.variables.isEmpty, !a.hasDecimals, !b.hasDecimals, !a.hasMatrix, !b.hasMatrix else { return nil }
        let p = [1.0, -1].map { a.complex([:], sign: $0) }, q = [1.0, -1].map { b.complex([:], sign: $0) }
        guard (p + q).allSatisfy(\.isFinite), !p.allSatisfy({ z in q.contains { Solver.isNear(z, $0) } }) else { return nil }
        let right = tidy(a).signLast
        return .wrong(Mistake(.arithmetic, "Check \(a.inline): it is \(right.inline), not \(b.inline).", weight: 5), correction: right.latex)
    }

    /// `e^{i\pi} = 1`
    private func falseTurn(_ line: Line) -> Finding? {
        for chain in line.steps.flatMap(\.claim.chains) where chain.exprs.count > 1 && chain.modulus == nil && chain.exprs.allSatisfy(\.variables.isEmpty) {
            for (i, relation) in chain.relations.enumerated() where relation == .equal && i + 1 < chain.sides.count {
                guard let a = chain.sides[i]?.expr, let b = chain.sides[i + 1]?.expr, a.contains(where: { if case .power(.e, let n) = $0 { return n.isComplex } else { return false } }), !a.contains(where: \.isRootOfComplex), !b.hasUnknownFunction, !a.hasUnknownFunction, !a.hasMatrix, !b.hasMatrix, case let (p, q) = (a.complex([:]), b.complex([:])), p.isFinite, q.isFinite else { continue }
                guard hypot(p.re - q.re, p.im - q.im) > 0.05 * max(1, hypot(p.re, p.im)), case let right = tidy(a), right != a, !line.steps.contains(where: { $0.isNoted || Remarks.refuses($0.latex) }) else { continue }
                return .wrong(Mistake(.complexNumber, "Check \(a.inline): $e^{i\\varphi}=\\cos\\varphi+i\\sin\\varphi$, so it is \(right.inline), not \(b.inline).", weight: 6), correction: Chain(a, .equal, right).latex)
            }
        }
        return nil
    }

    /// `y' = 4x = 6` for `y = x^{2}` at `x = 3`, or `y' = \frac{2}{2y} = \frac{1}{2\sqrt{x}}`: the end is right, but what stands before it is not the derivative.
    private func strayRate(_ chain: Chain, _ step: Step) -> Finding? {
        guard let left = chain.left?.expr, !state.hasMatrixLetters, let rate = rate(left), let body = curveValue(rate.y), body.variables.count == 1, let x = body.variables.first, chain.variables.isSubset(of: [x, rate.y]), !body.usesCalculus, !body.hasUnknownFunction else { return nil }
        let path = Array(repeating: x, count: rate.order), y = rate.y
        // x^{2}+y^{2} = 25 came after y = x^{2} and is about another y.
        if let source = state.slopes.source, source.sides.count == 2, source.variables.contains(y), source.exprs.count == 2, Compare.values(source.exprs[0].replacing(y, with: body), source.exprs[1].replacing(y, with: body)) == .different { return nil }
        func slope(_ e: Expr) -> Expr { path.reduce(e) { $0.differentiated(by: $1) } }
        var all = [slope(body)] + (state.slopes.others[y] ?? []).map(slope)
        if let own = state.slopes.last(y, path, of: body), own.line < line { all.append(own.written) }
        guard !all[0].isUndefined else { return nil }
        for i in 1..<(chain.sides.count - 1) where chain.relations[i - 1] == .equal && chain.relations[i] == .equal && !Deadline.isOver {
            guard let side = chain.sides[i]?.expr, !side.variables.isEmpty, side.variables.isSubset(of: [x, y]), !side.usesCalculus, !side.hasOpenPart, !side.hasUnknownFunction, !side.hasPlusMinus, !side.hasMatrix else { continue }
            let new = side.replacing(y, with: body)
            guard all.allSatisfy({ Compare.values($0, new) == .different }) else { continue }
            if let place = known(x), all.contains(where: { Compare.values($0.replacing(x, with: place), new.replacing(x, with: place)) != .different }) { continue }
            var other = self
            let lower = path.dropLast().reduce(body) { $0.differentiated(by: $1) }
            if let mistake = DerivativeDiagnosis(algebra: algebra, budget: budget).slip(lower, x, new), mistake.weight >= 3 { return .wrong(mistake, correction: all[0].neat.latex) }
            if case .wrong(let mistake, let correction, _)? = other.differs(Slope(name: y, path: path, body: body), all[0], nil, new, step) { return .wrong(mistake, correction: correction) }
            return .silent
        }
        return nil
    }

    /// `v = 20-10t = 11` right below `t = 1`, or `z^{3}-1 = 3` with `z^{2}+z+1 = 0` on the page
    private func isOff(_ a: Expr, _ b: Expr, below above: Strand<Claim>?) -> Bool {
        let names = a.variables.union(b.variables)
        func isPlain(_ e: Expr) -> Bool { !(e.usesCalculus || e.hasOpenPart || e.hasUnknownFunction) && !(e.hasPlusMinus || e.hasMatrix || e.isUndefined || e.hasDecimals) }
        guard names.count == 1, let x = names.first, isPlain(a), isPlain(b), Compare.values(a, b) == .different else { return false }
        if b.variables.isEmpty, !b.isZero, let above, above.line == line - 1, let chain = above.written.chain, chain.solvedName == x, let place = chain.right?.expr, place.rational != nil { return Compare.values(a.replacing(x, with: place), b) == .different }
        let written: [Chain] = state.known + (state.claim?.written.chains ?? [])
        let facts = written.filter { (chain: Chain) -> Bool in chain.isEquation && chain.sides.count == 2 && chain.variables == [x] && chain.solvedName == nil && !chain.exprs.contains(where: \.hasDecimals) }
        guard let fact = facts.last, facts.allSatisfy({ $0 == fact }), let roots = solver.complexValues(.chain(fact), x), !roots.isEmpty else { return false }
        return roots.allSatisfy { root in
            let (p, q) = (a.complex([x: root], sign: 1), b.complex([x: root], sign: 1))
            return p.size.isFinite && q.size.isFinite && (p - q).size > 1e-4 * max(1, p.size, q.size)
        }
    }

    /// `nil` if `a = b` holds, or rests on something else on the page. `.silent` if it does not hold and nobody can say why.
    private func slip(_ a: Expr, _ b: Expr) -> Finding? {
        if let finding = offBranches(a, b) ?? lostPower(a, b) { return finding }
        guard !state.hasMatrixLetters, !state.letters.areMatrices, !a.hasMatrix, !b.hasMatrix, !a.hasPlusMinus, !b.hasPlusMinus, !a.contains(where: \.isUndefined), !b.contains(where: \.isUndefined) else { return nil }
        let isNever = isNever(a, b)
        guard isNever || isAboutTheSame(a, b) else { return nil }
        var other = self
        let finding = other.rewrite(Strand(written: a, line: line), b, isCertain: true)
        if case .wrong = finding { return finding }
        guard finding == .silent || !finding.isAccepted else { return nil }
        // y'' = 2 = 3
        guard isNever, a.variables.isEmpty, !state.hasOtherArithmetic else { return .silent }
        return .wrong(Mistake(.arithmetic, "$\(a.latex)$ and $\(b.latex)$ are different numbers, so there is no equals sign between them.", weight: 5))
    }

    /// `x^{3}+C = x^{2}`: whatever C is, the rest is something else.
    private func lostPower(_ a: Expr, _ b: Expr) -> Finding? {
        guard !b.variables.isEmpty, !a.usesCalculus, !b.usesCalculus, !b.hasUnknownFunction, let c = a.terms.compactMap(\.name).first(where: Expr.isConstantOfIntegration), !b.depends(on: c), a.variables == b.variables.union([c]), case let rest = a.replacing(c, with: .zero), let gap = algebra.form(rest - b), gap.constant == nil, Compare.values(rest, b) == .different else { return nil }
        var other = self
        if case .wrong(let mistake, let correction, _) = other.rewrite(Strand(written: rest, line: line), b, isCertain: true) { return .wrong(mistake, correction: correction) }
        return .silent
    }

    /// `6x = 6x+1`, `x = 7x`, `28 = 29`: nothing on the page can make that right.
    private func isNever(_ a: Expr, _ b: Expr) -> Bool {
        guard a.variables == b.variables, !a.usesCalculus, !b.usesCalculus, !a.hasDecimals, !b.hasDecimals, !a.isZero, !b.isZero else { return false }
        if a.variables.isEmpty { return a.rational.map { x in b.rational.map { $0 != x && $0.isInteger && x.isInteger } ?? false } ?? false }
        guard !a.variables.contains(where: Expr.isConstantOfIntegration) else { return false }
        if let gap = algebra.form(.sum([a, .multiply([.minusOne, b])]))?.constant, !gap.isZero { return true }
        return algebra.form(.quotient(a, b))?.constant.map { !$0.isOne } ?? false
    }

    /// Whether both sides are about the same letters, with nothing else on the page that could make them equal.
    private func isAboutTheSame(_ a: Expr, _ b: Expr) -> Bool {
        // f(3) may have been worked out wrongly above.
        func isCall(_ e: Expr) -> Bool { e.contains { if case .apply(_, 0, _) = $0 { return true } else { return false } } }
        guard !isCall(a), !isCall(b) else { return false }
        let (p, q) = (plain(a), plain(b))
        // u'v+uv' = 2x\sin x+x^{2}\cos x puts something in, 2x-4 = 0 asks for x.
        guard p.variables == q.variables, p.variables.isEmpty == a.variables.isEmpty, case .different = identity.compare(p, q, explains: false) else { return false }
        // x^{3} = x^{2}+x = 2x+1 with x^{2} = x+1
        let facts = state.known + (state.claim?.written.chains ?? []) + state.trail.claims.flatMap { $0.written.chains }
        return p.variables.isEmpty || !facts.contains { $0.isEquation && $0.sides.count == 2 && $0.solvedName == nil && $0.exprs[0].name == nil && !isPlainRate($0.exprs[0]) && !$0.variables.isDisjoint(with: p.variables) }
    }

    /// With everything known put in, and letters for `y'` and the like
    private func plain(_ e: Expr) -> Expr {
        let e = state.scope.resolve(e)
        return e.hasOpenPart ? worked(e).lettered : e
    }
}
