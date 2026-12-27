import Foundation

/// A function or a derivative just above, whose zeros may come next without `= 0` being written for it.
struct CurveAbove: Equatable {
    /// How often it was differentiated.
    var order: Int
    var name: String
    var x: String
    var body: Expr
}

extension Judge {
    /// Keeps the functions of the lines directly above, and forgets them once something else is written.
    mutating func noteCurves(_ claim: Claim, _ finding: Finding, _ before: Derivation) {
        state.curves = []
        guard finding.rank < 2, let chain = claim.chain, chain.sides.count > 1, chain.relations.allSatisfy({ $0 == .equal }), let left = chain.left?.expr, let body = chain.exprs.last, let x = single(.chain(Chain(body, .equal, .zero))), !body.usesCalculus, !body.hasUnknownFunction else { return }
        var new = CurveAbove(order: 0, name: "y", x: x, body: body)
        if case .apply(let name, let order, let places) = left, places == [.variable(x)] { (new.name, new.order) = (name, order) } else if left.name != "y" || x != "x" { return }
        // y = x^{2} and y = 5x-6 meet somewhere.
        if before.curves.contains(where: { $0.name == new.name && $0.order == new.order && $0.body != body }) || state.slopes.others[new.name]?.isEmpty == false { return }
        state.curves = before.curves.suffix(3) + [new]
    }

    /// The slip in `(x-1)(x-6) = 0` or `x = 1 \text{ or } x = 6` below `f(x) = x^{2}-5x+6`. Only an equation that is still close to `f(x) = 0` is compared with it.
    mutating func zerosOfCurve(_ step: Step, _ before: Derivation) -> Finding? {
        guard let (name, x) = before.curves.first.map({ ($0.name, $0.x) }), step.claim.variables.count == 1, step.conditions.isEmpty, step.refused.isEmpty, !step.isCase, !step.isTried, !step.isGiven, isOnlyFunction(name, x, before) else { return nil }
        // x = \frac{6\pm\sqrt{16}}{2} = 3\pm 2 goes on with its own arithmetic.
        if let chain = step.claim.chain, chain.sides.count > 2, chain.left?.expr.name != nil, chain.relations.allSatisfy({ $0 == .equal }) {
            var short = step
            short.claim = .chain(Chain(Array(chain.sides.prefix(2)), [.equal]))
            return zerosOfCurve(short, before)
        }
        // x_{1,2} = 3\pm 2
        let claim = step.claim.exprs.contains(where: \.hasPlusMinus) ? renamed(step.claim) : step.claim
        guard single(claim) == x, let degree = degree(claim, step) else { return nil }
        func zero(_ curve: CurveAbove) -> Chain { Chain(curve.body, .equal, .zero) }
        let same = before.curves.filter { solver.polynomial(zero($0), x)?.count == degree + 1 }
        // The equation may be about any of them.
        guard same.count == 1, let curve = same.first, !before.curves.contains(where: { goesWith(claim, zero($0)) }) else { return nil }
        var judge = self
        judge.state = before
        // As if f(x) = 0 had been written.
        _ = judge.judge(Step(claim: .chain(Chain(name == "y" ? .variable(name) : .apply(name, primes: curve.order, [.variable(x)]), .equal, .zero))))
        let finding = judge.judge(step)
        guard case .wrong(let mistake, _, _) = finding, isClose(claim, zero(curve), x, mistake) else { return turnedTerm(claim, curve, x) ?? oneWrongZero(claim, curve, x) }
        (state.claim, state.origin, state.trail, state.pending) = (judge.state.claim, judge.state.origin, judge.state.trail, judge.state.pending)
        return finding
    }

    /// `x^{2}-5x-6 = 0` for `f(x) = x^{2}-5x+6`
    private func turnedTerm(_ claim: Claim, _ curve: CurveAbove, _ x: String) -> Finding? {
        let zero = Chain(curve.body, .equal, .zero)
        guard let chain = claim.chain, chain.exprs.count == 2, let f = solver.polynomial(zero, x), let g = solver.polynomial(chain, x), f.count == g.count, let a = f.last, let b = g.last else { return nil }
        let turned = f.indices.filter { f[$0] != 0 && abs(f[$0] / a + g[$0] / b) < 1e-9 * abs(f[$0] / a) }, others = f.indices.filter { !turned.contains($0) }
        guard turned.count == 1, others.allSatisfy({ abs(f[$0] / a - g[$0] / b) < 1e-9 * max(1, abs(f[$0] / a)) }),
              let term = chain.exprs.flatMap(\.terms).first(where: { solver.polynomial(Chain($0, .equal, .zero), x)?.lastIndex { $0 != 0 } == turned[0] }) else { return nil }
        return .wrong(Mistake(.wrongSign, "Check the sign in front of \(term.unsigned.1.inline): it does not fit \(name(curve)).", weight: 6), correction: zero.latex)
    }

    /// `x = 1 \text{ or } x = 4` where only 1 is a zero
    private func oneWrongZero(_ claim: Claim, _ curve: CurveAbove, _ x: String) -> Finding? {
        guard case .values(_, let all) = target(claim).asValues, all.count > 1, all.allSatisfy({ $0.variables.isEmpty && !$0.hasPlusMinus && !$0.hasDecimals }) else { return nil }
        let wrong = all.filter { abs(put($0, curve.body, x)) > 1e-9 }
        guard wrong.count == 1, case let value = tidy(curve.body.replacing(x, with: wrong[0])), value.rational != nil else { return nil }
        return .wrong(Mistake(.differentSolution, "Put $\(x)=\(wrong[0].latex)$ into \(name(curve)) to check: it is \(value.inline), not $0$.", weight: 6), correction: solutions(.chain(Chain(curve.body, .equal, .zero)), x))
    }

    /// `x_{1} = 1, x_{2} = 3` below `y = x^{2}-4x+3` and `y = 0`
    func numberedZeros(_ claim: Claim, _ before: Derivation) -> Finding? {
        guard before.scope.functions.isEmpty, before.graphs.count == 1, case let body = before.graphs[0], (before.slopes.values["y"] ?? before.scope.values["y"])?.isZero == true else { return nil }
        let chains = claim.chains, values = chains.compactMap { chain -> Expr? in
            guard chain.isEquation, chain.sides.count == 2, let name = chain.solvedName, name.hasPrefix("x_{"), name.dropFirst(3).dropLast().allSatisfy(\.isNumber), let value = chain.right?.expr, value.variables.isEmpty, !value.hasPlusMinus, !value.hasMatrix else { return nil }
            return value
        }
        guard !values.isEmpty, values.count == chains.count else { return nil }
        let wrong = values.filter { value in
            let steep = body.differentiated(by: "x").replacing("x", with: value).number()
            return !(abs(put(value, body, "x")) <= 1e-9 + (value.hasDecimals ? 1.1 * abs(steep) * value.halfUnit : 0))
        }
        if wrong.isEmpty { return .correct() }
        // x_{3} = 1 below two zeros is another place.
        let last = chains.compactMap { $0.solvedName.flatMap { Int($0.dropFirst(3).dropLast()) } }.max() ?? 0
        guard let degree = solver.polynomial(Chain(body, .equal, .zero), "x").map({ $0.count - 1 }), last <= degree else { return nil }
        guard wrong.count == 1, wrong[0].rational != nil, !wrong[0].hasDecimals, case let height = tidy(body.replacing("x", with: wrong[0])), height.rational != nil else { return nil }
        return .wrong(Mistake(.differentSolution, "Put $x=\(wrong[0].latex)$ into $y=\(body.latex)$ to check: it is \(height.inline), not $0$.", weight: 6), correction: solutions(.chain(Chain(body, .equal, .zero)), "x"))
    }

    private func name(_ curve: CurveAbove) -> String { "$" + (curve.name == "y" ? "y" : curve.name + String(repeating: "'", count: curve.order) + "(\(curve.x))") + "$" }

    private func isOnlyFunction(_ name: String, _ x: String, _ before: Derivation) -> Bool {
        guard before.curves.allSatisfy({ $0.x == x && $0.name == name }), before.scope.functions.keys.allSatisfy({ $0 == name }) else { return false }
        return before.scope.values.allSatisfy { $0.key == name || $0.value.variables.isEmpty }
    }

    private func goesWith(_ claim: Claim, _ zero: Chain) -> Bool {
        switch fit(.chain(zero), claim) {
        case .same, .narrower, .wider, .positiveBranch: return true
        default: return false
        }
    }

    /// The degree of an equation with a zero on one side, or the number of solutions in a list with "or" or `\pm`. `x = 0, x = 4` may as well be the ends of an interval.
    private func degree(_ claim: Claim, _ step: Step) -> Int? {
        if let chain = claim.chain, chain.isEquation, chain.exprs.count == 2, chain.solvedName == nil {
            guard chain.exprs.contains(where: \.isZero), let x = single(claim), let p = solver.polynomial(chain, x) else { return nil }
            return p.count > 1 ? p.count - 1 : nil
        }
        guard case .values(_, let all) = target(claim).asValues, !all.isEmpty else { return nil }
        if all.count == 1, all[0].hasPlusMinus { return 2 }
        return all.count > 1 && (step.latex.contains("\\vee") || step.latex.contains("\\lor") || Words.or.contains { step.latex.contains($0) }) ? all.count : nil
    }

    /// Whether a line is meant to be about the zeros of the function: it has a term or a solution in common with it, and the numbers were not only shifted as for `f(x) = 2`.
    private func isClose(_ claim: Claim, _ zero: Chain, _ x: String, _ mistake: Mistake) -> Bool {
        guard let f = solver.polynomial(zero, x), let a = f.last else { return false }
        guard let chain = claim.chain, chain.solvedName == nil else {
            let isFormula = claim.exprs.contains { $0.hasPlusMinus && $0.contains { if case .sum = $0 { return true } else { return false } } }
            return mistake.weight >= (isFormula || mistake.kind == .factoring ? 5 : 7)
        }
        guard let g = solver.polynomial(chain, x), g.count == f.count, let b = g.last else { return false }
        func isNear(_ p: Double, _ q: Double) -> Bool { abs(p - q) < 1e-9 * max(1, abs(p), abs(q)) }
        let (p, q) = (f.map { $0 / a }, g.map { $0 / b })
        if zip(p, q).dropFirst().allSatisfy(isNear) { return mistake.kind == .partOfSideDivided && mistake.weight >= 5 }
        if chain.exprs.contains(where: { $0.unsigned.1.factors.filter { $0.depends(on: x) }.count > 1 }) {
            let isShared = zip(p, q).dropLast().contains { !isNear($0, 0) && isNear(abs($0), abs($1)) }
            return mistake.kind == .factoring && (isShared || solver.solve(chain.exprs[0], chain.exprs[1], for: x).roots.contains { includes(.chain(zero), x, $0.value) })
        }
        return mistake.weight >= 5
    }
}
