import Foundation

/// Solutions side by side that are worked out where they stand: `x_{1} = \frac{7+1}{2} = 4, x_{2} = \frac{7-1}{2} = 3`.
extension Judge {
    /// First the calculations on their own, then the values as solutions of the line above.
    mutating func workedValues(_ all: [Claim], _ step: Step) -> Finding? {
        let chains = all.compactMap(\.chain)
        guard state.claim != nil, chains.count == all.count, chains.contains(where: { $0.sides.count > 2 }), let x = chains.first?.left?.expr.name, chains.allSatisfy({ isWorkedOut($0, x) }) else { return nil }
        var slip = Finding.silent
        for chain in chains where chain.sides.count > 2 {
            var judge = self
            judge.startOver()
            slip = Finding.worse(slip, judge.judge(Claim.chain(chain), step))
        }
        func values(_ side: (Chain) -> Side?) -> Claim { .any(chains.map { .chain(Chain([$0.left, side($0)], [.equal])) }) }
        guard case .wrong(let mistake, let correction, _) = slip else { return judge(values { $0.sides[1] }, step) }
        let fault = state.claim?.fault
        switch judge(values(\.right), step) {
        case .wrong(_, let whole, _), .incomplete(_, let whole): return .wrong(mistake, correction: whole ?? correction, follows: fault)
        default: return .wrong(mistake, correction: correction, follows: fault)
        }
    }

    /// `x = \frac{7+1}{2} = 4`
    private func isWorkedOut(_ chain: Chain, _ x: String) -> Bool {
        chain.left?.expr.name == x && chain.modulus == nil && chain.sides.count > 1 && chain.sides.count == chain.exprs.count && chain.relations.allSatisfy(\.claimsEquality) && chain.exprs.dropFirst().allSatisfy(\.variables.isEmpty)
    }

    /// Notes solutions that stand on the page because they were tried: `x = -2: 0 = 0`, `P(-2) = 0`, `\text{try } x = -2`, `x+2 \text{ is a factor}`.
    /// - Returns: Whether that is all that the line says.
    mutating func noteTrial(_ step: Step) -> Bool {
        guard let x = state.claim.flatMap({ single($0.written) }), let problem = problem(x), problem.chain?.isEquation == true else { return false }
        var values = (step.conditions + (step.isTried ? [step.claim] : [])).compactMap { plainValues($0)[x] }
        if let chain = step.claim.chain, chain.sides.count > 1, chain.exprs.last?.isZero == true, case .apply(_, 0, let place)? = chain.left?.expr, place.count == 1 { values += place.filter(\.variables.isEmpty) }
        if step.isTried, let factor = step.claim.chain, factor.isEquation, factor.solvedName == nil, factor.variables == [x] {
            state.trail.seen += solver.solve(factor.exprs[0], factor.exprs[1], for: x).roots.map(\.value).filter { includes(problem, x, $0) }
            return true
        }
        let found = values.map(number).filter(\.isFinite), right = found.filter { includes(problem, x, $0) }
        state.trail.seen += right.filter { !state.trail.seen.contains($0) }
        return step.isTried && right.count < found.count
    }

    /// The solutions `x_{1}`, `x_{2}` above, by name.
    func numbers(of x: String) -> [String: Expr] { state.trail.values.filter { $0.key.hasPrefix(x + "_{") } }

    /// Whether `x_{2} = 2, x_{3} = -3` leave the name `x_{1}` for the one solution that is still missing: it was seen in the factor that is gone.
    func isNumberedOn(_ pending: Derivation.Pending) -> Bool {
        let given = numbers(of: pending.x).keys.compactMap { Int($0.dropFirst(pending.x.count + 2).dropLast()) }
        guard let first = given.min(), first > 1, let gap = region(pending.x).compare(pending.parent, .any(pending.parts.filter(isSolved))), !gap.isCoarse else { return false }
        return gap.missing.count == first - 1 && gap.missing.allSatisfy { $0.root != nil } && gap.shared.count == given.count
    }

    /// `x_{2} = 6` next to `x_{1} = 6` for `x^{2} = 36`, or `\{-2-5i, -2-5i\}`: one solution stands there twice, and another one is missing.
    mutating func countOnce(_ step: Step, _ claim: Claim, _ finding: Finding) -> Finding {
        if case .wrong = finding { state.trail.mistaken.formUnion(numberedValues(step.claim).keys) }
        guard case .correct(_, nil) = finding, let x = single(claim), let problem = problem(x), let chain = problem.chain, chain.isEquation, chain.exprs.count == 2 else { return finding }
        let own = numberedValues(step.claim).filter { !$0.value.hasPlusMinus }, names = numbers(of: x).filter { !$0.value.hasPlusMinus }.merging(own) { $1 }
        func isTwice(_ name: String, _ value: Expr) -> Bool { names.contains { $0.key != name && !state.trail.mistaken.contains($0.key) && Solver.isNear($0.value.complex([:]), value.complex([:])) } }
        var listed: [Expr] = []
        if case .values(_, let all) = target(claim).asValues { listed = all.flatMap(\.branches) }
        let values = own.isEmpty ? isSolved(claim) ? listed : [] : Array(names.values), numbers = values.map { $0.complex([:]) }
        let twice = own.isEmpty ? values.indices.first { i in numbers[..<i].contains { Solver.isNear($0, numbers[i]) } }.map { values[$0] } : own.first { isTwice($0.key, $0.value) }?.value
        // The double solution of (x-1)(x-4)^{2} = 0 may stand there twice.
        guard let twice, numbers.allSatisfy(\.isFinite), let all = singleRoots(chain, x, twice.complex([:])) else { return finding }
        let left = all.filter { root in !numbers.contains { Solver.isNear(root, $0) } }, reals = left.filter { abs($0.im) < 1e-9 && isWanted($0.re, x, seen: []) }.map(\.re)
        guard left.count > reals.count ? left.contains(where: { abs($0.im) > 1e-9 }) : !reals.isEmpty else { return finding }
        for old in state.pending where !old.isExtra && old.x == x && old.line < line { cleared.insert(old.line) }
        state.pending.removeAll { !$0.isExtra && $0.x == x }
        state.pending.append(.init(line: line, x: x, values: reals, parent: problem, parts: values.map { .chain(Chain(.variable(x), .equal, $0)) }))
        let roots = solver.solve(chain.exprs[0], chain.exprs[1], for: x).roots.filter { root in reals.contains { abs($0 - root.value) <= 1e-7 * max(1, abs($0)) } }
        let rest = roots.isEmpty ? "Another one is missing." : text(x, roots, like: claim) + (roots.count == 1 ? " also works." : " also work.")
        return .incomplete(Mistake(.lostSolution, "\(twice.inline) stands here twice. " + rest), correction: left.count > reals.count ? nil : solutions(problem, x, like: claim))
    }

    /// All solutions of an equation, if `z` is one that it has only once.
    private func singleRoots(_ chain: Chain, _ x: String, _ z: Complex) -> [Complex]? {
        if let p = solver.polynomial(chain, x) {
            let slope = p.indices.dropFirst().reversed().reduce(Complex(0)) { $0 * z + Complex(Double($1) * p[$1]) }
            return p.count > 2 && slope.size > 1e-6 * p.map(abs).max()! ? Roots.all(p) : nil
        }
        let found = solver.solve(chain.exprs[0], chain.exprs[1], for: x), h = 1e-4 * max(1, abs(z.re))
        func gap(_ value: Double) -> Double { chain.exprs[0].number([x: value]) - chain.exprs[1].number([x: value]) }
        guard abs(z.im) < 1e-9, !found.hasMany, found.isComplete, abs(gap(z.re + h) - gap(z.re - h)) > 2e-3 * h else { return nil }
        return found.roots.map { Complex($0.value) }
    }

    /// `x = \sin^{-1} 2` or `x = \sqrt{-4}` was only the way to "no solution", and so is `x = \ln 3, x = \ln(-2)` to `x = \ln 3`.
    mutating func takeBack(_ old: Strand<Claim>, before new: Claim) {
        guard case .values(let x, let all) = target(old.written).asValues, all.variables.isEmpty, case let values = all.flatMap(\.branches).map(number), values.contains(where: { !$0.isFinite }), values.allSatisfy({ !$0.isFinite || includes(new, x, $0) }) else { return }
        guard old.written != state.origin, new == .noSolution || values.contains(where: \.isFinite) else { return }
        guard old.fault == nil || old.fault == old.line && old.truth.map({ fit($0, new) == .same }) == true else { return }
        cleared.insert(old.line)
        state.pending.removeAll { $0.line == old.line }
    }
}
