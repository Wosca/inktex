import Foundation

/// Equations that are true for every value for which they make sense, such as `\frac{x}{x-1}-\frac{1}{x-1} = 1`.
extension Judge {
    /// Remembers such an equation, and the first one of those that follow each other: its denominators still count.
    mutating func remember(identity: Strand<Claim>, from first: Claim) {
        if state.bounds.identity == nil || recent != state.bounds.identity { state.bounds.start = first }
        state.bounds.identity = identity
    }

    /// The conditions of the first of these equations.
    private func gaps(_ x: String) -> [Requirement] { state.bounds.start.flatMap { single($0) == x ? $0.requirements(on: x) : nil } ?? [] }

    /// Whether a claim holds wherever its parts have a value.
    private func isAlwaysTrue(_ claim: Claim, _ x: String) -> Bool {
        let needs = claim.requirements(on: x) ?? []
        return region(x).compare(needs.isEmpty ? .allReals : .all(needs.map(\.claim)), claim).map { $0.isEqual && !$0.shared.isEmpty } == true
    }

    /// `0 = 0` or `3 = 5`, if the equation above comes down to it.
    mutating func remains(_ new: Claim) -> Finding? {
        guard let current = recent, let x = single(current.written), current.written.chain?.isEquation == true, let spans = region(x).spans(current.written) else { return nil }
        let name = Expr.variable(x).inline
        if region(x).holds(new, at: 1) {
            guard spans.first?.isEverything == true || isAlwaysTrue(current.written, x) else {
                // 0 = 0 below 2x+3 = 2x+5
                guard spans.isEmpty, current.line == line - 1, current.fault == nil, new.chain?.exprs.allSatisfy({ $0.steps == 0 }) == true, let old = current.written.chain, old.exprs.count == 2, let gap = algebra.form(old.exprs[0] - old.exprs[1])?.constant, !gap.isZero, case let rest = old.exprs.map({ tidy($0.replacing(x, with: .zero)) }), rest.allSatisfy({ $0.rational != nil }), case let (l, r) = (rest[0], rest[1]) else { return nil }
                return .wrong(Mistake(.contradiction, "The \(name) cancels, but $\(l.latex)$ and $\(r.latex)$ stay: they are not equal, so the line above is never true.", weight: 6), correction: "\(l.latex)=\(r.latex)")
            }
            let first = state.origin.flatMap { state.claim == current && isAlwaysTrue($0, x) ? $0 : nil }
            remember(identity: Strand(written: current.written, truth: current.truth, fault: current.fault, line: line), from: first ?? current.written)
            state.bounds.truism = line
            return .correct(note: gaps(x).isEmpty ? "This is always true, so every \(name) is a solution." : "This is always true, so every \(name) for which the first line has a value is a solution.", follows: current.fault)
        }
        // Whether \int_{-\infty}^{\infty}\frac{e^{ix}}{x^{2}+1}dx = \frac{\pi}{e} is false is not known.
        if spans.isEmpty { return new.exprs.allSatisfy { $0.number([:]).isFinite } ? .correct(note: neverTrue(x), follows: current.fault) : nil }
        // 7x-x = 12 and 7 = 12
        guard current.line == line - 1, !isSolved(current.written), spans.count <= 3, spans.allSatisfy(\.isPoint), let chain = new.chain, chain.exprs.count == 2, chain.exprs.allSatisfy({ $0.rational != nil }) else { return nil }
        fail(new, current)
        return .wrong(Mistake(.contradiction, "This can never be true, but the line above does have a solution. Look where the \(name) went.", weight: 3), follows: current.fault)
    }

    /// What `0 = -2` says about the equation, or about the case that is being worked on.
    func neverTrue(_ x: String) -> String {
        let isCase = state.trail.isFormal || state.pending.contains { !$0.isExtra && $0.x == x }
        return "This can never be true, so \(isCase ? "this case has" : "there is") no solution."
    }

    /// `x = 0` below `0 = 0`, although every number solves the equation.
    mutating func notOnly(_ new: Claim, _ step: Step) -> Finding? {
        guard state.bounds.truism == line - 1, let old = state.bounds.identity, let x = single(old.written), single(new) == x, !step.isCase, !step.isGiven, case .values(_, let all) = target(new).asValues, let first = all.first, all.allSatisfy(\.variables.isEmpty) else { return nil }
        let name = Expr.variable(x).inline, needs = gaps(x)
        if needs.isEmpty { return .wrong(Mistake(.noSolution, "The line above is true for every \(name), so every number is a solution, not only \(first.inline)."), correction: "\(x)\\in\\mathbb{R}", follows: old.fault) }
        return .wrong(Mistake(.noSolution, "The line above is true for every \(name), so every number for which the first line has a value is a solution, not only \(first.inline)."), correction: answer(.all(needs.map(\.claim)), like: .solutionSet(.reals), x), follows: old.fault)
    }

    /// `L = \mathbb{R}\setminus\{0, 1\}` for an equation with the denominators `x` and `x-1` that is true otherwise. `L = \mathbb{R}` says too much.
    mutating func allButGaps(_ raw: Claim) -> Finding? {
        guard let identity = state.bounds.identity, recent == identity, raw != .allReals, let x = single(identity.written), raw.variables.isSubset(of: [x]) else { return nil }
        if case .solutionSet = raw {} else if state.bounds.truism != line - 1 || !raw.isBound || raw.isKindOfNumber { return nil }
        let needs = gaps(x), whole = Claim.all(needs.map(\.claim)), claim = raw == .solutionSet(.reals) ? .allReals : raw.about(x)
        guard !needs.isEmpty, let gap = region(x).compare(whole, claim) else { return nil }
        if gap.isEqual { return .correct(follows: identity.fault) }
        let correction = answer(whole, like: raw, x)
        let out = (gap.extra.first { $0.root != nil } ?? gap.extra.first).map { part -> Root in
            if let root = part.root { return root }
            let value = InequalityDiagnosis.sample(part)
            return Root(value: value, expr: Solver.written(value))
        }
        if let out, let reason = state.bounds.start.flatMap({ EquationDiagnosis.undefined(out, x, $0.exprs) }) { return .wrong(Mistake(.extraneousSolution, reason), correction: correction, follows: identity.fault) }
        guard state.bounds.truism != nil, gap.extra.isEmpty, let root = gap.missing.first?.root, gap.missing.count == 1 else { return nil }
        return .incomplete(Mistake(.lostSolution, "$\(x)=\(root.expr.latex)$ is a solution as well."), correction: correction)
    }
}
