import Foundation

/// Lines that stand beside the working and do not take the place of the equation: conditions, substitutions, and solutions that are thrown out.
extension Judge {
    /// Whether a claim only limits the unknown: `x > 0`, `x \neq 3`, `x \in [0, 2\pi]`.
    private func isLimit(_ claim: Claim) -> Bool {
        if case .all(let all) = claim { return all.allSatisfy(isLimit) }
        return claim.isBound && single(claim) != nil
    }

    /// Splits off the conditions of a line, and reads equations side by side as alternatives where no value could solve all of them: `x-2 = 0, x-3 = 0`.
    func arranged(_ claim: Claim, _ latex: String) -> (claim: Claim, given: [Claim]) {
        if let chain = claim.chain, let (link, bound) = boundedLink(chain) { return (.chain(link), [.chain(bound)]) }
        if case let plain = withoutSign(claim), plain != claim { return (plain, []) }
        // x = y = 4
        if let chain = claim.chain, chain.sides.count > 2, chain.exprs.count == chain.sides.count, chain.modulus == nil, chain.relations.allSatisfy({ $0 == .equal }), let value = chain.exprs.last, WrittenNumber(value) != nil, case let names = chain.exprs.dropLast().compactMap(\.name), names.count == chain.exprs.count - 1, Set(names).count == names.count {
            return (.all(names.map { .chain(Chain(.variable($0), .equal, value)) }), [])
        }
        guard case .all(let all) = claim else { return (claim, []) }
        let bounds = all.filter(isLimit), rest = all.filter { !isLimit($0) }
        if !bounds.isEmpty, !rest.isEmpty { return (alternatives(rest.count == 1 ? rest[0] : .all(rest), latex), bounds) }
        return (alternatives(claim, latex), [])
    }

    /// `u = x^{2} \geq 0` as `u = x^{2}` and `u \geq 0`, below an equation for `x`
    private func boundedLink(_ chain: Chain) -> (Chain, Chain)? {
        guard chain.sides.count == 3, chain.exprs.count == 3, chain.relations[0] == .equal, chain.relations[1].isInequality, let u = chain.exprs[0].name, chain.exprs[2].variables.isEmpty else { return nil }
        guard let old = state.claim?.written, let x = single(old), old.chain?.isEquation == true, x != u, chain.exprs[1].variables == [x], chain.exprs[1].name == nil else { return nil }
        return (Chain(Array(chain.sides[...1]), [.equal]), Chain([chain.sides[0], chain.sides[2]], [chain.relations[1]]))
    }

    private func alternatives(_ claim: Claim, _ latex: String) -> Claim {
        guard case .all(let all) = claim, let x = single(claim), all.count < 6, all.allSatisfy({ $0.chain?.sides.count == 2 && $0.variables == [x] && !$0.exprs.contains(where: \.hasUnknownFunction) }) else { return claim }
        let isEquation = all.allSatisfy { $0.chain!.isEquation }
        guard isEquation || all.allSatisfy({ $0.chain!.relations[0].isInequality }) && !all.allSatisfy(isSolved), !claim.exprs.contains(where: { $0.hasOpenPart || $0.usesCalculus || $0.contains(where: \.isMatrixNode) }), !all.contains(where: { isAboutMatrices($0.chain!) }) else { return claim }
        if isEquation, all.contains(where: { algebra.form($0.chain!.exprs[0] - $0.chain!.exprs[1])?.isZero == true }) { return claim }
        guard let shared = region(x).stretches(claim) else { return isEquation ? .any(all) : claim }
        // Two conditions stay together, unless one inequality above falls apart into them. x-1 > 0 and x+3 < 0 for (x-1)(x+3) < 0 is one case, in which nothing is found.
        if shared.isEmpty, !isEquation, ["and", "\\land", "\\wedge"].contains(where: latex.contains) || state.claim?.written.chain == nil || [state.claim?.written, state.bounds.question?.written, state.bounds.origin, state.origin].contains(where: { $0.map { isCaseOfSigns(claim, $0, x) } == true }) { return claim }
        if shared.isEmpty { return all.allSatisfy { region(x).stretches($0)?.isEmpty == false } ? .any(all) : claim }
        return state.claim.map { fit($0.written, .any(all)) == .same } == true ? .any(all) : claim
    }

    /// `(x-2)(x-3)` below `x^{2}-5x+6 = 0`: only the zero was left out. With `(x-2)(x+3)` the signs are wrong as well.
    mutating func withoutZero(_ e: Expr, _ step: Step) -> Finding? {
        guard let chain = state.claim?.written.chain, chain.isEquation, let x = single(.chain(chain)), e.variables == [x], e.name == nil, let side = chain.exprs[1].isZero ? chain.exprs[0] : chain.exprs[0].isZero ? chain.exprs[1] : nil, side.steps > 1, side != e, isFactoring(e, of: side, x) else { return nil }
        let before = state
        switch follow(.chain(Chain(e, .equal, .zero)), step) {
        case .correct(nil, let fault): return .correct(note: "Write $=0$ after it as well, so that it stays an equation.", follows: fault)
        case let finding: if case .wrong = finding { return finding }
        }
        state = before
        return nil
    }

    /// Whether an expression is the other one or a try to factorise it, with the right numbers at both ends.
    private func isFactoring(_ e: Expr, of whole: Expr, _ x: String) -> Bool {
        if identity.compare(whole, e, explains: false).isEqual { return true }
        guard e.factors.filter({ $0.depends(on: x) }).count > 1, let a = solver.polynomial(Chain(whole, .equal, .zero), x), let b = solver.polynomial(Chain(e, .equal, .zero), x), a.count == b.count, a.count > 2 else { return false }
        guard let i = a.firstIndex(where: { $0 != 0 }) else { return false }
        return a.last == b.last && b.firstIndex { $0 != 0 } == i && abs(a[i]) == abs(b[i])
    }

    // MARK: Conditions

    /// What a line says apart from its formulas: which case comes now, and which values are thrown out.
    mutating func remark(_ step: Step) -> Finding? {
        if step.isCountOnly { return step.count.flatMap { judge($0) } ?? .silent }
        // \text{when } x = 2, f''(x) = 8 > 0 is no condition for x.
        if step.claim.chain?.left.flatMap({ rate($0.expr) }) != nil { return nil }
        if let result = wrongCase(step) { return result }
        if step.isCase, let current = recent?.written, let x = single(current), single(step.claim) == x, !current.isBound, state.bounds.question == nil, !isCase(step.claim, Step(claim: step.claim), [state.origin ?? current], x) {
            (state.trail.isFormal, state.trail.only) = (false, step.claim.isBound ? step.claim : nil)
            if state.trail.only != nil { return .silent }
        }
        if step.isPositive, let x = state.claim.flatMap({ single($0.written) }) { restrict(.chain(Chain(.variable(x), .greater, .zero)), x) }
        if step.isRefusal, step.refused.isEmpty { return refuseAbove(step) }
        if noteTrial(step) { return .silent }
        // x = 2, \text{ but } x \neq 2
        if let x = single(step.claim), case .values(_, let all) = target(step.claim).asValues, !all.isEmpty, all.allSatisfy({ value in value.variables.isEmpty && step.conditions.contains { single($0) == x && !region(x).holds($0, at: number(value)) } }) { return refuse([step.claim]) }
        if !step.refused.isEmpty {
            let before = state, finding = refuse(step.refused.map { renamed(valued($0)) })
            if step.isRefusal { return finding.rank < 2 ? neverFound(step, before) ?? finding : finding }
        }
        state.trail.values.merge(numberedValues(step.claim)) { $1 }
        return nil
    }

    mutating func beside(_ new: Claim, _ current: Strand<Claim>, _ step: Step) -> Finding? {
        guard let x = single(current.written) else { return newEquation(new) ?? parameterHelper(new, current, step) }
        let own = conditions.filter { single($0) == x }
        if !own.isEmpty {
            // `x \geq 3: x-3 = 2x` is a case, `x = 3 (x > 0)` gives a reason.
            if isSolved(new) || own.allSatisfy(\.isExclusion) || new.variables != [x] { own.forEach { restrict($0, x) } } else {
                state.trail.only = own.count == 1 ? own[0] : .all(own)
                if let result = turn(new) { return result }
            }
        }
        // u = e^{x}: u^{2}-5u+6 = 0
        for chain in conditions.compactMap(\.chain) where chain.isEquation && !isSolved(current.written) { if let (u, g) = named(chain, x) { state.trail.links[u] = g } }
        if let result = quadraticHelper(new, x, step) { return result }
        // u = x^{2}
        if !isSolved(current.written), let chain = new.chain, chain.isEquation, new.variables.count == 2, new.variables.contains(x), let (u, g) = named(chain, x) {
            state.trail.links[u] = g
            state.known.append(chain)
            return .silent
        }
        return nil
    }

    /// `u = x^{2}` or `x^{2} = u`
    private func named(_ chain: Chain, _ x: String) -> (String, Expr)? {
        for (a, b) in [(chain.exprs[0], chain.exprs[1]), (chain.exprs[1], chain.exprs[0])] { if let u = a.name, u != x, b.variables == [x], b.name == nil { return (u, b) } }
        return nil
    }

    /// `\sqrt{4} \neq -2` tries the candidate -2 in `\sqrt{x+6} = x`.
    mutating func tried(_ new: Claim) -> Finding? {
        // \sqrt{1} = 1 \neq -1
        guard new.variables.isEmpty, let x = state.claim.flatMap({ single($0.written) }), let chain = new.chain, chain.sides.count > 1, chain.exprs.count == chain.sides.count, chain.relations.last == .unequal, chain.relations.dropLast().allSatisfy({ $0 == .equal }), let problem = problem(x)?.chain, problem.isEquation else { return nil }
        let (a, b) = (number(chain.exprs[0]), number(chain.exprs[chain.exprs.count - 1]))
        guard a.isFinite, b.isFinite, abs(a - b) > 1e-9, chain.exprs.dropFirst().dropLast().allSatisfy({ abs(number($0) - a) <= 1e-9 * max(1, abs(a)) }) else { return nil }
        throwOut(between: a, b, x, problem)
        return .correct()
    }

    /// `\sqrt{4} = -2` below `x = 2, x = -3` puts -3 into both sides of `\sqrt{x+7} = x+1`. That they differ is what comes out, not a slip.
    func isFailedCheck(_ chain: Chain) -> Bool {
        guard chain.variables.isEmpty, chain.isEquation, chain.exprs.count == 2, chain.sides.count == 2, let current = state.claim, let x = single(current.written), let problem = problem(x)?.chain, problem.isEquation, problem.exprs.count == 2 else { return false }
        let (a, b) = (number(chain.exprs[0]), number(chain.exprs[1]))
        guard a.isFinite, b.isFinite, abs(a - b) > 1e-9 else { return false }
        var written: [Double] = []
        if case .values(_, let all) = target(current.written).asValues { written = all.flatMap(\.branches).map(number) }
        // Next to a right solution, a wrong one is only a candidate. On its own, it should pass.
        guard current.fault == nil || written.contains(where: { $0.isFinite && includes(.chain(problem), x, $0) }) else { return false }
        let tried = state.pending.filter { $0.isExtra && $0.x == x }.flatMap(\.values) + conditions.compactMap { plainValues($0)[x].map(number) } + written
        return tried.contains { sides($0, x, problem, are: a, b) }
    }

    /// `x = -3 \Rightarrow \sqrt{4} = -2` below `x = 2, x = -3` tries one of the values and does not say that it is the answer. It is read like `x = -3: \sqrt{4} = -2`.
    func trying(_ all: Line) -> Line {
        guard all.steps.count > 1, let current = state.claim?.written, let x = single(current), let value = plainValues(all.steps[0].claim)[x].map(number), all.steps.dropFirst().allSatisfy({ $0.claim.chain != nil && $0.claim.variables.isEmpty }) else { return all }
        guard case .values(_, let written) = target(current).asValues, case let candidates = written.flatMap(\.branches).map(number), candidates.count > 1, candidates.contains(where: { abs($0 - value) <= 1e-9 * max(1, abs(value)) }) else { return all }
        var new = all
        new.steps.removeFirst()
        for i in new.steps.indices { new.steps[i].conditions.append(all.steps[0].claim) }
        return new
    }

    /// `2x = 1, x = 3` below `(2x-1)(x-3) = 0`: two cases, not an equation and its solution.
    func joined(_ line: Line) -> Line {
        guard line.steps.count == 2, line.steps[1].isListed, let current = state.claim?.written, let x = single(current), case let (first, second) = (line.steps[0], line.steps[1]), single(first.claim) == x, single(second.claim) == x else { return line }
        guard case .values(_, let values) = target(second.claim).asValues, case let all = values.flatMap(\.branches).map(number), !all.isEmpty, !all.contains(where: { includes(first.claim, x, $0) }) else { return line }
        // x = 4 for the factor x+4 has the wrong sign. Any other value that solves nothing may be a slip in 2x = 1.
        guard all.allSatisfy({ includes(current, x, $0) }) || all.count == 1 && includes(current, x, -all[0]) else { return line }
        // There is more to find than the first equation says.
        guard let gap = region(x).compare(current, first.claim), !gap.missing.isEmpty, !gap.shared.isEmpty else { return line }
        var step = first, result = line
        step.claim = .all([first.claim] + (second.claim.chain == nil ? second.claim.chains.map(Claim.chain) : [second.claim]))
        step.latex = [first.latex, second.latex].joined(separator: ", ")
        step.conditions += second.conditions
        result.steps = [step]
        return result
    }

    /// Whether the two sides of an equation have these values, in any order.
    private func sides(_ value: Double, _ x: String, _ problem: Chain, are a: Double, _ b: Double) -> Bool {
        let (p, q) = (put(Solver.written(value), problem.exprs[0], x), put(Solver.written(value), problem.exprs[1], x))
        func isNear(_ u: Double, _ v: Double) -> Bool { abs(u - v) <= 1e-6 * max(1, abs(v)) }
        return isNear(a, p) && isNear(b, q) || isNear(a, q) && isNear(b, p)
    }

    /// The candidate for which the two sides of the problem have these values.
    mutating func throwOut(between a: Double, _ b: Double, _ x: String, _ problem: Chain) {
        for value in state.pending.filter(\.isExtra).flatMap(\.values) where sides(value, x, problem, are: a, b) { state.bounds.restrictions.append(.chain(Chain(.variable(x), .unequal, Solver.written(value)))) }
        dismiss()
    }

    // MARK: Solutions that are thrown out

    /// `x-3 = 0`, or `x-3 = 0 \text{ for } x = 3`, after `x = -5 \text{ or } x = 3` shows why 3 is no solution: a denominator is zero there. The other values stay.
    mutating func ruledOut(by new: Claim) -> Finding? {
        let all = new.chains
        guard let x = single(new), all.count == 1 || all.count == 2 && isSolved(.chain(all[1])), let chain = all.first, chain.isEquation, chain.exprs.count == 2, !isSolved(.chain(chain)), chain.exprs.contains(where: \.isZero) else { return nil }
        let extra = state.pending.filter { $0.isExtra && $0.x == x }.flatMap(\.values), roots = solver.solve(chain.exprs[0], chain.exprs[1], for: x).roots
        guard !roots.isEmpty, roots.allSatisfy({ root in extra.contains { abs($0 - root.value) < 1e-9 * max(1, abs($0)) } }) else { return nil }
        state.bounds.restrictions += roots.map { .chain(Chain(.variable(x), .unequal, $0.expr)) }
        dismiss()
        return .silent
    }

    /// `x = -1 \text{ is not a solution}`
    mutating func refuse(_ all: [Claim]) -> Finding {
        if let finding = leftOut(all) { return finding }
        guard let x = state.claim.flatMap({ single($0.written) }) ?? state.trail.claims.last.flatMap({ single($0.written) }) else { return .silent }
        // x^{2} = -9 \text{ is not possible}, also below u = -9
        if all.count == 1, let chain = all[0].chain, chain.isEquation, chain.solvedName == nil, let y = single(all[0]), y == x || link(x)?.variables == [y], region(y).compare(all[0], .noSolution)?.isEqual == true {
            // The cases that are left may still come: that is no gap in this line.
            let step = Step(claim: all[0]), first = judge(all[0], step), finding = first.rank == 2 ? .correct() : first
            return finding.rank > 1 ? finding : Finding.worse(finding, judge(.noSolution, step))
        }
        var solutions: [Expr] = [], count = 0
        for claim in all.map(withoutSign) {
            for chain in claim.chains {
                if chain.exprs.count == 2, chain.variables.isEmpty, let problem = problem(x)?.chain, problem.isEquation {
                    // `2 = -2 \text{ is false}`
                    throwOut(between: number(chain.exprs[0]), number(chain.exprs[1]), x, problem)
                    continue
                }
                guard let value = chain.solvedName == x ? chain.exprs[1] : chain.sides.count == 1 && !isAboutFormula(x) ? chain.exprs.first : nil, value.variables.isEmpty else { continue }
                // x = \pm\sqrt{-1} \text{ is impossible}, if it is what comes out
                if value.branches.allSatisfy({ !number($0).isFinite }) {
                    let above = (state.trail.claims + [state.claim].compactMap { $0 }).map(\.written)
                    if value.branches.allSatisfy({ value in above.contains { allows($0, x, value) || undoes($0, value) } }) { count += 1 } else if value.branches.allSatisfy({ $0.complex([:]).isFinite }) { return follow(claim, Step(claim: claim)) }
                    continue
                }
                for sign in value.hasPlusMinus ? [1, -1] : [1] {
                    let v = number(value.withSign(sign))
                    guard v.isFinite else { continue }
                    count += 1
                    // It solves the equation, so the reason is another one: a length is positive.
                    if isWanted(v, x), problem(x) != nil { solutions.append(value.withSign(sign)) }
                    state.bounds.restrictions.append(.chain(Chain(.variable(x), .unequal, value.withSign(sign))))
                }
            }
        }
        dismiss()
        guard let first = solutions.first else { return count > 0 ? .correct() : .silent }
        // The other value does not solve it, but this one was thrown out.
        guard state.pending.contains(where: { $0.isExtra && $0.x == x }), let problem = problem(x)?.chain else { return .silent }
        return .wrong(Mistake(.lostSolution, "$\(x)=\(first.latex)$ does solve \(EquationDiagnosis.equation(problem.exprs[0], problem.exprs[1])). Try the other value."))
    }

    /// Whether a value such as `\sin^{-1} 2` has the number inside that stands in `\sin x = 2`.
    private func undoes(_ claim: Claim, _ value: Expr) -> Bool {
        value.contains { e in
            guard case .function(let f, let a) = e, f.isInverseTrigonometric else { return false }
            return claim.exprs.contains { $0.variables.isEmpty && Compare.values($0, a).isEqual }
        }
    }

    /// `\text{rejected}` on a line of its own is about the values above that do not solve the problem.
    private mutating func refuseAbove(_ step: Step) -> Finding {
        if let chain = state.claim?.written.chain, chain.isEquation, chain.variables.isEmpty, Compare.values(chain.exprs[0], chain.exprs[1]) == .different { return .correct() }
        guard let current = state.claim?.written, isSolved(current), let x = single(current), problem(x) != nil, case .values(_, let all) = target(current).asValues else { return .silent }
        if all.variables.isEmpty, all.allSatisfy({ !number($0.withSign(1)).isFinite }) { return judge(.noSolution, step) }
        let wrong = all.flatMap(\.branches).filter { !isWanted(number($0), x) }
        return wrong.isEmpty ? .silent : refuse(wrong.map { .chain(Chain(.variable(x), .equal, $0)) })
    }

    // MARK: Other forms of the unknown

    /// `u = 4: x = \pm 2` with `u = x^{2}` as `u = 4 \Rightarrow x = \pm 2`, and `\cos x = 0: x = \frac{\pi}{2}` in the same way
    func withCases(_ line: Line) -> Line {
        guard line.steps.count == 1, var step = line.steps.first, step.conditions.count == 1, case let start = step.conditions[0], let u = single(renamed(start)), case let answer = renamed(step.claim), let x = single(answer), problem(x) != nil else { return line }
        guard isSolved(start) ? link(u)?.variables == [x] : u == x && start.chain?.isEquation == true && isSolved(answer) else { return line }
        (step.conditions, step.isDerived) = ([], true)
        var line = line
        line.steps = [Step(claim: start), step]
        return line
    }

    /// `L = \{4, 9\}` for the values of `z`, although the problem is about `x` with `z = x^{2}`: the way back is still to come.
    mutating func onlyLinked(_ raw: Claim) -> Finding? {
        var set: SetExpr?
        if case .solutionSet(let given) = raw { set = given } else if case .member(let side, let given, false) = raw, ["L", "S", "M", "\\mathbb{L}"].contains(side.expr.name) { set = given }
        guard case .finite(let all)? = set, !all.isEmpty, let u = state.claim.flatMap({ single($0.written) }), let g = link(u), g.variables.count == 1, let x = g.variables.first, let problem = problem(x), single(problem) == x,
              !state.trail.claims.contains(where: { isSolved($0.written) && single($0.written) == x }) else { return nil }
        state.pending.append(.init(line: line, x: x, values: [], parent: problem))
        let name = Expr.variable(x).inline
        return .incomplete(Mistake(.substitution, "\(all.count == 1 ? "This is a value" : "These are the values") of \(Expr.variable(u).inline). The equation at the start is about \(name), so go back to \(name) with \(EquationDiagnosis.equation(.variable(u), g))."))
    }

    /// `x = 4` after `u = 4` with `u = x^{2}`
    mutating func unlinked(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard let x = single(new), case .values(_, let values) = target(new).asValues, !values.isEmpty, case let names = state.trail.claims.compactMap({ single($0.written) }), let u = names.first(where: { $0 != x && link($0)?.variables == [x] }), let g = link(u) else { return nil }
        let known = state.trail.claims.filter { isSolved($0.written) && single($0.written) == u }.flatMap { claim -> [Expr] in if case .values(_, let all) = target(claim.written).asValues { return all.flatMap(\.branches) } else { return [] } }
        let wrong = values.map { $0.withSign(1) }.filter { value in ![current.written, problem(x) ?? current.written].contains { includes($0, x, number(value)) } }
        guard !wrong.isEmpty, wrong.allSatisfy({ value in known.contains { Compare.values($0, value).isEqual } }) else { return nil }
        // x = 0 and x = 1 for t = 1 and t = \frac{1}{2}: the value 1 is used already.
        func isUsed(_ value: Expr) -> Bool { solver.solve(g, value, for: x).roots.contains { includes(new, x, $0.value) } }
        guard !wrong.allSatisfy(isUsed) else { return nil }
        // y = 0, x = -3 and then x = 0, y = 6: where the graph meets the other axis
        if isSolved(current.written), single(current.written) == x, wrong.allSatisfy(\.isZero) { return nil }
        let correction = solutions(values.count == 1 ? .chain(Chain(g, .equal, wrong[0])) : problem(x) ?? current.written, x)
        fail(new, current)
        return .wrong(Mistake(.substitution, "\(wrong[0].inline) is a value of \(Expr.variable(u).inline), not of \(Expr.variable(x).inline). Put it into \(EquationDiagnosis.equation(.variable(u), g)) to find \(Expr.variable(x).inline).", weight: 7), correction: correction, follows: current.fault)
    }

    /// `7^{x} = 625` for the value `t = 625` with `t = 5^{x}`
    mutating func mislinked(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard let x = single(new), let chain = new.chain, chain.isEquation, chain.exprs.count == 2, let problem = problem(x), !isSolved(new) else { return nil }
        let above = state.trail.claims.map(\.written).filter { isSolved($0) && single($0) != x }
        for claim in above.reversed() {
            guard let u = single(claim), let g = link(u), g.variables == [x], looksLike(chain.exprs[0], g), case .values(_, let all) = target(claim).asValues else { continue }
            guard let value = all.flatMap(\.branches).first(where: { Compare.values($0, chain.exprs[1]).isEqual }) else { continue }
            let right = Chain(g, .equal, value), roots = solver.solve(chain.exprs[0], chain.exprs[1], for: x)
            guard fit(.chain(right), new) != .same, !roots.roots.contains(where: { includes(problem, x, $0.value) }) else { return nil }
            // With x = 3 on the page, 2^{x} = 8 is done.
            let known = state.trail.claims.map(\.written).filter { isSolved($0) && single($0) == x }, wanted = solver.solve(g, value, for: x).roots
            if !wanted.isEmpty, wanted.allSatisfy({ root in known.contains { includes($0, x, root.value) } }) { return nil }
            fail(new, Strand(written: .chain(right), truth: view(current.truth ?? current.written, x), fault: current.fault, line: current.line))
            return .wrong(Mistake(.substitution, "\(Expr.variable(u).inline) stands for \(g.inline), not for \(chain.exprs[0].inline).", weight: 7), correction: right.latex, follows: current.fault)
        }
        return nil
    }

    /// `7^{x}` and `5^{x}`, `x^{3}` and `x^{2}`, `\cos x` and `\sin x`
    private func looksLike(_ a: Expr, _ b: Expr) -> Bool {
        switch (a, b) {
        case (.power(let a, let m), .power(let b, let n)): return a == b || m == n
        case (.function(_, let a), .function(_, let b)): return a == b
        case (.log(_, let a), .log(_, let b)), (.log(_, let a), .function(_, let b)), (.function(_, let a), .log(_, let b)): return a == b
        case (.root(let a, _), .root(let b, _)): return a == b
        default: return false
        }
    }

    /// The claim above in the letter that the new one uses, if the page links the two.
    func linked(_ current: Strand<Claim>, _ new: Claim) -> Strand<Claim> {
        guard let y = single(new), let x = single(current.written), x != y, let written = view(current.written, y) else { return current }
        // x = 2 and then y = 7: only said if it fits.
        if isSolved(current.written), link(y) != nil, fit(written, new) != .same { return current }
        return Strand(written: written, truth: current.truth.flatMap { view($0, y) }, fault: current.fault, line: current.line)
    }

    /// Notes the solutions of a factor that was split off: `(x^{3}-7x+6):(x-1) = x^{2}+x-6`.
    mutating func see(_ identity: Claim) {
        guard let x = single(identity), let chain = identity.chain, chain.isEquation, problem(x) != nil else { return }
        func degree(_ e: Expr) -> Int { algebra.form(e).map { $0.isPolynomial ? $0.top.degree(in: algebra.atom(.variable(x))) : 0 } ?? 0 }
        for (a, b) in [(chain.exprs[0], chain.exprs[1]), (chain.exprs[1], chain.exprs[0])] {
            var factors: [Expr] = []
            if case .quotient(_, let bottom) = a.terms[0], degree(b) > 1 { factors = [bottom] }
            if case .product(let all) = a, all.contains(where: { degree($0) > 1 }) { factors = all }
            let plain = factors.filter { degree($0) == 1 }
            for factor in plain { state.trail.seen += solver.solve(factor, .zero, for: x).roots.map(\.value) }
            guard !plain.isEmpty else { continue }
            // What is left is the next equation, written or not.
            let isDivision = factors.count == 1, rest = isDivision ? b : factors.filter { degree($0) > 1 }.first ?? b
            if factors.count < 3, case .quotient(let top, _)? = isDivision ? a.terms.first : .quotient(b, .one), above(top) != nil { goOn(with: .chain(Chain(rest, .equal, .zero))) }
            return
        }
    }

    /// Takes a line as written that only fits if it comes out right.
    private mutating func goOn(with claim: Claim) {
        let before = (state, cleared)
        if follow(claim, Step(claim: claim)).rank != 1 { (state, cleared) = before }
    }

    /// `2x+1 = x-4 \text{ or } 2x+1 = -x-4` for `|2x+1| = |x-4|`: one of the cases went wrong.
    mutating func caseSlip(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard let x = single(new), !isSolved(new), new.chains.allSatisfy(\.isEquation) else { return nil }
        for old in [current] + state.trail.claims.reversed() {
            guard let seen = view(old.written, x), case let cases = barCases(seen, x), !cases.isEmpty else { continue }
            let pending = state.pending.last { !$0.isExtra && $0.parent == seen }
            func isDone(_ one: Claim, _ chains: [Chain]) -> Bool { chains.contains { fit(one, .chain($0)) == .same } }
            let known = new.chains + (pending?.parts ?? []).flatMap(\.chains), wrong = new.chains.filter { chain in !cases.contains { fit($0.claim, .chain(chain)) == .same } }
            let isOnly = new.chains.count == 1 && new.chains[0].exprs.contains { cases[0].claim.exprs.contains($0) }
            guard let first = wrong.first, pending != nil || wrong.count < new.chains.count || isOnly, case let left = cases.filter({ !isDone($0.claim, known) }).compactMap(\.claim.chain), !left.isEmpty else { return nil }
            // -(x-3) = 2x+1 as x-3 = -(2x+1), if the line begins like that
            func turned(_ chain: Chain) -> Chain {
                for (a, b) in [(chain.exprs[0], chain.exprs[1]), (chain.exprs[1], chain.exprs[0])] {
                    if a == first.exprs[0] { return Chain(a, .equal, b) }
                    if case .negative(first.exprs[0]) = a { return Chain(first.exprs[0], .equal, .negative(b)) }
                }
                return chain
            }
            func shapes(_ chain: Chain) -> Set<Expr> { Set(chain.exprs.flatMap { tidy($0).terms }.filter { !$0.isZero }.map(\.unsigned.1)) }
            // The case that begins in the same way is the one that was meant.
            let likely = left.map(turned).filter { shapes($0) == shapes(first) }
            func lead(_ e: Expr) -> Expr { if case .negative(let inside) = e { return tidy(inside.terms[0].negated) } else { return tidy(e.terms[0]) } }
            guard let open = likely.first(where: { zip($0.exprs, first.exprs).allSatisfy { lead($0) == lead($1) } }) ?? likely.first else { return nil }
            forget(pending)
            fail(new, Strand(written: seen, truth: old.truth, fault: old.fault, line: old.line))
            let (mistake, right) = caseHint(seen, first, open, isPlain: open == cases[0].claim.chain.map(turned), isOnly: isOnly && pending == nil, x)
            return .wrong(mistake, correction: new.chains.map { $0 == first ? right.latex : $0.latex }.joined(separator: "\\text{ or }"), follows: old.fault)
        }
        return nil
    }

    /// What to say about a wrong case, and what it should be.
    /// - Parameter isPlain: It is the case without a minus sign.
    private func caseHint(_ seen: Claim, _ wrong: Chain, _ open: Chain, isPlain: Bool, isOnly: Bool, _ x: String) -> (Mistake, Chain) {
        let isRoot = bases(seen, x) != nil
        if isPlain {
            let side = open.exprs[1].inline, start = isRoot ? "Taking the root" : "Taking the bars away"
            if isOnly { return (Mistake(.wrongSign, "\(start) gives two cases: either \(side) stays as it is, or all of its signs change."), open) }
            return (Mistake(.wrongSign, "\(start) leaves \(side) as it is here. Check the signs."), open)
        }
        // 2x+1 = x-5 for |2x+1| = x+5: the bars are gone, and the other side should have changed its sign as a whole.
        if !isRoot, case .negative(let side) = open.exprs[1], side.terms.count > 1, seen.chain?.exprs.contains(side) == true { return (Mistake(.absoluteValue, "In the other case the minus belongs to all of \(side.inline). Put it in brackets, so that every sign changes."), open) }
        // -x-3 = 5: the minus is there
        if let mistake = equations.explain(open, .relation(wrong))?.mistake, mistake.kind == .minusNotDistributed, mistake.weight > 5 { return (mistake, open) }
        if isRoot { return (Mistake(.missingPlusMinus, "For the other case, a minus sign goes in front of one whole side. It turns every sign on that side around."), open) }
        return (Mistake(.absoluteValue, "For the other case, a minus sign goes in front of everything that stood between the bars. It turns every sign around."), open)
    }

    /// A line of a case that only comes up formally: `x-3 = 2x` after `|x-3| = 2x`, and `x-1 = x+3` after `(x-1)^{2} = (x+3)^{2}`.
    mutating func formal(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard let x = single(new), !isSolved(new), !(new.isBound && isNatural(x)) else { return nil }
        for old in [current] + state.trail.claims.reversed() {
            guard let seen = view(old.written, x), let found = opened(seen, new, x) else { continue }
            let isKnown = state.pending.contains { !$0.isExtra && $0.parent == seen }
            advance(new, Strand(written: seen, truth: old.truth, fault: old.fault, line: old.line))
            state.trail.isFormal = true
            settle(.all([found.first, found.only]))
            if isKnown { return .correct(follows: old.fault) }
            state.pending.append(.init(line: line, x: x, values: [], parent: seen, parts: [.all([found.first, found.only])]))
            dismiss()
            guard state.pending.last?.line == line else {
                cleared.remove(line)
                return .correct(follows: old.fault)
            }
            if bases(seen, x) != nil { return .incomplete(Mistake(.missingPlusMinus, "Taking the root gives two cases. The other one is still missing: put a minus sign in front of one whole side.")) }
            return .incomplete(Mistake(.absoluteValue, "Without the bars there are two cases. The other one is still missing: put a minus sign in front of what stood between the bars."))
        }
        return nil
    }
}
