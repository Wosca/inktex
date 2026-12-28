import Foundation

/// The way from an equation in one unknown to its solutions: the lines about it, what was given, and what the page shows on the side.
struct Trail: Equatable {
    /// Every line about the unknown, the problem first. Another case and the summary of all cases go back to one of them.
    var claims: [Strand<Claim>] = []
    /// The case that is worked on, such as `x \geq 3`.
    var only: Claim?
    /// The case is one of two equations without bars, whose solutions have to be tried.
    var isFormal = false
    /// Angles were given for an equation with sine and the like. More of them may follow, or the next problem.
    var isAnswered = false
    /// The power that is written with lower ones, such as `x^{3}` with the help of `x^{2} = x+1`
    var reduced: Expr?
    var angles: [Double] = []
    /// Solutions that stand on the page in another form, such as those of a factor that was divided out.
    var seen: [Double] = []
    /// The solution that the last remark was about: `x = b` for `(x-a)(x-b) = 0` and `x = a`
    var leftOut: Strand<Claim>?
    /// Solutions for another letter: `x = \ln 2` between `u = 2` and `u = 3` with `u = e^{x}`
    var elsewhere: [Claim] = []
    /// `x_{1} = 2`, `x_{2} = -3`
    var values: [String: Expr] = [:]
    /// Names of solutions that stand in a line with a slip.
    var mistaken: Set<String> = []
    /// `u = x^{2}`
    var links: [String: Expr] = [:]
    /// `a = 1`, `b = -5`, `c = 6` for a quadratic equation, and its discriminant `D`, as the student has them.
    var helpers: [String: Strand<Expr>] = [:]
    /// A value that is the same however the solutions are named, such as `x_{1}^{2}+x_{2}^{2} = 13`.
    struct Sum: Equatable {
        var value: Double
        /// The sum or the product itself
        var isPlain: Bool
        /// It is written as a product.
        var isProduct = false
        var fault: Int?
    }
    var sums: [Sum] = []
    /// What came out for the left and the right side with a value put in.
    var sides: [String: Double] = [:]

    init() {}
    init(_ claim: Claim, line: Int, values: [String: Expr] = [:]) { (claims, self.values) = ([Strand(written: claim, line: line)], values) }

    mutating func note(_ strand: Strand<Claim>) {
        guard claims.last?.written != strand.written else { return }
        if claims.count > 11 { claims.remove(at: 1) }
        claims.append(strand)
    }
}

/// Cases that are worked out one after the other, their summary, and solutions that are thrown out.
extension Judge {
    // MARK: The unknown

    /// A formula such as `u = x^{2}` that stands on the page.
    func link(_ name: String) -> Expr? {
        if let known = state.trail.links[name] { return known }
        let found = state.known.filter { $0.isEquation && $0.solvedName == name && $0.exprs[1].variables.count == 1 }
        // y = 2x-1 and y = -x+5 are two lines that meet.
        return Set(found.map(\.variables)).count == 1 && isOneFormula(found.map { $0.exprs[1] }) ? found.last?.exprs[1] : nil
    }

    private func isOneFormula(_ all: [Expr]) -> Bool { all.dropFirst().allSatisfy { $0 == all[0] || identity.compare(all[0], $0).isEqual } }

    /// A claim as one about `x`: `u = 4` is `x^{2} = 4` if the page says `u = x^{2}`, and the other way round where that is possible. `nil` if it is about something else.
    func view(_ claim: Claim, _ x: String) -> Claim? {
        let names = claim.variables
        if names.isEmpty || names == [x] { return claim }
        guard names.count == 1, let u = names.first else { return nil }
        if let g = link(x), g.variables == [u] { return seenThrough(claim, x, g, u) }
        guard let g = link(u), g.variables == [x] else { return nil }
        // Sets only stand for a letter, not for a formula.
        if case .member(_, .finite(let all), false) = claim { return .any(all.map { .chain(Chain(g, .equal, $0)) }) }
        if case .member = claim { return nil }
        return claim.map { $0.replacing(u, with: g) }
    }

    /// A claim about `x` as one about `u = g(x)`: `x^{4}-5x^{2}+4 = 0` is `u^{2}-5u+4 = 0` for `u = x^{2}`, and `x = 2` is `u = 4`.
    private func seenThrough(_ claim: Claim, _ u: String, _ g: Expr, _ x: String) -> Claim? {
        switch claim {
        case .any(let all):
            let parts = all.compactMap { seenThrough($0, u, g, x) }
            return parts.count == all.count ? .any(parts) : nil
        case .chain(let chain):
            if chain.solvedName == x { return .chain(Chain(.variable(u), .equal, g.replacing(x, with: chain.exprs[1]))) }
            guard chain.sides.count == 2, chain.exprs.count == 2, chain.isEquation || chain.relations[0].isInequality, let whole = algebra.form(chain.exprs[0] - chain.exprs[1]), whole.isPolynomial, let kernel = algebra.form(g), kernel.isPolynomial, let shape = kernel.top.terms.first(where: { !$0.key.isOne }), kernel.top.terms.count <= 2 else { return nil }
            // g = c\cdot k^{n}+d, so that k^{n} = (u-d)/c
            let parts = shape.key.powers, rest = kernel.top.terms[.one] ?? .zero
            guard parts.count == 1, kernel.top.terms.count == 1 || !rest.isZero else { return nil }
            let c = whole.top.coefficients(in: parts[0].atom), n = parts[0].power
            guard c.count > 1, c.indices.allSatisfy({ $0 % n == 0 || c[$0].isZero }), c.allSatisfy({ !algebra.expr($0).depends(on: x) }) else { return nil }
            let step = Expr.quotient(.variable(u) - Expr(rest), Expr(shape.value))
            let sum = Expr.total(stride(from: c.count - 1, through: 0, by: -n).filter { !c[$0].isZero }.map { .multiply([algebra.expr(c[$0]), .power(step, Expr($0 / n))]) })
            return .chain(Chain(algebra.form(sum).map(algebra.expr) ?? sum, chain.relations[0], .zero))
        default: return nil
        }
    }

    /// What a line with several letters says about one of them: `x = 2` in `x = 2, y = 3`.
    private func part(_ claim: Claim, _ x: String) -> Claim? {
        let names = claim.variables
        // x = \frac{\pi}{6}+2\pi n
        if names.isEmpty || names.subtracting(Cycles.counters.subtracting([x])) == [x] { return claim }
        let all = claim.chains.filter { $0.solvedName == x && $0.exprs[1].variables.isEmpty }
        return all.isEmpty ? nil : .any(all.map(Claim.chain))
    }

    /// What this problem started with, as a claim about `x`.
    func problem(_ x: String) -> Claim? { (state.origin ?? state.trail.claims.first?.written).flatMap { view($0, x) }.flatMap { single($0) == x ? $0 : nil } }

    /// With the case in it that is worked on.
    private func inCase(_ claim: Claim) -> Claim { state.trail.only.map { .all([claim, $0]) } ?? claim }

    /// Like `fit`, but only the values of the present case count.
    func caseFit(_ old: Claim, _ new: Claim) -> Fit {
        guard let only = state.trail.only, let x = single(only), [old, new].allSatisfy({ $0.variables.isSubset(of: [x]) }) else { return fit(old, new) }
        let result = fit(inCase(old), inCase(new))
        // x = 1, x = -\frac{1}{3} after the last case sums up all of them.
        if result == .same, isSolved(new), !new.exprs.isEmpty, case let plain = fit(old, new), plain != .same { return plain }
        return result == .unrelated ? fit(old, new) : result
    }

    /// Puts the line above on the trail if it came about in another way: from a system, a determinant, or as the boundary of an inequality.
    mutating func join(_ current: Strand<Claim>) {
        guard let x = single(current.written), let last = state.trail.claims.last?.written, last != current.written else {
            if state.trail.claims.isEmpty { state.trail.claims = [current] }
            return
        }
        if single(last) == x || !state.trail.links.isEmpty { state.trail.note(current) } else {
            state.leaveTrail(for: current.written)
            state.trail = Trail(current.written, line: current.line, values: state.trail.values)
        }
    }

    // MARK: What counts as a solution

    func includes(_ claim: Claim, _ x: String, _ value: Double) -> Bool {
        if Cycles.hasCounter(claim), let all = cycle(claim, x) { return all.contains(value) }
        guard let result = region(x).compare(.chain(Chain(.variable(x), .equal, Solver.written(value))), claim) else { return false }
        return result.missing.isEmpty
    }

    func breaksBound(_ value: Double, _ x: String) -> Bool { state.bounds.restrictions.contains { single($0) == x && !region(x).holds($0, at: value) } }

    /// Whether a solution that a line lost has to come back: it solves the problem, nothing on the page rules it out, and it was not shown before.
    func isWanted(_ value: Double, _ x: String, seen: [Double]? = nil) -> Bool {
        if (seen ?? state.trail.seen).contains(where: { abs($0 - value) <= 1e-7 * max(1, abs(value)) }) || breaksBound(value, x) || isBeyondPole(value, x) { return false }
        // e^{x} is never -2.
        if let g = link(x), let y = g.variables.first {
            let found = solver.solve(g, Solver.written(value), for: y)
            if found.roots.isEmpty, !found.hasMany, !found.isEverything { return false }
        }
        return problem(x).map { includes($0, x, value) } ?? true
    }

    // MARK: Cases

    /// Whether the cases found so far make up everything that the line above them allows.
    private func isCovered(_ pending: Derivation.Pending) -> Bool {
        let x = pending.x, parts = Claim.any(pending.parts.filter { $0 != .noSolution })
        if isComplexPage(x) || parts.exprs.contains(where: { $0.variables.isEmpty && !number($0).isFinite }), let all = solver.complexValues(pending.parent, x), let found = solver.complexValues(parts, x) { return all.allSatisfy { z in found.contains { Solver.isNear(z, $0) } } }
        if let result = region(x).compare(pending.parent, parts) {
            return !result.missing.contains { stretch in stretch.root.map { isWanted($0.value, x) } ?? !isRuledOut(stretch, x) }
        }
        return cycleFit(pending.parent, parts) == .same
    }

    /// A stretch of numbers that a bound on the page leaves out.
    private func isRuledOut(_ stretch: Stretch, _ x: String) -> Bool {
        guard case .open(let a, let b) = stretch else { return false }
        let low = a?.value ?? (b?.value ?? 1) - 2, high = b?.value ?? low + 2
        return breaksBound((low + high) / 2, x)
    }

    /// Marks earlier lines as complete once a later one brings what they lacked, or throws out what they had too much.
    mutating func settle(_ new: Claim) {
        for i in state.pending.indices.reversed() where !state.pending[i].isListed {
            guard let part = part(new, state.pending[i].x) ?? view(new, state.pending[i].x) else { continue }
            let x = state.pending[i].x
            if state.pending[i].isExtra {
                if state.pending[i].isAlone, !leavesOut(new, x) { continue }
                state.pending[i].values = state.pending[i].values.filter { includes(part, x, $0) }
                guard state.pending[i].values.isEmpty else { continue }
            } else {
                state.pending[i].parts.append(part)
                guard isCovered(state.pending[i]) || isNumberedOn(state.pending[i]) else { continue }
                // (x-2)(x-3) = 0 below x_1 = 2 is the whole equation again. Only x_2 = 3 is left to find.
                if !isSolved(new) { state.trail.seen += values(state.pending[i].parts.dropLast().filter(isSolved), of: state.pending[i]) }
            }
            finish(i)
        }
    }

    /// What was open came. `u = 1 \Rightarrow x = 1` still lacks `x = -1` when `u = 4` comes.
    private mutating func finish(_ i: Int) {
        let line = state.pending.remove(at: i).line
        if !state.pending.contains(where: { $0.line == line }) { cleared.insert(line) }
    }

    /// The solutions of an equation that some of its cases bring.
    func values(_ parts: [Claim], of pending: Derivation.Pending) -> [Double] {
        parts.flatMap { region(pending.x).compare(pending.parent, $0)?.shared.compactMap { $0.root?.value } ?? [] }
    }

    /// Values that were ruled out by a line of its own no longer count against the lines that had them.
    mutating func dismiss() {
        for i in state.pending.indices.reversed() where !state.pending[i].isListed {
            let x = state.pending[i].x
            if state.pending[i].isExtra { state.pending[i].values = state.pending[i].values.filter { !breaksBound($0, x) } }
            if state.pending[i].isExtra ? state.pending[i].values.isEmpty : isCovered(state.pending[i]) { finish(i) }
        }
    }

    /// A line that goes back to one further up: another case, as `x+3 = 0` after `(x-2)(x+3) = 0`, `x-2 = 0` and `x = 2`, or all cases together.
    /// - Parameter isNext: An answer stands above, so that something new would not be a surprise.
    mutating func turn(_ new: Claim, isNext: Bool = false) -> Finding? {
        guard let x = single(new) ?? state.claim.flatMap({ single($0.written) ?? angle($0.written, new) }) else { return nil }
        if !isNext, let result = ofOtherCase(new, x) ?? ofAllCases(new, x) { return result }
        let above = state.claim?.written
        for old in state.trail.claims.reversed() where old.written != above {
            guard let seen = view(old.written, x) else { continue }
            let relation = caseFit(seen, new)
            switch relation {
            case .same:
                if !isNext, let current = state.claim, isRepeated(new, current, x) { continue }
                // x^{2} = 16 for u = 16 is the other case below x^{2} = -9, and x = 4 behind both cases the answer.
                let isCase = seen != old.written && !isSolved(new), isAnswer = above == .noSolution && isSolved(new) && problem(x).map { caseFit($0, new) } == .same
                if isNext, state.trail.only == nil, !state.pending.contains(where: { !$0.isExtra }), !isCase, !isAnswer, !isFactored(old.written, new) { continue }
            case .narrower, .positiveBranch:
                // Another case brings something that is still open.
                if !isNext, isSolved(new), seen.chain?.isEquation == true, leavesAbove(new, x) { continue }
                let isOpen = isFactor(new, of: seen) || state.pending.contains { pending in !pending.isExtra && pending.x == x && fit(pending.parent, seen) == .same && brings(new, pending) }
                guard isOpen || !isNext && (isSolved(new) || new.chain?.left?.expr.name == x && Cycles.hasCounter(new)) else { continue }
            default: continue
            }
            (state.trail.only, state.trail.isFormal) = (conditions.isEmpty ? nil : state.trail.only, false)
            return accept(new, Strand(written: seen, truth: old.truth, fault: old.fault, line: old.line))
        }
        return nil
    }

    /// `x = 2, x = -2` below `x^{2}+x-6 = 0`: -2 solves the first equation, of degree three, but this line is about what is left of it.
    func leavesAbove(_ new: Claim, _ x: String) -> Bool {
        guard let current = state.claim, current.line >= line - 1, current.fault == nil, let above = view(current.written, x), !isSolved(above), let chain = above.chain, chain.isEquation, !new.exprs.contains(where: \.hasDecimals),
              let own = solver.complexValues(above, x), !own.isEmpty, let found = solver.complexValues(new, x), !found.isEmpty else { return false }
        func has(_ all: [Complex], _ z: Complex) -> Bool { all.contains { Solver.isNear(z, $0) } }
        let others = found.filter { !has(own, $0) }
        guard !others.isEmpty, own.contains(where: { !has(found, $0) }) else { return false }
        // x = 0 below x^{2}-5x+6 = 0 is the root of the other factor in x(x^{2}-5x+6) = 0, which nothing on the page has yet.
        if others.count == found.count, others.allSatisfy({ z in
            state.pending.contains { !$0.isExtra && $0.x == x && $0.values.contains { Solver.isNear(z, Complex($0)) } }
                || !state.trail.claims.contains { strand in isSolved(strand.written) && view(strand.written, x).flatMap { solver.complexValues($0, x) }.map { has($0, z) } != false }
        }) {
            // x = 5 below x-2 = -3 is a slip in this case, even if x-2 = 3 is the other one.
            return !isNumbered(new, x) && chain.exprs.count == 2 && !chain.exprs[1].isZero && explain(above, new)?.mistake.weight ?? 0 >= 5
        }
        // The case x+2 = 0 may still be open next to x-2 = 0.
        return others.allSatisfy { z in
            state.trail.claims.allSatisfy { strand in
                guard let seen = view(strand.written, x), let all = solver.complexValues(seen, x), has(all, z) else { return true }
                return own.allSatisfy { has(all, $0) }
            }
        }
    }

    /// `x = 3` below `x-5 = 0`, although it is the solution of the case before, `x-3 = 0`.
    private mutating func ofOtherCase(_ new: Claim, _ x: String) -> Finding? {
        guard let current = state.claim, current.line >= line - 1, current.fault == nil, isSolved(new), let seen = view(current.written, x), !isSolved(seen), let chain = seen.chain, chain.isEquation, chain.exprs.count == 2,
              case .values(x, let values) = target(new).asValues, !values.isEmpty, values.variables.isEmpty, let problem = problem(x), problem != seen else { return nil }
        let own = solver.solve(chain.exprs[0], chain.exprs[1], for: x), numbers = values.flatMap(\.branches).map(number)
        guard !own.roots.isEmpty, !own.hasMany, own.isComplete, own.roots.allSatisfy({ isWanted($0.value, x, seen: []) }), !numbers.contains(where: { includes(seen, x, $0) }) else { return nil }
        // x = 2 below z_{1} = 4 and z_{2} = 9 with z = x^{2} is new, and may go with any of the values above.
        let before = (state.trail.claims.map(\.written) + state.trail.elsewhere).filter { isSolved($0) && single($0) == x }
        guard numbers.allSatisfy({ value in before.contains { includes($0, x, value) } }) else { return nil }
        let found = explain(seen, new)
        fail(new, current)
        if let found, found.mistake.weight >= 5 { return .wrong(found.mistake, correction: found.latex) }
        let which = numbers.count == 1 ? "$\(x)=\(values[0].latex)$ belongs" : "These values belong"
        return .wrong(Mistake(.differentSolution, "\(which) to the other case. Here \(EquationDiagnosis.equation(chain.exprs[0], chain.exprs[1])) is to be solved."), correction: solutions(seen, x))
    }

    /// `x = 2, x = 3` below `z_{1} = 4` and `z_{2} = 9` with `z = x^{2}`: a list with a value from every case answers all of them at once.
    private mutating func ofAllCases(_ new: Claim, _ x: String) -> Finding? {
        guard case .any(let all) = new, all.count > 1, isSolved(new), let current = state.claim, let u = single(current.written), u == x || link(u)?.variables == [x], let problem = problem(x) else { return nil }
        // (x+2)(x-3) = 0 for x^{2}-x-6 = 0 is all of it and no case.
        func isCase(_ claim: Claim) -> Bool { u == x ? !isSolved(claim) && belongs(claim, to: problem) && fit(problem, claim) != .same : isSolved(claim) }
        let cases = state.trail.claims.reversed().prefix { single($0.written) == u && isCase($0.written) }, seen = cases.compactMap { view($0.written, x) }
        guard seen.count > 1, seen.count == cases.count, cases.allSatisfy({ $0.fault == nil }) else { return nil }
        let found = all.map { one in seen.map { belongs(one, to: $0) } }, open = seen.indices.filter { i in !found.contains { $0[i] } }
        guard let i = found.firstIndex(where: { !$0.contains(true) }) else { return open.isEmpty ? next(new, Strand(written: .any(seen.reversed()), line: current.line), Step(claim: new)) : nil }
        // x = 4, x = 6 for \sqrt{x} = 2 and \sqrt{x} = 3: the first one is right.
        guard !open.isEmpty, found.contains(where: { $0.contains(true) }), let value = all[i].chain?.exprs.last, value.variables.isEmpty else { return nil }
        let slip = open.count == 1 ? explain(seen[open[0]], all[i])?.mistake : nil, isClear = slip?.weight ?? 0 >= 5
        guard isClear || !value.hasPlusMinus && !value.hasDecimals else { return nil }
        fail(new, current)
        return .wrong(isClear ? slip! : Mistake(.differentSolution, reason(Root(value: number(value), expr: value), x, problem)), correction: solutions(problem, x))
    }

    /// `x = 0` below `u = 1` and `u = 4` with `u = 2^{x}`: the values of all cases may stand below each other before the first one is taken on.
    mutating func ofOpenCase(_ new: Claim, _ step: Step) -> Finding? {
        guard isSolved(new), let x = single(new), let current = state.claim, current.fault == nil, let u = single(current.written), u == x || link(u)?.variables == [x], let problem = problem(x) else { return nil }
        func isCase(_ claim: Claim) -> Bool { u == x ? !isSolved(claim) && claim != problem && fit(problem, claim) != .same && belongs(claim, to: problem) : isSolved(claim) }
        // x = 5 again below x-2 = -3: the case x-2 = 3 is done.
        guard isCase(current.written), !(state.trail.claims.map(\.written) + state.trail.elsewhere).contains(where: { isSolved($0) && single($0) == x && fit($0, new) == .same }) else { return nil }
        for old in state.trail.claims.reversed().prefix(while: { single($0.written) == u }) where old.written != current.written && old.fault == nil && isCase(old.written) {
            guard let seen = view(old.written, x), belongs(new, to: seen) else { continue }
            return next(new, Strand(written: seen, line: old.line), step)
        }
        return nil
    }

    func belongs(_ new: Claim, to old: Claim) -> Bool {
        switch fit(old, new) {
        case .same, .narrower, .positiveBranch: return true
        default: return false
        }
    }

    /// `(x-1)(x^{2}+x+1) = 0` for `x^{3}-1 = 0`, also below `x = 1`: the same equation, not the next one.
    private func isFactored(_ old: Claim, _ new: Claim) -> Bool {
        guard let a = old.chain, let b = new.chain, a.isEquation, b.isEquation, a != b, b.exprs[0].factors.count > 1 || b.exprs[1].factors.count > 1 else { return false }
        return Solver.isMultiple(a, b)
    }

    /// `x+2 = -\sqrt{5}` after `x+2 = \sqrt{5}` and `x = -2+\sqrt{5}`: the case that was left, and not a calculation with the value above.
    func isStillMissing(_ new: Claim) -> Bool {
        guard let x = single(new) else { return false }
        return state.pending.contains { !$0.isExtra && $0.x == x && brings(new, $0) }
    }

    /// Whether a line has one of the solutions that are still missing.
    private func brings(_ new: Claim, _ pending: Derivation.Pending) -> Bool {
        if pending.values.contains(where: { includes(new, pending.x, $0) }) { return true }
        if isComplexPage(pending.x), let whole = solver.complexValues(pending.parent, pending.x), let found = solver.complexValues(.any(pending.parts), pending.x), let own = solver.complexValues(new, pending.x) {
            return own.contains { z in whole.contains { Solver.isNear(z, $0) } && !found.contains { Solver.isNear(z, $0) } }
        }
        guard let result = region(pending.x).compare(pending.parent, .any(pending.parts)) else { return cycleFit(.any(pending.parts), new) == .different }
        return result.missing.contains { stretch in
            guard case .open = stretch, let shared = region(pending.x).compare(pending.parent, new)?.shared else { return false }
            return shared.contains(stretch)
        }
    }

    /// `x-1` and `x+3` for `(x-1)^{2} = (x+3)^{2}`
    func bases(_ claim: Claim, _ x: String) -> (Expr, Expr)? {
        func base(_ e: Expr) -> Expr? {
            if case .root(let a, .two) = e { return base(a) }
            guard case .power(let u, .two) = e, u.depends(on: x) else { return nil }
            return u
        }
        guard let chain = claim.chain, chain.isEquation, chain.exprs.count == 2, let u = base(chain.exprs[0]), let v = base(chain.exprs[1]) else { return nil }
        return (u, v)
    }

    /// The equations without bars that `|x-3| = 2x` stands for, and where each of them counts. `(x-1)^{2} = (x+3)^{2}` has two cases as well.
    func barCases(_ old: Claim, _ x: String) -> [(claim: Claim, only: Claim)] {
        guard let chain = old.chain, chain.sides.count == 2 else { return [] }
        var bars: [Expr] = []
        for e in chain.exprs { e.visit { if case .function(.abs, let u) = $0, u.depends(on: x), !bars.contains(u) { bars.append(u) } } }
        if bars.isEmpty, let (u, v) = bases(old, x) { return [v, .negative(v)].map { .chain(Chain(u, .equal, $0)) }.map { ($0, $0) } }
        guard !bars.isEmpty, bars.count <= 2 else { return [] }
        var cases: [(claim: Claim, only: Claim)] = []
        for signs in bars.count == 1 ? [[1], [-1]] : [[1, 1], [1, -1], [-1, 1], [-1, -1]] {
            let sides = zip(bars, signs).reduce(chain.exprs) { sides, bar in sides.map { $0.replacing(part: .function(.abs, bar.0), with: bar.1 > 0 ? bar.0 : .negative(bar.0)) } }
            let only = zip(bars, signs).map { u, sign in Claim.chain(Chain(u, sign > 0 ? .greaterOrEqual : .less, .zero)) }
            cases.append((.chain(Chain(sides[0], chain.relations[0], sides[1])), .all(only)))
        }
        return cases
    }

    /// `x-3 = 2x` for `|x-3| = 2x`: one of the two equations without the bars. Its solutions still have to be tried.
    func opened(_ old: Claim, _ new: Claim, _ x: String) -> (first: Claim, others: [Claim], only: Claim)? {
        guard let other = new.chain, other.sides.count == 2, !isSolved(new), old != new, case let cases = barCases(old, x), !cases.isEmpty else { return nil }
        guard let at = cases.firstIndex(where: { part in fit(part.claim, new) == .same && (part.claim.chain!.relations[0] == other.relations[0] || other.relations[0].isInequality) }) else { return nil }
        return (cases[at].claim, cases.enumerated().filter { $0.offset != at }.map(\.element.claim), cases[at].only)
    }
}
