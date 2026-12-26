import Foundation

/// How equations, inequalities, systems and solutions follow from what stands above them.
extension Judge {
    /// How a new claim relates to an old one.
    enum Fit: Equatable {
        case same
        /// Some solutions are gone.
        case narrower([Root])
        /// Solutions were added that the old claim does not have.
        case wider([Root])
        /// Only the negative branch is gone, as in `r = \sqrt{A/\pi}`.
        case positiveBranch
        case different
        /// About other things, or out of reach.
        case unrelated
    }

    /// The only unknown of a claim.
    func single(_ claim: Claim) -> String? {
        let names = claim.variables
        return names.count == 1 ? names.first : nil
    }

    var equations: EquationDiagnosis { EquationDiagnosis(algebra: algebra, solver: solver, budget: budget) }

    func region(_ x: String) -> Region { Region(solver: solver, x: x) }

    // MARK: Comparing claims

    func fit(_ old: Claim, _ new: Claim) -> Fit {
        if old == new { return .same }
        if let a = old.chain, let b = new.chain, a.isEquation, b.isEquation {
            if Solver.isMultiple(a, b) { return .same }
            let (l, r, m, s) = (a.left!.expr, a.right!.expr, b.left!.expr, b.right!.expr)
            if a.solvedName != nil, a.solvedName == b.solvedName, !(r.hasPlusMinus || s.hasPlusMinus) {
                let verdict = identity.compare(r, s, explains: false)
                return verdict == .equal ? .same : verdict == .unknown ? .unrelated : .different
            }
            if (l + r).variables.count > 1 || (m + s).variables.count > 1 {
                guard (l + r).variables.isSuperset(of: (m + s).variables), !(l + r).variables.isDisjoint(with: (m + s).variables) else { return .unrelated }
                switch solver.relate(a, b) {
                case .equivalent: return .same
                case .narrower(_, let isNegativeOnly): return isNegativeOnly ? .positiveBranch : .narrower([])
                case .wider: return .wider([])
                case .different: return .different
                case .unknown: return .unrelated
                }
            }
        }
        let names = old.variables.union(new.variables)
        guard names.count == 1, let x = names.first ?? nil, !old.variables.isEmpty else {
            // y = \pm\sqrt{x}, or several equations at once
            return several(old, new)
        }
        if let result = region(x).compare(old, new) {
            if result.isCoarse, !result.isEqual { return .unrelated }
            let lost = result.missing.compactMap(\.root), extra = result.extra.compactMap(\.root)
            if result.isEqual { return .same }
            let isMissingStretch = result.missing.count > lost.count, isExtraStretch = result.extra.count > extra.count
            if isMissingStretch || isExtraStretch {
                if !isExtraStretch, extra.isEmpty, !result.shared.isEmpty { return .narrower(lost) }
                return .different
            }
            if extra.isEmpty { return result.shared.isEmpty ? .different : .narrower(lost) }
            return lost.isEmpty ? .wider(extra) : .different
        }
        // Too many solutions to list, as with \sin x = 0: single values can still be tried.
        return .unrelated
    }

    private func several(_ old: Claim, _ new: Claim) -> Fit {
        let a = old.chains, b = new.chains
        guard !a.isEmpty, !b.isEmpty, a.allSatisfy(\.isEquation), b.allSatisfy(\.isEquation) else { return .unrelated }
        if case .any = old, case .any = new, a.count == b.count { return a.allSatisfy { p in b.contains { fit(.chain(p), .chain($0)) == .same } } ? .same : .different }
        // An equation and its two branches
        if case .any = new, a.count == 1, let name = b[0].solvedName, b.allSatisfy({ $0.solvedName == name }) {
            let (l, r) = (a[0].left!.expr, a[0].right!.expr)
            let holds = b.map { branch in Compare.values(l.replacing(name, with: branch.right!.expr), r.replacing(name, with: branch.right!.expr)) }
            return holds.allSatisfy(\.isEqual) ? .same : holds.contains(.different) ? .different : .unrelated
        }
        guard case .all = new, let points = points(a) else {
            guard case .all = new else { return .unrelated }
            return b.allSatisfy { p in a.contains { fit(.chain($0), .chain(p)) == .same } } ? .same : .unrelated
        }
        let verdicts = b.map { holds(.chain($0), at: points) }
        if verdicts.contains(where: { $0 == false }) { return .different }
        guard verdicts.allSatisfy({ $0 == true }) else { return .unrelated }
        // Everything holds; it is a full answer if it pins down the same points.
        guard let found = self.points(b) else { return .same }
        return found.count >= points.count ? .same : .narrower([])
    }

    /// The points where all equations hold.
    func points(_ chains: [Chain]) -> [Solver.Point]? {
        let pairs = chains.flatMap { chain in zip(chain.exprs, chain.exprs.dropFirst()).map { ($0, $1) } }
        guard !pairs.contains(where: { $0.0.hasPlusMinus || $0.1.hasPlusMinus }) else { return nil }
        return solver.solve(pairs)
    }

    /// Whether a claim holds at every point, at none (`false`), or it cannot be told.
    func holds(_ claim: Claim, at points: [Solver.Point]) -> Bool? {
        guard !points.isEmpty else { return nil }
        var verdicts: Set<Bool> = []
        for point in points {
            guard claim.variables.isSubset(of: point.keys) else { return nil }
            let values = point.mapValues(\.expr)
            for chain in claim.chains {
                for (i, relation) in chain.relations.enumerated() {
                    guard let a = chain.sides[i]?.expr.replacing(values), let b = chain.sides[i + 1]?.expr.replacing(values) else { return nil }
                    var env = Env(), rough = Env()
                    rough.roundsDecimals = true
                    let (p, q) = (a.lanes(&env), b.lanes(&env)), (u, v) = (a.lanes(&rough), b.lanes(&rough))
                    guard p.v[0].isFinite, q.v[0].isFinite else { return nil }
                    if Region.compare(relation, p, q)[0] { verdicts.insert(true) } else if relation == .equal, abs(u.v[0] - v.v[0]) <= 2 * (u.e[0] + v.e[0]) { return nil } else { verdicts.insert(false) }
                }
            }
        }
        // True somewhere is enough: the line may be about one of the points.
        return verdicts == [false] ? false : verdicts.contains(true) ? !verdicts.contains(false) || points.count > 1 : nil
    }

    // MARK: Taking the next step

    mutating func follow(_ new: Claim, _ step: Step) -> Finding {
        guard let current = state.claim else {
            begin(new)
            return .silent
        }
        if state.hasMatrixLetters, (current.written.variables.union(new.variables)).contains(where: { Expr.variable($0).isMatrixLike }) { return fresh(new, current) }
        if current.written.exprs.contains(where: \.hasOpenPart) || new.exprs.contains(where: \.hasOpenPart) { return open(new, current, step) }
        if isIdentity(new) { return .correct() }
        // \frac{1}{2} \leq \frac{2}{3}: just true, unless everything has come down to it.
        if new.variables.isEmpty, let chain = new.chain, chain.sides.count == chain.exprs.count, chain.relations.contains(where: \.isInequality), !current.written.variables.isEmpty, region("x").compare(new, .allReals)?.isEqual == true,
           single(current.written).map({ region($0).compare(current.written, .allReals)?.isEqual != true }) ?? true { return .correct() }
        if isTrivial(new) { return .silent }
        if isTrivial(current.written) || isIdentity(current.written) { return fresh(new, current) }
        // w = \infty
        if new.chain?.solvedName != nil, new.chain?.right?.expr.isInfinite == true { return .silent }
        let names = current.written.variables.union(new.variables), isBound = new.contains { (r: Relation) in r.isInequality }
        if names.count > 1, (current.written.exprs + new.exprs).contains(where: \.isComplex) { return complexStep(new, current) }
        if isBound, current.written.chain?.isEquation == true {
            // x^{2} = 1, x > 0: one of the solutions is meant. With several letters, a term may have been dropped.
            if names.count > 1 { return .silent }
            if isSolved(new), !step.isDerived {
                state.limits.append(new)
                return .silent
            }
        }
        // |a| = 5 \Rightarrow a^{5} = e is about a group.
        if case .power(let a, _)? = new.chain?.left?.expr, a.name != nil, new.chain?.right?.expr == .e, case .function(.abs, _)? = current.written.chain?.left?.expr { return .silent }
        // l = 1 \Rightarrow l(l+1) = 2: true for the value, so it follows.
        if names.count == 1, !isSolved(new), step.isDerived || isBound, let x = names.first, isSolved(current.written) {
            if let result = region(x).compare(current.written, new), !result.isCoarse, result.missing.isEmpty { return .correct(follows: current.fault) }
            if isBound, !step.isDerived { return fresh(new, current) }
        }
        // A bound says little about an equation that comes later.
        if !isBound, current.written.contains(where: { (r: Relation) in r.isInequality }), new.chain?.isEquation == true {
            if isSolved(new), let x = single(new), let value = new.chain?.right?.expr, !value.hasPlusMinus, names.count == 1, includes(current.written, x, number(value)) || step.isDerived == false {
                if includes(current.written, x, number(value)) { return .silent }
            } else if !isSolved(new) { return fresh(new, current) }
        }
        // |z-i| < |z+i| is about the plane.
        if isBound, names.isSubset(of: ["z", "w"]), new.contains(where: { (e: Expr) in if case .function(.abs, _) = e { return true } else { return false } }) { return fresh(new, current) }
        // After an answer comes the next problem.
        if isSolved(current.written), !isSolved(new), !step.isDerived, new.variables == current.written.variables, new.chains.contains(where: \.isEquation) {
            return fresh(new, current)
        }
        var finding = Finding.silent, isDecided = true
        let fit = fit(current.written, new)
        switch fit {
        case .same: finding = accept(new, current)
        case .positiveBranch:
            finding = accept(new, current)
            if case .correct(nil, let follows) = finding { finding = .correct(note: "There is also a negative solution. Leaving it out is fine if this is a length or another positive quantity.", follows: follows) }
        case .narrower(let lost): finding = narrower(new, current, lost, step)
        case .wider(let extra): finding = wider(new, current, extra, step)
        case .different, .unrelated: isDecided = false
        }
        if isDecided { return finding }
        return elsewhere(new, current, step, isDifferent: fit == .different)
    }

    /// Statements with functions that have no formula, such as `y' = 2y`: they can be rewritten, not solved.
    private mutating func open(_ new: Claim, _ current: Strand<Claim>, _ step: Step) -> Finding {
        if let result = values(new, current, step) { return result }
        if let result = derivative(new, current, step) { return result }
        if let result = solution(new, current) { return result }
        let (a, b) = (current.written.map(\.lettered), new.map(\.lettered))
        switch fit(a, b) {
        case .same, .positiveBranch, .narrower, .wider:
            advance(new, current)
            return .correct(follows: current.fault)
        case .unrelated: return fresh(new, current)
        case .different:
            guard a.chain?.solvedName == nil, b.variables.isSubset(of: a.variables), let found = explain(a, b), found.mistake.weight >= 5 else { return fresh(new, current) }
            fail(new, current)
            return .wrong(found.mistake, correction: found.right?.latex, follows: current.fault)
        }
    }

    /// An inequality that holds wherever it makes sense, such as `\ln x \leq x-1`, leads nowhere.
    private func isTrivial(_ claim: Claim) -> Bool {
        guard let chain = claim.chain, chain.sides.count == chain.exprs.count, chain.relations.contains(where: \.isInequality), !claim.variables.isEmpty, chain.sides.count > 2 || chain.exprs[0].name == nil, chain.exprs[1].name == nil || chain.exprs[0].rational == nil else { return false }
        for region in [Env.Region.near, .both, .far] {
            var env = Env.sample(claim.variables, in: region)
            let values = chain.exprs.map { $0.lanes(&env) }
            for (k, relation) in chain.relations.enumerated() {
                let holds = Region.compare(relation, values[k], values[k + 1])
                for i in 0..<8 where values[k].v[i].isFinite && values[k + 1].v[i].isFinite && !holds[i] { return false }
            }
        }
        return true
    }

    private func isIdentity(_ claim: Claim) -> Bool {
        guard let chain = claim.chain, chain.isEquation else { return false }
        return algebra.form(chain.exprs[0] - chain.exprs[1])?.isZero == true
    }

    /// Several letters and an imaginary unit: only what can be shown to follow is marked.
    private mutating func complexStep(_ new: Claim, _ current: Strand<Claim>) -> Finding {
        guard let a = current.written.chain, let b = new.chain, a.isEquation, b.isEquation else { return fresh(new, current) }
        func fits(_ solved: Chain, _ other: Chain) -> Bool {
            guard let name = solved.solvedName, other.variables.contains(name) else { return false }
            return Compare.values(other.exprs[0].replacing(name, with: solved.exprs[1]), other.exprs[1].replacing(name, with: solved.exprs[1])).isEqual
        }
        var follows = Solver.isMultiple(a, b) || fits(b, a) || fits(a, b)
        // |Z| = \omega L from Z = i\omega L
        if !follows, case .function(.abs, let u) = b.exprs[0], u == a.exprs[0] { follows = [.equal, .equalInPart].contains(Compare.values(.function(.abs, a.exprs[1]), b.exprs[1])) }
        guard follows else { return fresh(new, current) }
        advance(new, current)
        return .correct(follows: current.fault)
    }

    /// Whether a solution such as `y = Ce^{2x}` fits a differential equation, or an answer that is missing its constant.
    private mutating func solution(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard let chain = new.chain, chain.isEquation, let left = chain.left?.expr, let value = chain.right?.expr, !value.hasOpenPart, !value.hasIndefiniteIntegral else { return nil }
        var name = left.name
        if case .apply(let f, 0, let arguments) = left, arguments.count == 1, arguments[0].name != nil { name = f }
        guard let name, !value.contains(where: { if case .integral(let a, let v, _?, _) = $0 { return !a.depends(on: v) && !a.variables.isEmpty } else { return false } }) else { return nil }
        for old in ([current.written.chain].compactMap { $0 } + state.known.reversed()) where old.isEquation {
            var x: String?, order = 0
            for e in old.exprs { e.visit { if case .apply(name, let n, let arguments) = $0, n > 0, let v = arguments.first?.name { (x, order) = (v, max(order, n)) } } }
            guard let x, value.depends(on: x) || value.variables.isEmpty else { continue }
            func put(_ e: Expr) -> Expr {
                e.map { node in
                    switch node {
                    case .apply(name, let n, let arguments) where arguments.first?.name == x: return (0..<n).reduce(value) { e, _ in e.differentiated(by: x) }
                    case .variable(name): return value
                    default: return node
                    }
                }
            }
            let sides = old.exprs.map(put)
            guard !sides.contains(where: \.hasOpenPart), !sides.contains(where: \.isUndefined) else { continue }
            let constants = value.variables.subtracting(old.variables).subtracting([x]), isDirect = !old.variables.contains(name) && !(old.exprs[0] + old.exprs[1]).contains { if case .apply(name, 0, _) = $0 { return true } else { return false } }
            if Compare.values(sides[0], sides[1]).isEqual {
                state.claim = Strand(written: new, line: line)
                let hasStart = state.known.contains { $0.exprs.contains { if case .apply(name, _, let arguments) = $0 { return arguments.first?.name == nil } else { return false } } }
                if constants.count < order, isDirect, old == current.written.chain, state.scope.values[name] == nil, state.scope.functions[name] == nil, !hasStart, !state.hasBounds, !state.hasGap { return .incomplete(Mistake(.missingConstant, "Add the constant: $+\\,C$."), correction: Printer.join(chain.latex, "+C")) }
                return .correct(note: constants.count < order && !hasStart && !isDirect ? "This is one solution. The general solution has \(order == 1 ? "a constant" : "\(order) constants") in it." : nil)
            }
            // y' = f(x) only takes one integration.
            guard isDirect, !state.hasGap, order == 1, old.exprs[0].contains(where: { if case .apply(name, 1, _) = $0 { return true } else { return false } }), case .apply = old.exprs[0], !old.exprs[1].hasOpenPart else { continue }
            guard case .different(let diagnosis?) = identity.compare(.integral(old.exprs[1], by: x, from: nil, to: nil), value + (constants.isEmpty ? .variable("C") : .zero)), value.variables.subtracting(constants).isSubset(of: old.exprs[1].variables.union([x])), old.exprs[1].variables.isSubset(of: value.variables.union([x])), old == current.written.chain else { continue }
            state.claim = Strand(written: new, line: line)
            return .wrong(diagnosis.mistake, correction: diagnosis.right.map { left.latex + "=" + $0.latex })
        }
        return nil
    }

    private mutating func begin(_ new: Claim) {
        state.claim = Strand(written: new, line: line)
        state.origin = new
        if single(new) != nil, new.chain?.relations.allSatisfy(\.isInequality) == true { state.limits.append(new) }
        state.known = new.chains.filter(\.isEquation)
        state.found = [:]
        note(solution: new)
    }

    private mutating func advance(_ new: Claim, _ current: Strand<Claim>) {
        if current.written.exprs.contains(where: \.hasPlusMinus), !new.exprs.contains(where: \.hasPlusMinus) { state.branches = current.written }
        state.claim = Strand(written: new, truth: current.truth, fault: current.fault, line: line)
        note(solution: new)
    }

    /// Remembers values such as `x = 3`.
    private mutating func note(solution: Claim) {
        guard !{ if case .any = solution { return true } else { return false } }() else { return }
        for chain in solution.chains { if let name = chain.solvedName, let value = chain.right?.expr, value.variables.isEmpty, !value.hasPlusMinus { state.found[name] = value } }
    }

    func isSolved(_ claim: Claim) -> Bool {
        switch claim {
        case .chain(let chain): return chain.solvedName != nil && chain.right?.expr.variables.isEmpty == true || chain.relations.allSatisfy(\.isInequality) && chain.exprs.allSatisfy { $0.name != nil || $0.variables.isEmpty }
        case .any(let all), .all(let all): return all.allSatisfy(isSolved)
        case .member, .solutionSet, .noSolution, .allReals: return true
        case .undefined: return false
        }
    }

    private mutating func accept(_ new: Claim, _ current: Strand<Claim>) -> Finding {
        // A solution that fits the line above but not the start: it came in on the way.
        if isSolved(new), current.fault == nil, let origin = state.origin, origin != current.written, origin.variables == new.variables, let x = single(new), let result = region(x).compare(origin, new) {
            let extra = result.extra.compactMap(\.root)
            if !extra.isEmpty, result.missing.isEmpty, !result.isCoarse {
                advance(new, current)
                state.pending.append(.init(line: line, x: x, values: extra.map(\.value), isExtra: true, parent: origin))
                return .wrong(Mistake(.extraneousSolution, extra.map { reason($0, x, origin) }.joined(separator: " ")), correction: result.shared.isEmpty ? "\\text{no solution}" : solutions(origin, x))
            }
        }
        advance(new, current)
        settle(new)
        return .correct(follows: current.fault)
    }

    /// Marks earlier lines as complete once a later one brings what they lacked.
    private mutating func settle(_ new: Claim) {
        guard let x = single(new) else { return }
        for i in state.pending.indices.reversed() where state.pending[i].x == x {
            let pending = state.pending[i]
            state.pending[i].values = pending.values.filter { value in
                let isIn = includes(new, x, value)
                return pending.isExtra ? isIn : !isIn
            }
            if state.pending[i].values.isEmpty {
                cleared.insert(pending.line)
                state.pending.remove(at: i)
            }
        }
    }

    private func includes(_ claim: Claim, _ x: String, _ value: Double) -> Bool {
        let point = Claim.chain(Chain(.variable(x), .equal, Solver.written(value)))
        guard let result = region(x).compare(point, claim) else { return false }
        return result.missing.isEmpty
    }

    private func text(_ x: String, _ roots: [Root]) -> String { roots.map { "$\(x)=\($0.expr.latex)$" }.joined(separator: " and ") }

    private mutating func narrower(_ new: Claim, _ current: Strand<Claim>, _ lost: [Root], _ step: Step) -> Finding {
        // Equal to the first line: an extra solution was thrown out.
        if let origin = state.origin, origin != current.written, fit(origin, new) == .same {
            advance(new, current)
            settle(new)
            return .correct(follows: current.fault)
        }
        // Whole numbers with some property: which of them are meant is not said.
        let isCounted = current.written.contains { (e: Expr) in if case .list = e { return true } else if case .function(let name, _) = e { return name == .floor || name == .ceil || name == .factorial } else { return false } }
        if isCounted || rejects(lost, new, step) {
            advance(new, current)
            settle(new)
            return isCounted ? .silent : .correct(follows: current.fault)
        }
        guard let x = single(new) else {
            advance(new, current)
            settle(new)
            if lost.isEmpty, let missing = twoBranches(new) { return .incomplete(missing) }
            return .correct(follows: current.fault)
        }
        // N = 8 was given.
        if let chain = new.chain, chain.left?.expr.name == x, chain.relations[0] == .equal, let known = state.scope.values[x], known == chain.sides[1]?.expr { return .correct(follows: current.fault) }
        let solves = state.origin.map { origin in lost.filter { includes(origin, x, $0.value) } } ?? lost
        advance(new, current)
        // What got lost was wrong anyway.
        if solves.isEmpty, !lost.isEmpty {
            settle(new)
            return .correct(follows: current.fault)
        }
        settle(new)
        state.pending.append(.init(line: line, x: x, values: solves.map(\.value), parent: current.written))
        if current.written.contains(where: { (r: Relation) in r.isInequality }) || new.contains(where: { (r: Relation) in r.isInequality }) {
            // Endpoints, or a whole branch
            if !lost.isEmpty, let found = explain(current.written, new) { return .wrong(found.mistake, correction: solutions(current.written, x)) }
            return .incomplete(Mistake(.inequalityRegion, "This leaves out part of the solution."), correction: solutions(current.written, x))
        }
        // |C|^{2} = 1/4\pi: the sign is free.
        if current.written.contains(where: { (e: Expr) in if case .function(.abs, let u) = e { return u.depends(on: x) } else { return false } }), current.written.contains(where: { (e: Expr) in if case .power(.function(.abs, _), _) = e { return true } else { return false } }) {
            state.pending.removeLast()
            return .correct(note: "The sign can be chosen freely: \(text(x, solves)) also works.", follows: current.fault)
        }
        let isOpposite = isSolved(new) && solves.count == 1 && includes(new, x, -solves[0].value) && solves[0].value != 0
        // Both were written down before; one of them is what the question asks for.
        if isSolved(current.written), isSolved(new), current.written.chains.count > 1 || current.written.chain?.exprs.contains(where: \.hasPlusMinus) != false {
            return .correct(note: "\(text(x, solves)) \(solves.count == 1 ? "solves" : "solve") it as well. Leave it out only if the question says so.", follows: current.fault)
        }
        // Frequencies, lengths and the like are positive anyway.
        if isOpposite, solves[0].value < 0, isPositive(x) || x == "I" && state.hasBounds {
            state.pending.removeLast()
            return .correct(note: "\(text(x, solves)) solves it as well. Leaving it out is fine for a positive quantity.", follows: current.fault)
        }
        let hint = text(x, solves) + (solves.count == 1 ? " also works." : " also work.")
        let isDivided = !isSolved(new) && solves.contains { abs($0.value) < 1e-9 }
        return .incomplete(Mistake(isOpposite ? .missingPlusMinus : .lostSolution, hint + (isDivided ? " It got lost when you divided by \(Expr.variable(x).inline)." : "")), correction: solutions(current.written, x))
    }

    /// Frequencies, radii and deviations
    private func isPositive(_ x: String) -> Bool { ["\\omega", "\\sigma", "\\tau", "\\rho", "r", "R"].contains { x == $0 || x.hasPrefix($0 + "_{") } }

    /// Whether the lost solutions break a bound that was given, as in `x = 2 > 0`.
    private func rejects(_ lost: [Root], _ new: Claim, _ step: Step) -> Bool {
        guard !lost.isEmpty, let x = single(new) else { return false }
        var bounds = (state.limits + step.conditions).filter { single($0) == x }
        if let chain = new.chain, chain.sides.count == 3, chain.left?.expr.name == x, chain.relations[0] == .equal, chain.relations[1].isInequality, let bound = chain.sides[2] { bounds.append(.chain(Chain(.variable(x), chain.relations[1], bound.expr))) }
        // The entries of a Cholesky factor are positive.
        if state.scope.values.values.contains(where: \.hasMatrix), x.contains("_{"), lost.allSatisfy({ $0.value < 0 }) { return true }
        return lost.allSatisfy { root in bounds.contains { !includes($0, x, root.value) } }
    }

    /// `y = \sqrt{a}` for `y^{2} = a`
    private func twoBranches(_ new: Claim) -> Mistake? {
        guard let chain = new.chain, let name = chain.solvedName, let value = chain.right?.expr, case .root = value.unsigned.1 else { return nil }
        return Mistake(.missingPlusMinus, "The negative root solves it as well: $\(name)=\\pm \(value.unsigned.1.latex)$.")
    }

    private mutating func wider(_ new: Claim, _ current: Strand<Claim>, _ extra: [Root], _ step: Step) -> Finding {
        guard let x = single(new), !extra.isEmpty, !(isPositive(x) && !isSolved(new) && extra.allSatisfy { $0.value < 0 }) else {
            // With several letters nothing more can be told than that it follows.
            advance(new, current)
            return .correct(follows: current.fault)
        }
        if isSolved(new) {
            if let truth = current.truth, fit(truth, new) == .same { return recover(new) }
            if let result = branch(new) { return result }
            let mistake: Mistake
            if let old = current.written.chain, let found = equations.explain(old, target(new)), found.mistake.weight >= 3 { mistake = found.mistake } else {
                mistake = Mistake(.extraneousSolution, extra.map { reason($0, x, state.origin ?? current.written) }.joined(separator: " "))
            }
            let correction = solutions(current.truth ?? current.written, x)
            fail(new, current)
            state.pending.append(.init(line: line, x: x, values: extra.map(\.value), isExtra: true, parent: current.written))
            return .wrong(mistake, correction: correction, follows: current.fault)
        }
        // Squaring, or multiplying by the unknown, can add solutions. That is allowed, but they have to be sorted out.
        state.claim = Strand(written: new, truth: current.truth, fault: current.fault, line: line)
        state.pending.append(.init(line: line, x: x, values: extra.map(\.value), isExtra: true, parent: current.written))
        return .incomplete(Mistake(.squaringAddsSolutions, text(x, extra) + (extra.count == 1 ? " does" : " do") + " not solve the line above."))
    }

    private mutating func recover(_ new: Claim) -> Finding {
        state.claim = Strand(written: new, line: line)
        note(solution: new)
        settle(new)
        return .correct()
    }

    private mutating func fail(_ new: Claim, _ current: Strand<Claim>) {
        state.claim = Strand(written: new, truth: current.truth ?? current.written, fault: current.fault ?? line, line: line)
        note(solution: new)
    }

    /// Why a value is no solution of an equation.
    func reason(_ root: Root, _ x: String, _ claim: Claim) -> String {
        let at = "$\(x)=\(root.expr.latex)$"
        var found: String?
        func walk(_ e: Expr) {
            e.children.forEach(walk)
            guard found == nil else { return }
            func value(_ e: Expr) -> Double {
                var env = Env()
                env.push(x, Lanes(root.value))
                return e.lanes(&env).v[0]
            }
            switch e {
            case .quotient(_, let b) where b.depends(on: x) && abs(value(b)) < 1e-9: found = "\(at) makes the denominator \(b.inline) zero, so it is not a solution."
            case .root(let a, let n) where a.depends(on: x) && n.int.map({ $0 % 2 == 0 }) == true && value(a) < -1e-9: found = "\(at) puts a negative number under the root \(e.inline), so it is not a solution."
            case .function(let name, let a) where (name == .ln || name == .log) && a.depends(on: x) && value(a) < 1e-9: found = "\(at) is outside the domain of \(e.inline), so it is not a solution."
            case .log(_, let a) where a.depends(on: x) && value(a) < 1e-9: found = "\(at) is outside the domain of \(e.inline), so it is not a solution."
            default: break
            }
        }
        claim.exprs.forEach(walk)
        if let found { return found }
        if let chain = claim.chain, chain.isEquation, let l = chain.left?.expr, let r = chain.right?.expr {
            var env = Env()
            env.push(x, Lanes(root.value))
            let (p, q) = (l.lanes(&env).v[0], r.lanes(&env).v[0])
            if p.isFinite, q.isFinite { return "\(at) does not solve \(EquationDiagnosis.equation(l, r)): the left side is $\(Difference.text(p))$ and the right side $\(Difference.text(q))$." }
        }
        return "\(at) does not solve the first line."
    }

    /// All solutions, written out.
    func solutions(_ claim: Claim, _ x: String) -> String? {
        guard let stretches = region(x).stretches(claim) else { return nil }
        if stretches.isEmpty { return "\\text{no solution}" }
        let roots = stretches.compactMap(\.root)
        if roots.count == stretches.count {
            guard roots.count <= 4 else { return nil }
            return roots.map { "\(x)=\(($0.expr.hasDecimals ? $0.expr : tidy($0.expr)).latex)" }.joined(separator: "\\text{ or }")
        }
        // Joins neighbouring stretches into intervals.
        var parts: [(from: Root?, to: Root?, left: Bool, right: Bool)] = []
        for (i, stretch) in stretches.enumerated() {
            guard case .open(let a, let b) = stretch else {
                if case .point(let p) = stretch, !(i > 0 && parts.last?.to == p), !(i + 1 < stretches.count && { if case .open(let a, _) = stretches[i + 1] { return a == p } else { return false } }()) { parts.append((p, p, true, true)) }
                continue
            }
            let hasLeft = i > 0 && stretches[i - 1].root == a && a != nil, hasRight = i + 1 < stretches.count && stretches[i + 1].root == b && b != nil
            if hasLeft, let last = parts.indices.last, parts[last].to == a, parts[last].right { (parts[last].to, parts[last].right) = (b, hasRight) } else { parts.append((a, b, hasLeft, hasRight)) }
        }
        guard parts.count <= 3 else { return nil }
        return parts.map { part in
            let (low, high) = (part.from.map { tidy($0.expr).latex }, part.to.map { tidy($0.expr).latex })
            if let low, let high { return low == high ? "\(x)=\(low)" : low + (part.left ? "\\leq " : "<") + x + (part.right ? "\\leq " : "<") + high }
            if let low { return x + (part.left ? "\\geq " : ">") + low }
            return high.map { x + (part.right ? "\\leq " : "<") + $0 } ?? "\(x)\\in\\mathbb{R}"
        }.joined(separator: "\\text{ or }")
    }

    func target(_ claim: Claim) -> EquationDiagnosis.Target {
        switch claim {
        case .chain(let chain): return .relation(chain)
        case .any(let all):
            let chains = all.compactMap(\.chain)
            if let name = chains.first?.solvedName, chains.allSatisfy({ $0.solvedName == name }) { return .values(name, chains.map { $0.right!.expr }) }
        case .member(let side, .finite(let all), false): if let name = side.expr.name { return .values(name, all) }
        case .solutionSet(.finite(let all)): if let x = state.claim.flatMap({ single($0.written) }) { return .values(x, all) }
        default: break
        }
        return .values("", [])
    }

    // MARK: When the line above does not lead here

    /// A line that belongs to an earlier branch: `x = 3` after `(x-2)(x-3) = 0` and `x = 2`.
    private mutating func branch(_ new: Claim) -> Finding? {
        if single(new) == nil, let branches = state.branches, [.same, .narrower([]), .positiveBranch].contains(fit(branches, new)) {
            state.claim = Strand(written: new, line: line)
            return .correct()
        }
        guard let x = single(new) else { return nil }
        for pending in state.pending.reversed() where pending.x == x {
            switch fit(pending.parent, new) {
            case .same, .narrower:
                guard pending.isExtra || pending.values.contains(where: { includes(new, x, $0) }) else { continue }
                state.claim = Strand(written: new, truth: nil, fault: nil, line: line)
                note(solution: new)
                settle(new)
                return .correct()
            default: continue
            }
        }
        return nil
    }

    private mutating func elsewhere(_ new: Claim, _ current: Strand<Claim>, _ step: Step, isDifferent: Bool) -> Finding {
        // Back on the right track after a slip
        if let truth = current.truth, fit(truth, new) == .same { return recover(new) }
        if let result = branch(new) { return result }
        if let origin = state.origin, origin != current.written, current.fault == nil {
            let fit = fit(origin, new)
            if fit == .same { return accept(new, Strand(written: origin, line: line)) }
        }
        if let result = complex(new, current) { return result }
        if let result = values(new, current, step) { return result }
        if let result = derivative(new, current, step) { return result }
        if let result = system(new, current, step) { return result }
        if let result = periodic(new, current, step) { return result }

        // Not implied. Either a slip or a new statement. Several letters and a value for one of them: that is given.
        let names = current.written.variables
        if names.count > 1, isSolved(new) || !new.variables.subtracting(["C", "c", "k", "K"]).isSubset(of: names) || current.written.exprs.contains(where: \.hasMatrixLetters) || new.exprs.contains(where: \.hasMatrixLetters) || givesValue(new, current.written) { return fresh(new, current) }
        // \gamma^{2}-\gamma^{2}v^{2}/c^{2} is gone, but the page says what \gamma is.
        if names.count > 1, !names.subtracting(new.variables).isDisjoint(with: state.scope.values.keys) { return fresh(new, current) }
        let diagnosis = explain(current.written, new)
        let isExplained = (diagnosis?.mistake.weight ?? 0) >= 3
        guard isExplained || isDifferent && isMeant(current.written, new, step) else {
            return state.claim.map { _ in fresh(new, current) } ?? .silent
        }
        let mistake = diagnosis?.mistake ?? fallback(current.written, new)
        guard let mistake else { return fresh(new, current) }
        let right = single(new).flatMap { x in isSolved(new) && x == single(current.written) ? solutions(current.truth ?? current.written, x) : nil } ?? diagnosis?.right?.latex
        fail(new, current)
        return .wrong(mistake, correction: right, follows: current.fault)
    }

    /// `|H|^{2} = 1/2` after a formula for `|H|^{2}`
    private func givesValue(_ new: Claim, _ old: Claim) -> Bool {
        guard let a = old.chain, let b = new.chain, a.isEquation, b.isEquation else { return false }
        return zip(b.exprs, b.exprs.reversed()).contains { part, value in value.variables.isEmpty && part.name == nil && (a.exprs.contains(part) || a.exprs.contains { identity.compare($0, part, explains: false).isEqual }) }
    }

    /// A statement of its own. It joins what is known if it shares a letter.
    private mutating func fresh(_ new: Claim, _ current: Strand<Claim>) -> Finding {
        if single(new) != nil, new.chain?.relations.allSatisfy(\.isInequality) == true || { if case .member = new { return true } else { return false } }() { state.limits.append(new) }
        // Another value for the same letter: what was worked out for the last one no longer counts.
        if let name = new.chain?.solvedName, isSolved(new), state.known.contains(where: { $0.solvedName == name && $0.exprs[1].variables.isEmpty }) {
            state.known.removeAll { $0.solvedName != nil && $0.exprs[1].variables.isEmpty }
            state.found = [:]
        }
        let isShared = !new.variables.isDisjoint(with: state.known.flatMap(\.exprs).variables)
        // `x = 3` was the end of a problem; what follows is the next one.
        if !isShared || single(current.written) != nil && single(new) != nil {
            state.pending = []
            begin(new)
        } else {
            state.known += new.chains.filter { $0.relations.allSatisfy(\.claimsEquality) && $0.sides.first ?? nil != nil }
            state.claim = Strand(written: new, line: line)
            state.origin = nil
            note(solution: new)
        }
        return .silent
    }

    private func explain(_ old: Claim, _ new: Claim) -> EquationDiagnosis.Found? {
        if let a = old.chain, a.sides.count == 2 {
            if a.relations[0].isInequality { return inequality(old, new, a, equations) }
            if let b = new.chain, let name = a.solvedName, name == b.solvedName, let p = a.right?.expr, let q = b.right?.expr, !p.hasPlusMinus, !q.hasPlusMinus {
                guard case .different(let found?) = identity.compare(p, q), found.isExplained else { return nil }
                return .init(mistake: found.mistake, right: found.right.flatMap { self.best($0, like: q) }.map { Chain(.variable(name), .equal, $0) })
            }
            guard let found = equations.explain(a, target(new)) else { return nil }
            return found
        }
        if old.chains.contains(where: { $0.relations.contains(where: \.isInequality) }) { return inequality(old, new, nil, equations) }
        // One of several equations or cases
        var best: EquationDiagnosis.Found?
        for chain in old.chains.prefix(4) where chain.isEquation {
            if let found = equations.explain(chain, target(new)), found.mistake.weight > best?.mistake.weight ?? 2 { best = found }
        }
        return best
    }

    private func inequality(_ old: Claim, _ new: Claim, _ chain: Chain?, _ equations: EquationDiagnosis) -> EquationDiagnosis.Found? {
        guard let x = single(old), single(new) == x || new.variables.isEmpty else { return chain.flatMap { chain in new.chain.flatMap { flipped(chain, $0) } } }
        let judge = region(x)
        if let result = judge.compare(old, new) {
            // The same with every sign turned around
            let turned = turn(new)
            if judge.compare(old, turned)?.isEqual == true {
                let divided = new.chain.flatMap { new in chain.flatMap { EquationDiagnosis.ratio($0.exprs[0], $0.exprs[1], new.exprs[0], new.exprs[1]) } } ?? -1
                return .init(mistake: divided < 0 ? Mistake(.inequalityFlip, "Turn the sign around when you multiply or divide by a negative number.", weight: 8) : Mistake(.inequalityFlip, "The inequality sign points the wrong way. Nothing negative was multiplied or divided here.", weight: 8), right: turned.chain)
            }
            let points = (result.missing + result.extra).compactMap(\.root)
            if points.count == result.missing.count + result.extra.count, let point = points.first {
                let isIn = result.extra.isEmpty, at = "$\(x)=\(tidy(point.expr).latex)$"
                return .init(mistake: Mistake(.inequalityStrictness, isIn ? "\(at) belongs to the solution: use $\\leq$ or $\\geq$, or a square bracket." : "\(at) does not belong to the solution: use $<$ or $>$, or a round bracket.", weight: 7))
            }
        }
        if let chain, let new = new.chain, new.sides.count == 2, let found = equations.explain(chain, .relation(new)), found.mistake.weight >= 3 { return found }
        // The step may be right for the equation and wrong in direction as well.
        guard let result = judge.compare(old, new), let part = result.extra.first ?? result.missing.first else { return nil }
        let isExtra = !result.extra.isEmpty
        let example: Double
        switch part {
        case .point(let root): example = root.value
        case .open(let a?, let b?): example = (a.value + b.value) / 2
        case .open(nil, let b?): example = (b.value - 1).rounded(.down)
        case .open(let a?, nil): example = (a.value + 1).rounded(.up)
        case .open(nil, nil): example = 0
        }
        let at = "$\(x)=\(Difference.text(example))$"
        return .init(mistake: Mistake(.inequalityRegion, isExtra ? "Try \(at): it is allowed here, but it does not fit the line above." : "Try \(at): it fits the line above, but it is not allowed here.", weight: 4))
    }

    /// Several letters: only the direction can be judged.
    private func flipped(_ old: Chain, _ new: Chain) -> EquationDiagnosis.Found? {
        guard new.sides.count == 2, new.relations[0].isInequality, let ratio = EquationDiagnosis.ratio(old.exprs[0], old.exprs[1], new.exprs[0], new.exprs[1]) else { return nil }
        return (ratio > 0 ? old.relations[0] : old.relations[0].flipped) == new.relations[0] ? nil : .init(mistake: Mistake(.inequalityFlip, "Turn the sign around when you multiply or divide by a negative number.", weight: 8), right: Chain(new.sides, [new.relations[0].flipped]))
    }

    private func turn(_ claim: Claim) -> Claim {
        switch claim {
        case .chain(let chain): return .chain(Chain(chain.sides, chain.relations.map(\.flipped)))
        case .any(let all): return .all(all.map(turn))
        case .all(let all): return .any(all.map(turn))
        default: return claim
        }
    }

    /// Whether the line is meant to come from the one above, although it does not.
    private func isMeant(_ old: Claim, _ new: Claim, _ step: Step) -> Bool {
        let (a, b) = (old.variables, new.variables)
        guard !a.isDisjoint(with: b) || b.isEmpty else { return false }
        // An arrow says that it follows, but with several letters it may rest on things that are not on the page.
        if step.isDerived { return a.count == 1 && b.isSubset(of: a) }
        if isSolved(old) { return false }
        if new == .noSolution || new == .allReals { return true }
        if a.count == 1, a == b {
            if isSolved(new) { return true }
            guard let p = old.chain, let q = new.chain, p.sides.count == 2, q.sides.count == 2 else { return false }
            return isNear(p, q)
        }
        // With several letters it may just as well be the next equation of a system.
        guard a == b, let p = old.chain, let q = new.chain, p.sides.count == 2, q.sides.count == 2 else { return false }
        // z = e^{sT} is no way to solve something without exponentials.
        func isTranscendental(_ chain: Chain) -> Bool {
            chain.exprs.contains { $0.contains { e in
                switch e {
                case .function(let name, _): return name != .abs
                case .log: return true
                case .power(_, let n): return !n.variables.isEmpty
                default: return false
                }
            } }
        }
        guard isTranscendental(p) == isTranscendental(q) else { return false }
        // Solved for another letter, with all the same letters in it
        return q.solvedName.map { p.solvedName != $0 && b.count > 2 } ?? false
    }

    /// Whether two equations share enough terms to be two versions of one.
    private func isNear(_ p: Chain, _ q: Chain) -> Bool {
        func terms(_ chain: Chain) -> [Fraction] { chain.exprs.flatMap(\.terms).compactMap { algebra.form($0.unsigned.1) }.filter { !$0.isZero } }
        let old = terms(p), new = terms(q)
        let shared = new.filter(old.contains), hasUnknown = shared.contains { $0.constant == nil }
        // The factored form of something with the same degree
        if q.right?.expr.isZero == true, p.right?.expr.isZero == true, let l = q.left?.expr, l.factors.filter({ $0.terms.count > 1 }).count > 1, let r = p.left?.expr, r.terms.count > 1 { return true }
        return hasUnknown && new.count - shared.count <= 1
    }

    private func fallback(_ old: Claim, _ new: Claim) -> Mistake? {
        guard let x = single(old), let chain = old.chain, chain.isEquation, let l = chain.left?.expr, let r = chain.right?.expr else {
            if new == .noSolution { return Mistake(.noSolution, "There are solutions. Look again.") }
            return single(old) == nil ? Mistake(.differentSolution, "This does not follow from the line above.") : Mistake(.differentSolution, "This has other solutions than the line above.")
        }
        let found = solver.solve(l, r, for: x)
        if new == .noSolution { return found.roots.isEmpty ? nil : Mistake(.noSolution, found.coefficients.count == 3 ? "There are real solutions: the discriminant $b^{2}-4ac$ is not negative." : "There is a solution. Look again.", weight: 3) }
        if new == .allReals { return Mistake(.noSolution, "Only some values solve this, not all.", weight: 3) }
        if found.isEverything { return Mistake(.noSolution, "The line above is true for every \(Expr.variable(x).inline).", weight: 3) }
        if isSolved(new) {
            if found.roots.isEmpty, found.isComplete { return Mistake(.noSolution, found.excluded.isEmpty ? "The line above has no real solution." : reason(found.excluded[0], x, old), weight: 3) }
            // Show that the value does not fit.
            if let value = new.chain?.right?.expr ?? new.chains.first(where: { $0.right.map { Solver.holds(l, r, x, number($0.expr)) != true } ?? false })?.right?.expr, !value.hasPlusMinus {
                let (p, q) = (put(value, l, x), put(value, r, x))
                if p.isFinite, q.isFinite, Difference.text(p) != Difference.text(q) { return Mistake(.differentSolution, "Put $\(x)=\(value.latex)$ into the line above to check: the left side is $\(Difference.text(p))$ and the right side $\(Difference.text(q))$.") }
            }
        }
        if let other = new.chain, other.isEquation, let root = found.roots.first, Solver.holds(other.exprs[0], other.exprs[1], x, root.value) != true {
            return Mistake(.differentSolution, "This does not have the same solutions as the line above. Check what changed on each side.")
        }
        return Mistake(.differentSolution, "This has other solutions than the line above.")
    }

    private func number(_ e: Expr) -> Double {
        var env = Env()
        return e.lanes(&env).v[0]
    }

    private func put(_ value: Expr, _ e: Expr, _ x: String) -> Double { number(e.replacing(x, with: value)) }

    // MARK: Special steps

    /// Solutions that are not real: `x = \pm 2i`, or `x = \frac{-2\pm\sqrt{-16}}{2}`.
    private mutating func complex(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard let old = current.written.chain, old.isEquation, let x = single(current.written), !new.exprs.contains(where: { $0.depends(on: x) && $0.name == nil }), case .values(let name, let values) = target(new).asValues, name == x || name == "", !values.isEmpty else { return nil }
        let all = values.flatMap { value in (value.hasPlusMinus ? [1, -1] : [1]).map { value.withSign($0) } }
        guard all.contains(where: { !number($0).isFinite }), all.allSatisfy({ $0.variables.isEmpty && $0.complex([:]).isFinite }) else { return nil }
        let (l, r) = (old.exprs[0], old.exprs[1])
        let wrong = all.filter { value in !(r.hasPlusMinus ? [1, -1] : [1]).contains { Compare.complex(l.withSign($0).replacing(x, with: value), r.withSign($0).replacing(x, with: value)).isEqual } }
        if wrong.isEmpty {
            advance(new, current)
            let degree = algebra.form(l - r).flatMap { $0.isPolynomial ? $0.top.coefficients(in: algebra.atom(.variable(x))).count - 1 : nil } ?? 0
            if all.count < min(degree, 2) { return .incomplete(Mistake(.missingPlusMinus, "The conjugate solves it as well: complex solutions of a real equation come in pairs.")) }
            return .correct(follows: current.fault)
        }
        let c = solver.solve(l, r, for: x).coefficients
        fail(new, current)
        guard c.count == 3 else { return .wrong(Mistake(.differentSolution, "Put $\(x)=\(tidy(wrong[0]).latex)$ into the line above to check. The two sides differ.")) }
        let d = c[1] * c[1] - 4 * c[2] * c[0], places = Difference.text(d)
        return .wrong(Mistake(.quadraticFormula, "Check the formula $x=\\frac{-b\\pm\\sqrt{b^{2}-4ac}}{2a}$: here $b^{2}-4ac=\(places)$, $-b=\(Difference.text(-c[1]))$ and $2a=\(Difference.text(2 * c[2]))$."))
    }

    /// Lines that put known numbers in: `v = 5+2\cdot 3` after `v = u+at`, `u = 5`, `a = 2`, `t = 3`.
    private mutating func values(_ new: Claim, _ current: Strand<Claim>, _ step: Step) -> Finding? {
        guard case .chain(let chain) = new, chain.isEquation, let l = chain.left?.expr, let r = chain.right?.expr, !state.found.isEmpty else { return nil }
        var known = state.found
        if let name = l.name { known[name] = nil }
        let (p, q) = (l.replacing(known), r.replacing(known))
        if p.variables.isEmpty, q.variables.isEmpty, l.name == nil {
            // An expression at a known value
            guard case .equal = identity.compare(p, q, explains: false) else { return nil }
            return .correct()
        }
        for equation in state.known.reversed() where equation.isEquation {
            let a = equation.exprs.map { $0.replacing(known) }
            guard a[0] != equation.exprs[0] || a[1] != equation.exprs[1], !(a[0] + a[1]).variables.isEmpty, (a[0] + a[1]).variables == (p + q).variables else { continue }
            let put = Chain(a[0], .equal, a[1]), result = Chain(p, .equal, q)
            if Solver.isMultiple(put, result) || fit(.chain(put), .chain(result)) == .same {
                state.claim = Strand(written: new, truth: nil, fault: nil, line: line)
                note(solution: new)
                return .correct()
            }
            if (a[0] + a[1]).variables.count == 1, let found = equations.explain(put, .relation(result)), found.mistake.weight >= 1 {
                fail(new, Strand(written: .chain(put), line: line))
                var mistake = found.mistake
                if mistake.weight < 3 { mistake = Mistake(.substitution, "Put the values into \(EquationDiagnosis.equation(equation.exprs[0], equation.exprs[1])) again and check the result.") }
                return .wrong(mistake, correction: found.right?.latex)
            }
        }
        return nil
    }

    /// Several equations that hold together.
    private mutating func system(_ new: Claim, _ current: Strand<Claim>, _ step: Step) -> Finding? {
        guard state.known.count > 1 || current.written.chains.count > 1, !new.variables.isEmpty || new == .noSolution else { return nil }
        let known = state.known.isEmpty ? current.written.chains : state.known
        let names = known.flatMap(\.exprs).variables
        guard names.count > 1, new.variables.isSubset(of: names) else { return nil }
        let points = points(known)
        if new == .noSolution {
            guard let points else { return nil }
            return points.isEmpty ? .correct() : .wrong(Mistake(.noSolution, "This system does have a solution.", weight: 3), correction: written(points))
        }
        // It may simply be one of them, rewritten.
        if let chain = new.chain, chain.isEquation, known.contains(where: { fit(.chain($0), new) == .same }) {
            state.claim = Strand(written: new, line: line)
            return .correct()
        }
        guard let points, !points.isEmpty else { return points == nil || state.claim?.written.chains.count != known.count || known.count < 2 || !isSolved(new) ? nil : .wrong(Mistake(.noSolution, "These equations contradict each other, so there is no solution.", weight: 3)) }
        switch holds(new, at: points) {
        case true?:
            state.claim = Strand(written: new, line: line)
            note(solution: new)
            return .correct()
        case false?:
            // Right for the values found so far, although one of them is wrong?
            let known = known + state.found.filter { name, _ in new.chain?.solvedName != name }.map { Chain(.variable($0.key), .equal, $0.value) }
            if let chain = new.chain, chain.isEquation {
                for equation in known {
                    let pair = equation.exprs.map { $0.replacing(state.found.filter { $0.key != chain.solvedName }) }
                    if pair != equation.exprs, fit(.chain(Chain(pair[0], .equal, pair[1])), new) == .same {
                        state.claim = Strand(written: new, truth: nil, fault: current.fault, line: line)
                        note(solution: new)
                        return .correct(follows: current.fault)
                    }
                }
            }
            var best: EquationDiagnosis.Found?
            for equation in known.prefix(4) where equation.isEquation {
                let pair = equation.exprs.map { $0.replacing(state.found.filter { $0.key != new.chain?.solvedName }) }
                for old in [equation, Chain(pair[0], .equal, pair[1])] {
                    if let found = equations.explain(old, target(new)), found.mistake.weight > best?.mistake.weight ?? 0 { best = found }
                }
            }
            let isWhole = names.isSubset(of: new.variables) && isSolved(new)
            guard best != nil || isWhole || step.isDerived || isSolved(new) || state.known.count >= names.count else { return nil }
            let mistake = best.flatMap { $0.mistake.weight >= 3 ? $0.mistake : nil } ?? misfit(new, known) ?? Mistake(.differentSolution, "This does not fit the equations above.")
            fail(new, current)
            return .wrong(mistake, correction: best?.right?.latex ?? (isSolved(new) ? written(points, only: new.variables) : nil))
        case nil: return nil
        }
    }

    private func written(_ points: [Solver.Point], only names: Set<String>? = nil) -> String? {
        guard points.count <= 3 else { return nil }
        return points.map { point in point.filter { names?.contains($0.key) ?? true }.sorted { $0.key < $1.key }.map { "\($0.key)=\($0.value.expr.latex)" }.joined(separator: ",\\ ") }.joined(separator: "\\text{ or }")
    }

    /// The equation that a full answer does not solve.
    private func misfit(_ new: Claim, _ known: [Chain]) -> Mistake? {
        var values: [String: Expr] = [:]
        for chain in new.chains { if let name = chain.solvedName { values[name] = chain.right!.expr } }
        for equation in known where equation.isEquation && equation.exprs.variables.isSubset(of: values.keys) {
            let (l, r) = (equation.exprs[0], equation.exprs[1]), (p, q) = (number(l.replacing(values)), number(r.replacing(values)))
            if p.isFinite, q.isFinite, abs(p - q) > 1e-6 * max(1, abs(p)) {
                return Mistake(.differentSolution, "These values do not fit \(EquationDiagnosis.equation(l, r)): the left side is $\(Difference.text(p))$ and the right side $\(Difference.text(q))$.", weight: 2)
            }
        }
        return nil
    }

    /// Equations such as `\sin x = 1/2`, whose solutions cannot all be listed: a value can only be right or wrong.
    private mutating func periodic(_ new: Claim, _ current: Strand<Claim>, _ step: Step) -> Finding? {
        guard let x = single(current.written), let chain = current.written.chain, chain.isEquation, let l = chain.left?.expr, let r = chain.right?.expr, solver.solve(l, r, for: x).hasMany else { return nil }
        let values: [Expr]
        switch target(new) {
        case .values(let name, let all) where name == x: values = all
        case .relation(let other) where other.solvedName == x: values = [other.right!.expr]
        default: return nil
        }
        guard !values.isEmpty else { return nil }
        // x = \frac{\pi}{6}+2\pi n
        let counters = values.variables
        guard counters.count <= 1, counters.isSubset(of: ["n", "k", "m", "N", "K"]) else { return nil }
        func solves(_ value: Expr, inDegrees: Bool) -> Bool {
            for sign in value.hasPlusMinus ? [1, -1] : [1] {
                for n in counters.isEmpty ? [0] : [0, 1, 2, -1, 3] {
                    let v = value.withSign(sign).replacing(counters.first ?? "", with: Expr(n))
                    guard Solver.holds(l, r, x, number(inDegrees ? .degrees(v) : v), error: v.hasDecimals ? 0.5 * pow(10, -Double(v.decimalPlaces)) * (inDegrees ? .pi / 180 : 1) : 0) == true else { return false }
                }
            }
            return true
        }
        let isRight = values.allSatisfy { solves($0, inDegrees: false) }, isDegrees = !isRight && values.allSatisfy { solves($0, inDegrees: true) }
        if isRight || isDegrees {
            advance(new, current)
            if !counters.isEmpty { return .correct(follows: current.fault) }
            if isDegrees, values.contains(where: { $0.rational.map { $0.magnitude > 1 } ?? false }) { return .correct(note: "Write the degree sign: \(Expr.degrees(values[0]).inline).", follows: current.fault) }
            return .silent
        }
        let found = equations.explain(chain, target(new))
        let value = values.first { !solves($0, inDegrees: false) } ?? values[0]
        let (p, q) = (put(value, l, x), put(value, r, x))
        fail(new, current)
        if let found, found.mistake.weight >= 3 { return .wrong(found.mistake, correction: found.right?.latex) }
        guard counters.isEmpty, p.isFinite, q.isFinite else { return .wrong(Mistake(.differentSolution, "Not all of these values solve the line above.")) }
        return .wrong(Mistake(.differentSolution, "Put $\(x)=\(value.latex)$ into the line above to check: the left side is $\(Difference.text(p))$ and the right side $\(Difference.text(q))$."))
    }

    /// Differentiating an equation in x and y.
    private mutating func derivative(_ new: Claim, _ current: Strand<Claim>, _ step: Step) -> Finding? {
        guard case .chain(let chain) = new, chain.isEquation, let l = chain.left?.expr, let r = chain.right?.expr else { return nil }
        // Which function of what?
        var name: String?, x: String?
        (l + r).visit { if case .apply(let f, 1, let arguments) = $0, arguments.count == 1, let v = arguments[0].name, v != f { (name, x) = (f, v) } }
        if name == nil, l.variables.union(r.variables).isSubset(of: ["x", "y"]) { (name, x) = ("y", "x") }
        guard let name, let x, state.scope.functions[name] == nil else { return nil }
        if let result = rates(chain, x) { return result }
        guard name == "y", x == "x" else { return nil }
        for old in state.known.reversed() where old.isEquation {
            let sides = old.exprs
            guard (sides[0] + sides[1]).depends(on: name), (sides[0] + sides[1]).depends(on: x), !(sides[0] + sides[1]).contains(where: { if case .apply(name, _, _) = $0 { return true } else { return false } }) else { continue }
            let whole = Expr.apply(name, primes: 0, [.variable(x)]), prime = Expr.apply(name, primes: 1, [.variable(x)]), slope = Expr.variable("\\upsilon")
            func plain(_ e: Expr) -> Expr { e.replacing(part: prime, with: slope).replacing(part: whole, with: .variable(name)) }
            let open = sides.map { $0.replacing(name, with: whole) }
            let right = Chain(plain(open[0].differentiated(by: x)), .equal, plain(open[1].differentiated(by: x))), written = Chain(plain(l), .equal, plain(r))
            let hint = "$\(name)$ depends on $\(x)$, so the chain rule brings a factor \(prime.inline) when you differentiate it."
            // 2x+2y = 0
            if !(l + r).usesCalculus {
                guard right.exprs.variables.contains("\\upsilon"), Solver.isMultiple(Chain(right.exprs[0].replacing("\\upsilon", with: .one), .equal, right.exprs[1].replacing("\\upsilon", with: .one)), written) else { continue }
                state.claim = Strand(written: new, line: line)
                return .wrong(Mistake(.implicitDerivative, hint), correction: Chain(right.exprs[0].replacing(part: slope, with: prime), .equal, right.exprs[1].replacing(part: slope, with: prime)).latex)
            }
            if Solver.isMultiple(right, written) || [.same, .narrower([])].contains(fit(.chain(right), .chain(written))) {
                state.claim = Strand(written: new, line: line)
                return .correct()
            }
            // Slips in either side
            var best: Mistake?
            for i in 0..<2 {
                let other = plain(open[1 - i].differentiated(by: x))
                for (wrong, mistake) in open[i].misdifferentiated(by: x) where mistake.weight > best?.weight ?? Int.min && budget.check() {
                    let chain = Chain(plain(wrong), .equal, other)
                    guard Solver.isMultiple(chain, written) || fit(.chain(chain), .chain(written)) == .same else { continue }
                    best = mistake
                    if mistake.kind == .chainRule { best = Mistake(.implicitDerivative, hint, weight: mistake.weight) }
                }
            }
            guard best != nil || state.known.count == 1 && current.written.chain == old && written.variables.isSubset(of: right.variables) && (written.exprs[0] == slope || step.isDerived) else { continue }
            let correction = algebra.form(right.exprs[0] - right.exprs[1]).flatMap { f -> String? in
                let c = f.top.coefficients(in: algebra.atom(slope))
                guard c.count == 2, let value = try? algebra.divide(Fraction(-c[0]), Fraction(c[1])) else { return nil }
                return prime.latex + "=" + algebra.expr(value).latex
            }
            state.claim = Strand(written: new, line: line)
            return .wrong(best ?? Mistake(.implicitDerivative, "Differentiate both sides again. Every term with $\(name)$ brings a factor \(prime.inline)."), correction: correction)
        }
        return nil
    }

    /// Related rates: `\frac{dV}{dt} = 4\pi r^{2}\frac{dr}{dt}` from `V = \frac{4}{3}\pi r^{3}`.
    private mutating func rates(_ new: Chain, _ x: String) -> Finding? {
        var names = Set<String>()
        for e in new.exprs { e.visit { if case .apply(let f, 1, let arguments) = $0, arguments == [.variable(x)] { names.insert(f) } } }
        guard !names.isEmpty, names != ["y"] || x != "x" else { return nil }
        for old in state.known.reversed() where old.isEquation && !old.exprs.contains(where: \.hasUnknownFunction) && names.isSubset(of: old.exprs.variables) {
            let functions = Dictionary(uniqueKeysWithValues: names.map { ($0, Expr.apply($0, primes: 0, [.variable(x)])) })
            func plain(_ e: Expr) -> Expr { functions.reduce(e) { $0.replacing(part: $1.value, with: .variable($1.key)) }.lettered }
            let right = Chain(plain(old.exprs[0].replacing(functions).differentiated(by: x)), .equal, plain(old.exprs[1].replacing(functions).differentiated(by: x))), written = Chain(plain(new.exprs[0]), .equal, plain(new.exprs[1]))
            if Solver.isMultiple(right, written) || [.same, .narrower([])].contains(fit(.chain(right), .chain(written))) {
                state.claim = Strand(written: .chain(new), line: line)
                return .correct()
            }
        }
        return nil
    }

    // MARK: Congruences

    mutating func modular(_ chain: Chain, _ step: Step) -> Finding {
        guard let m = chain.modulus.flatMap({ algebra.form($0)?.constant?.int }), m > 1, m < 5000 else { return .silent }
        let sides = chain.exprs
        /// The residues that solve a congruence, for one unknown.
        func residues(_ sides: [Expr], _ x: String) -> Set<Int>? {
            var result = Set<Int>()
            for start in stride(from: 0, to: m, by: 8) {
                var env = Env(), v = Eight.zero
                for i in 0..<8 { v[i] = Double(start + i) }
                env.push(x, Lanes(v: v, e: .zero))
                let all = sides.map { $0.lanes(&env) }
                for i in 0..<8 where start + i < m {
                    guard all.allSatisfy({ $0.v[i].isFinite && abs($0.v[i]) < 1e15 }) else { return nil }
                    let isWhole = all.allSatisfy { $0.v[i] == $0.v[i].rounded() }
                    if isWhole, all.dropFirst().allSatisfy({ ($0.v[i] - all[0].v[i]).truncatingRemainder(dividingBy: Double(m)) == 0 }) { result.insert(start + i) }
                }
            }
            return result
        }
        let names = sides.variables
        if names.isEmpty {
            let values = sides.compactMap { algebra.form($0)?.constant }
            guard values.count == sides.count, values.allSatisfy(\.isInteger) else { return .silent }
            for (a, b) in zip(values, values.dropFirst()) where !((a - b).top % BigInt(m)).isZero {
                let rest = ((a.top % BigInt(m)) + BigInt(m)) % BigInt(m)
                return .wrong(Mistake(.modular, "$\(a)$ leaves the remainder $\(rest)$ when divided by $\(m)$, so it is not congruent to $\(b)$."), correction: "\(a)\\equiv \(rest)\\pmod{\(m)}")
            }
            return .correct()
        }
        guard names.count == 1, let x = names.first, let new = residues(sides, x) else { return .silent }
        defer { state.claim = Strand(written: .chain(chain), line: line) }
        guard let old = state.claim?.written.chain, old.modulus == chain.modulus, old.exprs.variables == [x], let before = residues(old.exprs, x) else { return .silent }
        if new == before { return .correct() }
        let hint = new.isStrictSubset(of: before) ? "There are more solutions modulo $\(m)$." : "Check this step modulo $\(m)$. Dividing is only allowed by numbers that share no factor with $\(m)$."
        return new.isStrictSubset(of: before) ? .incomplete(Mistake(.modular, hint)) : .wrong(Mistake(.modular, hint), correction: before.isEmpty ? "\\text{no solution}" : before.count <= 4 ? "\(x)\\equiv " + before.sorted().map(String.init).joined(separator: ",") + "\\pmod{\(m)}" : nil)
    }
}

extension Expr {
    func visit(_ body: (Expr) -> Void) {
        body(self)
        for child in children { child.visit(body) }
    }
}
