import Foundation

extension Derivation {
    /// A line that was worked out from others, right or wrong.
    struct Worked: Equatable {
        var claim: Claim
        /// The line with the slip that it rests on.
        var fault: Int?
    }

    struct Source: Equatable {
        var claim: Claim
        var left: Expr
        var right: Expr
        /// Of which this is the characteristic equation.
        var matrix: [[Expr]]?
    }
}

extension Chain {
    func replacing(_ values: [String: Expr]) -> Chain {
        guard !values.isEmpty, !variables.isDisjoint(with: values.keys) else { return self }
        return Chain(sides.map { $0.map { Side($0.expr.putting(values)) } }, relations, modulus: modulus)
    }

    func replacing(_ name: String, with value: Expr) -> Chain { replacing([name: value]) }
}

extension Expr {
    /// With `t = 2, P = 400`, `P(t)` is 400.
    func putting(_ values: [String: Expr]) -> Expr {
        guard hasUnknownFunction else { return replacing(values) }
        return map { node in
            if case .apply(let name, 0, let arguments) = node, let value = values[name], arguments.count == 1, let x = arguments[0].name, values[x] != nil { return value } else { return node }
        }.replacing(values)
    }

    /// `E[W_{t}]`, which reads like a product
    var hasExpectation: Bool {
        func base(_ e: Expr) -> String? { if case .power(let a, _) = e { return a.name } else { return e.name } }
        func isRandom(_ e: Expr) -> Bool { base(e).map { $0.contains("_") && $0.first?.isUppercase == true } == true }
        return contains { e in
            if case .apply(let name, 0, let arguments) = e, ["E", "E[", "\\mathbb{E}", "\\mathbb{E}["].contains(name) { return arguments.contains(where: isRandom) }
            guard case .product(let all) = e, all.contains(.variable("E")) else { return false }
            return all.contains(where: isRandom)
        }
    }

    /// `AB`: these may be matrices. In `A = xy` it is an area.
    var hasProductOfCapitals: Bool {
        contains { e in
            guard case .product(let all) = e else { return false }
            return Set(all.map { if case .power(let a, _) = $0 { return a } else { return $0 } }.filter(\.isMatrixLike)).count > 1
        }
    }
}

/// Equations that hold together: systems, and formulas with known values.
extension Judge {
    func several(_ old: Claim, _ new: Claim) -> Fit {
        let a = old.chains, b = new.chains
        guard !a.isEmpty, !b.isEmpty, a.allSatisfy(\.isEquation), b.allSatisfy(\.isEquation) else { return .unrelated }
        if case .any = old, case .any = new, a.count == b.count { return a.allSatisfy { p in b.contains { fit(.chain(p), .chain($0)) == .same } } ? .same : .different }
        // x = c \text{ or } ax+b = 0, and then x = c
        if case .any(let all) = old, new.chain != nil { return all.contains { [.same, .positiveBranch].contains(fit($0, new)) } ? .narrower([]) : .unrelated }
        // An equation and its two branches
        if case .any = new, a.count == 1, let name = b[0].solvedName, b.allSatisfy({ $0.solvedName == name }) {
            let (l, r) = (a[0].left!.expr, a[0].right!.expr)
            // x = a\pm b \to x_{1} = a+b, x_{2} = a-b
            if l.name == name, r.hasPlusMinus, b.count == 2, !b.contains(where: { $0.right!.expr.hasPlusMinus }) {
                let all = b.map(\.right!.expr), fits = [[r.withSign(1), r.withSign(-1)], [r.withSign(-1), r.withSign(1)]].map { zip($0, all).allSatisfy { Compare.values($0, $1).isEqual } }
                return fits.contains(true) ? .same : .different
            }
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
        // x = 3, y = 3 for xy = 12 and x+y = 7: each of them is right for another point.
        if points.count > 1, b.count > 1, Set(b.compactMap(\.solvedName)).count == b.count, !points.contains(where: { point in b.allSatisfy { holds(.chain($0), at: [point]) != false } }) { return .different }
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
        // x = 2 \text{ or } x = 4: each of them needs a point.
        if case .any(let all) = claim {
            let verdicts = all.map { holds($0, at: points) }
            return verdicts.contains(false) ? false : verdicts.contains(nil) ? nil : true
        }
        var verdicts: Set<Bool> = []
        for point in points {
            guard claim.variables.isSubset(of: point.keys) else { return nil }
            let values = point.mapValues(\.expr)
            for chain in claim.chains {
                for (i, relation) in chain.relations.enumerated() {
                    guard let a = chain.sides[i]?.expr.replacing(values), let b = chain.sides[i + 1]?.expr.replacing(values) else { return nil }
                    var env = Env()
                    let (p, q) = (a.lanes(&env), b.lanes(&env))
                    guard p.v[0].isFinite, q.v[0].isFinite else { return nil }
                    if Region.compare(relation, p, q)[0] { verdicts.insert(true); continue }
                    let match = relation.claimsEquality ? Compare.values(a, b, rough: algebra.rough, isApproximate: relation == .approximately) : .different
                    if match == .tooCoarse { return nil }
                    verdicts.insert(match.isEqual)
                }
            }
        }
        // True somewhere is enough: the line may be about one of the points.
        return verdicts == [false] ? false : verdicts.contains(true) ? !verdicts.contains(false) || points.count > 1 : nil
    }

    /// Lines that put known numbers in: `v = 5+2\cdot 3` after `v = u+at`, `u = 5`, `a = 2`, `t = 3`.
    mutating func values(_ new: Claim, _ current: Strand<Claim>, _ step: Step) -> Finding? {
        guard case .chain(let chain) = new, chain.isEquation, let l = chain.left?.expr, let r = chain.right?.expr, !state.found.isEmpty else { return nil }
        var known = state.found
        if let name = l.name { known[name] = nil }
        let (p, q) = (l.replacing(known), r.replacing(known))
        if p.variables.isEmpty, q.variables.isEmpty, l.name == nil {
            // An expression at a known value
            // (x+3)(x-2) = 0 below an equation that has more solutions than the known x = -3 is a step of its own.
            let isStep = single(new).map { $0 == single(current.written) } == true && !isSolved(current.written)
            guard !isStep, case .equal = identity.compare(p, q, explains: false) else { return nil }
            return .correct()
        }
        let result = Chain(p, .equal, q)
        let candidates = state.known.reversed().compactMap { equation -> (put: Chain, source: Chain)? in
            guard equation.isEquation else { return nil }
            let a = equation.replacing(known).exprs
            guard a != equation.exprs, !a.variables.isEmpty, a.variables == result.variables else { return nil }
            return (Chain(a[0], .equal, a[1]), equation)
        }
        for (put, _) in candidates where Solver.isMultiple(put, result) || fit(.chain(put), .chain(result)) == .same {
            state.claim = Strand(written: new, line: line)
            note(solution: new)
            return .correct()
        }
        // Another value to try, or a step in one unknown: there the line above says more.
        if let name = l.name, state.found[name] != nil { return nil }
        if let x = single(new), x == single(current.written), !isSolved(current.written) { return nil }
        if asksWhen(new, current.written) { return nil }
        for (put, source) in candidates where put.variables.count == 1 && fit(.chain(put), .chain(result)) == .different {
            guard let found = explain(.chain(put), .chain(result)), found.mistake.weight >= 1 else { continue }
            fail(new, Strand(written: .chain(put), line: line))
            var mistake = found.mistake
            if mistake.weight < 3 { mistake = Mistake(.substitution, "Put the values into \(EquationDiagnosis.equation(source.exprs[0], source.exprs[1])) again and check the result.") }
            return .wrong(mistake, correction: putRight(new, mistake) ?? found.written ?? readable(found.right, put, next: new))
        }
        return nil
    }

    /// `K\approx 1159.27` rather than a fraction with eleven digits
    private func readable(_ right: Chain?, _ put: Chain, next new: Claim) -> String? {
        guard let right, let x = right.solvedName else { return right?.latex }
        return isReadable(right, next: new) ? right.latex : solutions(.chain(put), x, like: new) ?? right.latex
    }

    // MARK: Systems

    /// Equations that hold together, and the row of numbers of each: a given equation, or a line that was worked out.
    private struct Group {
        var chains: [Chain]
        var rows: [[Rational]?] = []
        /// The line with the slip that this one rests on.
        var fault: Int?
        var isGiven = false
        /// The line that this is one of the cases of. Two cases of a line never hold together.
        var origin: Int?
    }

    /// `x = 2, y = 2` for `x = y = 2`, where a system asks for both.
    func parted(_ claim: Claim) -> Claim {
        guard state.known.count > 1, let chain = claim.chain, chain.sides.count > 2, chain.relations.allSatisfy({ $0 == .equal }), chain.exprs.count == chain.sides.count else { return claim }
        let names = chain.exprs.dropLast().compactMap(\.name), value = chain.exprs.last!
        guard names.count == chain.sides.count - 1, value.variables.isDisjoint(with: names), state.known.flatMap(\.exprs).variables.isSuperset(of: names) else { return claim }
        return .all(names.map { .chain(Chain(.variable($0), .equal, value)) })
    }

    /// The cases of a claim: `x = 4 \text{ or } x = -3` has two, `x = 3, y = 2` one.
    private func cases(_ claim: Claim) -> [[Chain]] {
        switch claim {
        case .chain(let chain):
            guard chain.exprs.contains(where: \.hasPlusMinus) else { return [[chain]] }
            return [1, -1].map { sign in [Chain(chain.sides.map { $0.map { Side($0.expr.withSign(sign)) } }, chain.relations)] }
        case .any(let all): return all.flatMap(cases)
        case .all(let all):
            // Every choice of one case each
            return all.reduce([[]]) { sofar, next in
                let more = cases(next)
                return Array(sofar.flatMap { before in more.map { before + $0 } }.prefix(8))
            }
        default: return []
        }
    }

    /// Remembers a line that was worked out, so that later ones may build on it even if there is a slip in it.
    mutating func keep(_ new: Claim) {
        guard let current = state.claim, current.written == new, !state.known.isEmpty, !new.variables.isEmpty, !cases(new).isEmpty, new.chains.allSatisfy({ $0.isEquation && !state.known.contains($0) }) else { return }
        // 2x+4y = 8 after x+2y = 4 may be the second equation as well.
        if current.fault == nil, let last = state.known.last, let chain = new.chain, isNextEquation(new, .chain(last)) {
            state.known.append(chain)
            return
        }
        // Put right: the line with the slip no longer counts.
        if current.fault == nil { state.worked.removeAll { $0.fault != nil && $0.claim.variables == new.variables } }
        state.worked = state.worked.suffix(7) + [.init(claim: new, fault: current.fault)]
    }

    /// Several equations that hold together, one line that was worked out from them, and so on.
    mutating func system(_ new: Claim, _ current: Strand<Claim>, _ step: Step) -> Finding? {
        // L(x,y,\lambda) = xy+\lambda(20-x-2y) says what L means.
        let given = state.known.filter { $0.isEquation && !$0.exprs.contains(where: \.hasUnknownFunction) }, names = given.flatMap(\.exprs).variables
        guard given.count + state.worked.count > 1 || step.isDerived && !given.isEmpty, names.count > 1, given.count <= 8, !new.exprs.contains(where: \.hasOpenPart), !new.exprs.contains(where: \.usesCalculus),
              !(state.hasMatrixLetters || state.letters.mayBeMatrices(names) && given.flatMap(\.exprs).contains(where: \.hasProductOfCapitals)) || !names.contains(where: { Expr.variable($0).isMatrixLike }) else { return nil }
        if new == .noSolution || new == .allReals { return verdict(new, given, names) }
        let targets = cases(new)
        guard !targets.isEmpty, targets.allSatisfy({ $0.allSatisfy(\.isEquation) }) else { return nil }
        guard new.variables.isSubset(of: names) else { return parameters(new, given, names) }
        // One of them again, past a formula such as x = \frac{-b\pm\sqrt{b^{2}-4ac}}{2a}
        if given.dropLast().contains(where: { !isIdentity(.chain($0)) && fit(.chain($0), new) == .same }) { return take(new, fault: nil) }
        if !step.isDerived, isThirdCoordinate(new), isNextCoordinate(new.chain!, after: given) { return fresh(new, current) }
        // y = (x+3)^{2}-1 below y = (x+3)^{2} and y = x^{2}
        if !step.isDerived, let chain = new.chain, let last = given.last, isCurveBelow(chain, last) { return fresh(new, current) }

        if leavesChoice(new, current) { return nil }

        var groups = given.map { Group(chains: [$0], isGiven: true) }
        for (i, item) in state.worked.enumerated() { groups += cases(item.claim).map { Group(chains: $0, fault: item.fault, origin: i) } }
        let table = EquationRows(groups.flatMap(\.chains) + targets.joined(), algebra)
        var at = 0
        for i in groups.indices {
            groups[i].rows = Array(table.rows[at..<(at + groups[i].chains.count)])
            at += groups[i].chains.count
        }
        let wanted = targets.map { chains -> Group in
            defer { at += chains.count }
            return Group(chains: chains, rows: Array(table.rows[at..<(at + chains.count)]))
        }
        let base = groups.filter(\.isGiven), space = table.isLinear && !base.contains { $0.rows[0] == nil } ? RowSpace(base.compactMap { $0.rows[0] }) : nil

        // Right, or right for a line with a slip
        var points = space?.isContradiction == true ? [] : self.points(given)
        // x = 5: y = 3 is about another place if only x = 1 and x = 4 solve the equations.
        let place = (conditions + step.conditions).reduce(into: [String: Expr]()) { $0.merge(plainValues($1)) { a, _ in a } }.filter { names.contains($0.key) && !new.variables.contains($0.key) }
        if !place.isEmpty, let all = points, !all.isEmpty {
            let own = all.filter { point in place.allSatisfy { name, value in point[name].map { abs($0.value - number(value)) <= 0.006 * max(1, abs($0.value)) } ?? true } }
            if own.isEmpty { return nil }
            points = own
        }
        // With all letters zero, x = 2a and x = -a are both true.
        let isEmpty = points.map { points in points.isEmpty || plainValues(new).isEmpty && points.allSatisfy { $0.values.allSatisfy { $0.value == 0 } } } ?? true
        // x^{4}+x = 0 is true for one of the points only.
        let isMixed = points.map { points in new.chain.map { self.isMixed($0, points) || isPartial($0, points, groups.flatMap(\.chains)) } ?? false } ?? false
        let verdict = isEmpty || isMixed ? nil : points.flatMap { fits(wanted, $0) }
        // x = 3, y = 3 for xy = 12 and x+y = 7: each of them is right for another point.
        let isSplit = points.map { points in
            points.count > 1 && targets.contains { chains in
                chains.count > 1 && Set(chains.compactMap(\.solvedName)).count == chains.count && chains.allSatisfy { $0.exprs[1].variables.isEmpty } && points.allSatisfy { point in chains.contains { holds(.chain($0), at: [point]) == false } }
            }
        } ?? false
        // The same on two lines
        if let points, points.count > 1, !step.isDerived, conditions.isEmpty, current.fault == nil, current.line >= line - 1, !given.contains(where: { $0.solvedName != nil }), let chain = new.chain, let name = chain.solvedName, chain.exprs[1].variables.isEmpty, !chain.exprs[1].hasPlusMinus, let old = current.written.chain, let x = old.solvedName, !old.exprs[1].hasPlusMinus, x != name, old.isEquation, old.exprs[1].variables.isEmpty,
           !state.worked.contains(where: { item in item.claim != current.written && item.claim.chains.contains { $0.solvedName == x || $0.solvedName == name } }), case let (finding, right) = placed([x: old, name: chain], after: [name], given, points), case .wrong(let mistake, _, _) = finding {
            return wrong(new, current, mistake, right?[name].map { "\(name)=\($0.expr.latex)" })
        }
        // y = x(x+5) below y = x^{2}+4x is no point of two curves.
        let isCurve = new.chain.map { chain in chain.isEquation && chain.solvedName != nil && chain.variables.count > 1 && given.last.map { $0.solvedName == chain.solvedName && $0.variables == chain.variables } == true } ?? false
        if !isCurve, verdict == true || !isSplit && wanted.allSatisfy({ follows($0, from: base, groups, table) }) { return take(new, fault: nil) }
        let solution = parametricSolution(given, names), isSolution = solution.flatMap { holds(targets, with: $0) }
        if isSolution == true { return take(new, fault: nil) }
        if !budget.isTrial, let fault = slip(behind: wanted, groups, names.count, table) { return take(new, fault: fault) }
        if verdict != true, !hasOwnName(step, new), let (put, right) = rowWithValue(new, given) {
            return wrong(new, current, rewriting(put, new)?.mistake ?? Mistake(.arithmetic, "Put the values in again: the line becomes \(EquationDiagnosis.equation(right.exprs[0], right.exprs[1])).", weight: 5), right.latex)
        }
        if !step.isDerived, isSparseRow(new) { return fresh(new, current) }
        // y = 2a may be a value of the function y = ax.
        // \lambda(x+y-1) = 0 has all the letters: the next condition.
        let isGiven = solution.map { $0.count > 1 && new.variables.isSuperset(of: $0.keys) && new.chain != nil && !step.isDerived } ?? false
        if let solution, isSolution == false, !isGiven, !new.variables.isDisjoint(with: solution.keys), !new.variables.isSubset(of: solution.keys) || new.variables.allSatisfy({ solution[$0]!.variables.isEmpty }), new.chain == nil || current.written.variables != new.variables,
           !state.worked.isEmpty || !given.contains(where: { $0.solvedName.map(solution.keys.contains) ?? false }) {
            let (mistake, correction) = parametricMisfit(new, given, solution), found = explain(new, current, groups, wanted, table)
            return wrong(new, current, found?.mistake ?? mistake, correction)
        }

        // The line above has the same unknown: that is the step to look at.
        if let x = single(new), x == single(current.written), !isSolved(current.written) { return nil }
        if verdict == false, let found = insertedTerm(new, given) { return wrong(new, current, found.mistake, found.right?.latex) }
        if isMixed { return explain(new, current, groups, wanted, table).map { wrong(new, current, $0.mistake, $0.right?.latex) } }
        let isAnswer = isSolved(new) && !new.contains { $0 == .infinity }, isWhole = isAnswer && names.isSubset(of: new.variables)
        if let space, isWhole, given.count >= names.count {
            if space.isContradiction { return wrong(new, current, Mistake(.noSolution, "These equations contradict each other, so there is no solution.", weight: 3), "\\text{no solution}") }
            if space.rank < names.count {
                if let mistake = misfit(new, given) { return wrong(new, current, mistake, nil) }
                state.claim = Strand(written: new, line: line)
                if isChosenVector(new, given) {
                    note(solution: new)
                    state.eigen.hasVector = true
                    return .correct()
                }
                return .incomplete(Mistake(.lostSolution, "These equations have infinitely many solutions. This is only one of them."), correction: general(space, table))
            }
        }
        // 3\cdot(1): 6x+9y = 7 says itself where it comes from.
        if points == nil, let space, step.isDerived, !space.isContradiction, let found = explain(new, current, groups, wanted, table) { return wrong(new, current, found.mistake, found.right?.latex) }
        guard verdict == false, let points, given.count >= names.count || isWhole else { return nil }
        // x = 1, y = 3 and then x = 2: another value to try
        if let name = new.chain?.solvedName, isAnswer, given.contains(where: { $0.solvedName == name && $0.exprs[1].variables.isEmpty }) { return nil }
        // a = 0 below t = 1 or t = 3, with a = 6t-12 further up: when is that so?
        if let name = new.chain?.solvedName, isAnswer, isSolved(current.written), !current.written.variables.contains(name), given.contains(where: { $0.solvedName == name && !$0.exprs[1].variables.isEmpty }) {
            if asksWhen(new, current.written) { return nil }
            if case .any = current.written { return nil }
        }
        let isFinished = names.isSubset(of: state.found.keys)
        if isFinished, !step.isDerived, !(isWhole && isSwapped(new)) {
            state.pending = []
            begin(new)
            return .silent
        }
        if isWhole { return wrong(new, current, isSwapped(new, points) ? Mistake(.differentSolution, "The values are swapped.", weight: 4) : misfit(new, given) ?? Mistake(.differentSolution, "These values do not fit the equations above."), written(points)) }
        // One equation of several is off.
        if case .all(let all) = new, !isWhole {
            let before = state, off = all.filter { claim in !claim.chains.allSatisfy { holds(.chain($0), at: points) == true } }
            if off.count == 1, off[0] != new, let x = single(off[0]), x == single(current.written), let found = explain(current.written, off[0]) { return wrong(new, current, found.mistake, corrected(new, points)) }
            if off.count == 1, off[0] != new, case .wrong(let mistake, let correction, let follows)? = system(off[0], current, step) {
                state.claim = Strand(written: new, fault: current.fault ?? line, line: line)
                return .wrong(mistake, correction: correction, follows: follows)
            }
            state = before
        }
        // x+y = 7 after x+y = 5, x-y = 1: the next system. After 2x+y = 7 it would be a slip in copying.
        if state.worked.isEmpty, !step.isDerived, new.variables == names, let chain = new.chain, chain.solvedName == nil, given.last == current.written.chain, let row = wanted[0].rows[0], case let rows = base.compactMap({ $0.rows[0] }), RowSlip.isCopy(row, in: rows, budget), !(isPlainRow(chain) && row.last == rows.last?.last && RowSlip.isCopy(row, in: rows.suffix(1), budget)) {
            state.pending = []
            begin(new)
            return .silent
        }
        if let found = explain(new, current, groups, wanted, table) { return wrong(new, current, found.mistake, found.right.flatMap { isReadable($0, next: new) ? $0.latex : nil } ?? corrected(new, points)) }
        // 4 = 2+s after 1+2s = 3-t, 2-s = 1+t: the third coordinate
        if !step.isDerived, isThirdCoordinate(new) { return fresh(new, current) }
        if isAnswer || new.variables.count < names.count || step.isDerived {
            return wrong(new, current, substitution(new, given) ?? insertion(new, given) ?? Mistake(.differentSolution, "This does not follow from the equations above."), corrected(new, points))
        }
        // It has all the unknowns, but nothing to do with the equations above: the next problem.
        guard new.variables == names, new.chain?.solvedName == nil else { return nil }
        state.pending = []
        begin(new)
        return .silent
    }

    /// `P = IR^{2}` for `P = VI` with `V = IR`: one formula put into another.
    mutating func formulas(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard let chain = new.chain, chain.isEquation, chain.sides.count == 2, let name = chain.solvedName, let right = chain.right?.expr, !state.hasMatrixLetters else { return nil }
        let given = state.known.filter { $0.isEquation && $0.sides.count == 2 && $0.variables.count > 1 && !$0.exprs.contains { $0.usesCalculus || $0.hasOpenPart || $0.hasMatrix || $0.hasPlusMinus } }
        guard let main = given.last(where: { $0.solvedName == name }), let old = main.right?.expr, case let gone = old.variables.subtracting(right.variables), gone.count == 1, let u = gone.first,
              !state.letters.mayBeMatrices(old.variables.union(right.variables)) || !(old.hasProductOfCapitals || right.hasProductOfCapitals) else { return nil }
        for other in given.reversed() where other != main && !other.variables.contains(name) && other.variables.contains(u) && other.variables.subtracting([u]).isSubset(of: right.variables) {
            guard let value = other.solvedName == u ? other.right?.expr : Isolation(other.exprs[0], other.exprs[1], for: u, algebra)?.rights.last.map(tidy) else { continue }
            let put = old.replacing(u, with: value)
            guard put.variables == right.variables, case .different(let found) = identity.compare(put, right) else { continue }
            let ratio = algebra.form(.quotient(put, right))
            // s = \frac{1}{2}at^{2} below s = vt and v = at has another reason. Other powers of the letters have none.
            if ratio?.constant != nil, ![old, value].contains(where: { e in algebra.form(e).map { !$0.top.leading.value.isOne || !$0.bottom.leading.value.isOne } ?? true || e.contains { $0 == .pi } }) { continue }
            var mistake = found?.isExplained == true ? found?.mistake : nil
            if mistake?.weight ?? 0 < 3, mistake?.kind != .invertedWrongFraction, let ratio, ratio.constant == nil, ratio.top.terms.count == 1, ratio.bottom.terms.count == 1 {
                mistake = Mistake(.substitution, "Put \(EquationDiagnosis.equation(.variable(u), value)) into \(EquationDiagnosis.equation(main.exprs[0], main.exprs[1])) again and check the powers of the letters.", weight: 4)
            }
            guard let mistake else { continue }
            return wrong(new, current, mistake, Chain(.variable(name), .equal, shorter(put)).latex)
        }
        return nil
    }

    /// `2x-3y = 7` or `7 = 2x-3y`, with nothing left to expand
    func isPlainRow(_ chain: Chain) -> Bool {
        chain.exprs.contains { $0.variables.isEmpty } && chain.exprs.flatMap(\.terms).filter { !$0.variables.isEmpty }.allSatisfy { term in term.variables.count == 1 && term.factors.allSatisfy { $0.terms.count == 1 } } && EquationRows([chain], algebra).isLinear
    }

    /// `x-y = 5` after `x+y = 5` is the second equation of a system, not a slip in rewriting the first.
    func isNextEquation(_ new: Claim, _ old: Claim) -> Bool {
        guard let a = old.chain, let b = new.chain, a.isEquation, b.isEquation, b.variables.count > 1 else { return false }
        if isNextCoordinate(b, after: [a]) || isSolvedRow(b, a) { return true }
        guard isPlainRow(a), isPlainRow(b) else { return false }
        let table = EquationRows(state.known + [b], algebra)
        return !table.isLinear || RowSpace(table.rows.dropLast().compactMap { $0 }).rank < table.columns.count
    }

    /// `x^{2}+y^{2}-6x = 7` after `x^{2}+y^{2} = 25`: two curves, both with nothing left to collect. Other terms are no sign of a slip here.
    func isNextCurve(_ new: Claim, _ old: Claim, _ mistake: Mistake) -> Bool {
        guard [.missingTerm, .extraTerm, .coefficient, .wrongInverse, .notEqual].contains(mistake.kind), let a = old.chain, let b = new.chain, a.isEquation, b.isEquation, a.variables == b.variables, b.variables.count > 1 else { return false }
        if mistake.kind == .notEqual { return hasCentre(a) && hasCentre(b) }
        let table = EquationRows([a, b], algebra)
        guard !table.isLinear, let p = table.rows[0], let q = table.rows[1], p.contains(where: { !$0.isInteger }) || q.allSatisfy(\.isInteger) else { return false }
        return zip([a, b], [p, q]).allSatisfy { chain, row in
            chain.exprs.contains { $0.variables.isEmpty } && row.filter { !$0.isZero }.count == chain.exprs.flatMap(\.terms).filter { !$0.isZero }.count
        }
    }

    /// `(x-7)^{2}+(y-1)^{2} = 25`: squares of one letter each make up a number.
    private func hasCentre(_ chain: Chain) -> Bool {
        chain.exprs[1].variables.isEmpty && chain.exprs[0].terms.allSatisfy { term in
            term.variables.count == 1 && term.contains { if case .power(let u, .number(2)) = $0 { return u.terms.allSatisfy { $0.name != nil || $0.variables.isEmpty } } else { return false } }
        }
    }

    private mutating func take(_ new: Claim, fault: Int?) -> Finding {
        // 2x = 10 from two equations is the first line about x, u^{2}-5u+6 = 0 with u = \sqrt{x} is not.
        if let x = single(new), state.claim.flatMap({ single($0.written) }) != x {
            if state.trail.links[x] == nil {
                state.leaveTrail(for: new)
                state.trail = Trail(new, line: line, values: state.trail.values)
            } else { state.trail.note(Strand(written: new, fault: fault, line: line)) }
        }
        state.claim = Strand(written: new, fault: fault, line: line)
        note(solution: new)
        settle(new)
        return .correct(follows: fault)
    }

    private mutating func wrong(_ new: Claim, _ current: Strand<Claim>, _ mistake: Mistake, _ correction: String?) -> Finding {
        let correction = putRight(new, mistake) ?? correction
        state.claim = Strand(written: new, fault: current.fault ?? line, line: line)
        note(solution: new)
        return .wrong(mistake, correction: correction, follows: current.fault)
    }

    /// `a = 0` below `t = 4`, with `a = 6t-12` further up: hardly a value that was worked out.
    private func asksWhen(_ new: Claim, _ old: Claim) -> Bool {
        guard let chain = new.chain, let name = chain.solvedName, chain.right?.expr.isZero == true else { return false }
        return isSolved(old) && !old.variables.contains(name)
    }

    /// "No solution" and "infinitely many solutions"
    private mutating func verdict(_ new: Claim, _ given: [Chain], _ names: Set<String>) -> Finding? {
        let table = EquationRows(given, algebra), rows = table.rows.compactMap { $0 }
        let space = table.isLinear && rows.count == given.count ? RowSpace(rows) : nil
        let points = space?.isContradiction == true ? [] : points(given)
        let isMany = space.map { !$0.isContradiction && $0.rank < names.count } ?? false
        guard points != nil || isMany else { return nil }
        if new == .noSolution ? points?.isEmpty == true : isMany { return .correct() }
        // With a slip on the way it may still be the right conclusion.
        for item in state.worked.reversed() {
            guard let fault = item.fault else { continue }
            let all = cases(item.claim)
            for equation in given {
                let isRight = all.allSatisfy { chains in
                    let table = EquationRows(chains + [equation], algebra), rows = table.rows.compactMap { $0 }
                    if table.isLinear, rows.count == chains.count + 1 {
                        let space = RowSpace(rows)
                        return new == .noSolution ? space.isContradiction : !space.isContradiction && space.rank < rows.count
                    }
                    return new == .noSolution && self.points(chains + [equation])?.isEmpty == true
                }
                if isRight { return .correct(follows: fault) }
            }
        }
        if new == .noSolution { return .wrong(Mistake(.noSolution, isMany ? "These equations have infinitely many solutions." : "This system does have a solution.", weight: 3), correction: points.flatMap { written($0) }) }
        return .wrong(Mistake(.noSolution, points?.isEmpty == true ? "These equations contradict each other, so there is no solution." : "Only some values solve these equations, not all.", weight: 3), correction: points.flatMap { $0.isEmpty ? "\\text{no solution}" : written($0) })
    }

    /// `0 = 3` or `0 = 0` at the end of a system.
    func balance(_ a: Expr, _ b: Expr) -> Finding? {
        guard let p = a.rational, let q = b.rational, state.known.count > 1 || !state.worked.isEmpty && !state.known.isEmpty, state.claim != nil else { return nil }
        let given = state.known.filter(\.isEquation), names = given.flatMap(\.exprs).variables
        guard names.count > 1, given.count == state.known.count else { return nil }
        let worked = state.worked.filter { $0.fault != nil && $0.claim.chain != nil }
        let table = EquationRows(given + worked.compactMap(\.claim.chain), algebra)
        guard table.isLinear || p != q, !table.rows.contains(where: { $0 == nil }) else { return nil }
        let rows = table.rows.compactMap { $0 }, base = Array(rows.prefix(given.count)), space = RowSpace(base)
        let never = "This can never be true, so there is no solution.", always = "This is always true, so there are infinitely many solutions."
        let count = given.count + state.worked.filter { $0.fault == nil && $0.claim.variables.count > 1 }.count
        if p == q ? !space.isContradiction && space.rank < names.count && count >= names.count : space.isContradiction { return .correct(note: p == q ? always : never) }
        for (row, item) in zip(rows.dropFirst(given.count), worked).reversed() {
            for other in base {
                let pair = RowSpace([row, other])
                if p == q ? pair.rank == 1 && !pair.isContradiction : pair.isContradiction { return .correct(note: p == q ? nil : never, follows: item.fault) }
            }
        }
        guard p != q, table.isLinear, given.count >= names.count else { return nil }
        return .wrong(Mistake(.contradiction, space.rank < names.count ? "These equations do not contradict each other, so this cannot come out. Check the last step." : "These equations do have a solution, so this cannot come out. Check the last step."))
    }

    // MARK: What a line follows from

    /// Whether the given equations lead to a group, or any two lines that are right. In numbers it has to hold as well.
    private func follows(_ target: Group, from base: [Group], _ groups: [Group], _ table: EquationRows) -> Bool {
        let isLinked = leads(base, to: target, table) || leads(groups.filter { $0.fault == nil }, one: target, table)
        // ax+by = 0 and bx+ay = 0 lead to x = 0 for most a and b only.
        if table.isComplete || !isLinked && (base.count == 1 || target.chains.contains { $0.variables.count == 1 }) { return isLinked }
        return holdsInGeneral(target.chains, given: base.flatMap(\.chains)) ?? isLinked
    }

    /// Whether the lines at hand, taken together, lead to all equations of a group.
    private func leads(_ base: [Group], to target: Group, _ table: EquationRows) -> Bool {
        let chains = base.flatMap(\.chains), rows = base.flatMap(\.rows)
        return zip(target.chains, target.rows).allSatisfy { leads(chains, rows, to: $0, $1, table) }
    }

    /// Whether two of the lines lead to it.
    private func leads(_ groups: [Group], one target: Group, _ table: EquationRows) -> Bool {
        for i in groups.indices {
            for j in groups.indices where j > i && !areCases(groups[i], groups[j]) {
                guard budget.check() else { return false }
                if leads([groups[i], groups[j]], to: target, table) { return true }
            }
        }
        return false
    }

    /// `x = \sqrt{a}` and `x = -\sqrt{a}`, which would only hold together for `a = 0`.
    private func areCases(_ a: Group, _ b: Group) -> Bool { a.origin != nil && a.origin == b.origin }

    private func leads(_ base: [Chain], _ rows: [[Rational]?], to chain: Chain, _ row: [Rational]?, _ table: EquationRows) -> Bool {
        let known = rows.compactMap { $0 }
        if let row {
            let space = RowSpace(known)
            // Everything follows from a contradiction, so that only counts if it is one itself.
            if space.isContradiction { return row.dropLast().allSatisfy(\.isZero) || known.contains { RowSpace([$0]).contains(row) } }
            if space.contains(row) { return true }
            if table.isLinear, known.count == rows.count { return false }
        }
        // Nothing here says anything about one of the letters.
        guard chain.variables.isSubset(of: base.flatMap(\.exprs).variables) else { return false }
        var rest = base, target = chain
        func put(_ name: String, _ value: Expr) {
            rest = rest.map { $0.replacing(name, with: value) }
            target = target.replacing(name, with: value)
        }
        while let i = rest.firstIndex(where: { $0.solvedName != nil && !$0.exprs[1].hasPlusMinus }) {
            let solved = rest.remove(at: i)
            put(solved.solvedName!, solved.exprs[1])
        }
        if rest.count > 1 {
            // y is gone, so it was put in from an equation that can be solved for it.
            for name in rest.flatMap(\.exprs).variables.subtracting(target.variables).sorted() {
                guard let i = rest.firstIndex(where: { solved($0, for: name) != nil }), let value = solved(rest[i], for: name) else { continue }
                rest.remove(at: i)
                put(name, value)
            }
        }
        // Two ways to write the same equation say no more than one.
        rest.removeAll { algebra.form($0.exprs[0] - $0.exprs[1])?.isZero == true }
        if target.variables.isEmpty || algebra.form(target.exprs[0] - target.exprs[1])?.isZero == true { return identity.compare(target.exprs[0], target.exprs[1], explains: false).isEqual }
        func isEnough(_ one: Chain) -> Bool {
            let key = one.exprs + target.exprs
            if let known = table.answers.known[key] { return known }
            let result = [.same, .narrower([]), .positiveBranch].contains(fit(.chain(one), .chain(target)))
            table.answers.known[key] = result
            return result
        }
        if rest.contains(where: isEnough) { return true }
        // A = x(10-x) from A = xy and x+y = 10
        for equation in rest {
            for name in equation.variables.intersection(target.variables).sorted() {
                guard let value = solved(equation, for: name) else { continue }
                let put = target.replacing(name, with: value)
                if algebra.form(put.exprs[0] - put.exprs[1])?.isZero == true { return true }
            }
        }
        guard base.count > 1, let points = points(base), !points.isEmpty else { return false }
        return holds(.chain(chain), at: points) == true && !isMixed(chain, points) && !isPartial(chain, points, base)
    }

    /// `y = x^{6}` for `4x^{3}-4y = 0` and `4y^{3}-4x = 0` is right in (0, 0) and (1, 1), but not in (-1, -1), and it is no case of an equation such as `x^{2} = y^{2}` either.
    private func isPartial(_ chain: Chain, _ points: [Solver.Point], _ equations: [Chain]) -> Bool {
        guard points.count > 1, chain.variables.count > 1, chain.isEquation, chain.exprs.count == 2, let name = chain.solvedName, let value = chain.right?.expr, !value.hasPlusMinus,
              case let verdicts = points.map({ holds(.chain(chain), at: [$0]) }), verdicts.contains(false), verdicts.contains(true) else { return false }
        return !equations.contains { one in one.isEquation && one.exprs.count == 2 && one.variables.contains(name) && Chain(one.exprs[0], .equal, one.exprs[1]) != chain && algebra.form((one.exprs[0] - one.exprs[1]).replacing(name, with: value))?.isZero == true }
    }

    /// The value of a letter that an equation is linear in.
    func solved(_ chain: Chain, for name: String) -> Expr? {
        guard chain.isEquation, let f = algebra.form(chain.exprs[0] - chain.exprs[1]), f.isPolynomial else { return nil }
        let atom = algebra.atom(.variable(name)), c = f.top.coefficients(in: atom)
        guard c.count == 2, let factor = c[1].constant, !f.atoms.contains(where: { $0 != atom && algebra.atoms[$0].depends(on: name) }), let inverse = (-factor).inverse else { return nil }
        return algebra.expr(c[0].scaled(by: inverse))
    }

    /// Whether every case holds at some point (`true`), or one of them at none (`false`).
    private func fits(_ wanted: [Group], _ points: [Solver.Point]) -> Bool? {
        var isSure = true
        for group in wanted {
            let verdicts = points.map { point in group.chains.map { holds(.chain($0), at: [point]) } }
            if verdicts.contains(where: { $0.allSatisfy { $0 == true } }) { continue }
            if verdicts.allSatisfy({ $0.contains(false) }) { return false }
            isSure = false
        }
        return isSure ? true : nil
    }

    /// Whether an equation in one unknown leaves a point out and has another solution instead. A step may lose solutions or add some, but hardly both.
    private func isMixed(_ chain: Chain, _ points: [Solver.Point]) -> Bool {
        guard points.count > 1, chain.variables.count == 1, let x = chain.variables.first, chain.isEquation, chain.exprs.count == 2, chain.solvedName == nil, !chain.exprs.contains(where: \.hasPlusMinus), case let values = points.compactMap({ $0[x]?.value }), values.count == points.count,
              case let verdicts = points.map({ holds(.chain(chain), at: [$0]) }), verdicts.contains(false), verdicts.contains(true) else { return false }
        return solver.solve(chain.exprs[0], chain.exprs[1], for: x).roots.contains { root in !values.contains { abs($0 - root.value) < 1e-6 * max(1, abs($0)) } }
    }

    /// The line with a slip that this one builds on, together with any other line.
    private func slip(behind wanted: [Group], _ groups: [Group], _ size: Int, _ table: EquationRows) -> Int? {
        guard groups.contains(where: { $0.fault != nil }) else { return nil }
        func fault(_ base: [Int]) -> Int? { base.compactMap { groups[$0].fault }.min() }
        /// The values found last, of every letter
        var values: [String: Int] = [:]
        for (i, group) in groups.enumerated() {
            guard !group.chains.contains(where: { $0.solvedName == nil || !$0.exprs[1].variables.isEmpty }) else { continue }
            for chain in group.chains { values[chain.solvedName!] = i }
        }
        func search(_ target: Group) -> Int? {
            let order = Array(groups.indices.reversed())
            for i in order where groups[i].fault != nil && leads([groups[i]], to: target, table) { return groups[i].fault }
            // Below one equation, the line with the slip took its place.
            guard groups.filter(\.isGiven).count > 1 else { return nil }
            for i in order where groups[i].fault != nil {
                for j in order where j != i && !areCases(groups[i], groups[j]) {
                    guard budget.check() else { return nil }
                    if leads([groups[i], groups[j]], to: target, table) { return fault([i, j]) }
                }
            }
            guard size > 2 else { return nil }
            let found = Set(values.values)
            if fault(Array(found)) != nil {
                for i in order where !found.contains(i) && leads(found.map { groups[$0] } + [groups[i]], to: target, table) { return fault(found + [i]) }
            }
            for i in order where groups[i].fault != nil {
                for j in order where j != i && !areCases(groups[i], groups[j]) {
                    for k in order where k > j && k != i && !areCases(groups[i], groups[k]) && !areCases(groups[j], groups[k]) {
                        guard budget.check() else { return nil }
                        if leads([groups[i], groups[j], groups[k]], to: target, table) { return fault([i, j, k]) }
                    }
                }
            }
            return nil
        }
        let found = wanted.map(search)
        return found.contains { $0 == nil } ? nil : found.compactMap { $0 }.min()
    }

    // MARK: Why it does not follow

    private func explain(_ new: Claim, _ current: Strand<Claim>, _ groups: [Group], _ wanted: [Group], _ table: EquationRows) -> EquationDiagnosis.Found? {
        var best: EquationDiagnosis.Found?
        func note(_ found: EquationDiagnosis.Found?) {
            guard let found, found.mistake.weight >= 3, found.mistake.weight > best?.mistake.weight ?? 0 else { return }
            best = found
        }
        let target = target(new), names = new.variables
        /// `y = 1` is no step from `y = -1`, but the value for another `x`.
        func isValue(_ old: Chain) -> Bool { old.solvedName != nil && old.solvedName == new.chain?.solvedName && isPlain(old.exprs[1]) }
        // The line above comes first.
        if let old = current.written.chain, old.isEquation, old.variables == names, !isValue(old) { note(equations.explain(old, target)) }
        // y = 4 below 2y = 4, with other lines in between
        if best == nil, names.count == 1, isSolved(new), let old = state.worked.last(where: { $0.claim.variables == names && !isSolved($0.claim) })?.claim.chain { note(equations.explain(old, target)) }
        if let best, best.mistake.weight >= 5 { return shaped(best, new) }
        if let chain = new.chain, chain.exprs[1].variables.isEmpty, let row = wanted[0].rows[0], chain.exprs[0].terms.count == row.dropLast().filter({ !$0.isZero }).count {
            // Only what stands on the page as it is in the row. Nobody takes x = 1 away from an equation, it is put in.
            let sources = groups.flatMap { group in zip(group.chains, group.rows).filter { $0.0.exprs[1].variables.isEmpty && $0.0.solvedName.map(names.contains) != false }.compactMap(\.1) }
            // b = 2 after a = 1: a was put in, nothing was added up.
            // Nobody divides 2x+y = 4 by 2 and forgets y to get x = 2.
            if !isSolved(new) || state.found.keys.allSatisfy(names.contains), let slip = RowSlip.find(row, in: sources, budget: budget), !isSolved(new) || table.chain(slip.right).variables == names || slip.parts.count > 1 { note(.init(mistake: elimination(slip, row, sources, table), right: table.chain(slip.right))) }
        }
        // Something put into another equation
        var known = state.found.filter { $0.key != new.chain?.solvedName }
        for chain in state.worked.compactMap(\.claim.chain) + [current.written.chain].compactMap({ $0 }) { if let x = chain.solvedName, !names.contains(x), chain.exprs[1].hasPlusMinus { known[x] = chain.exprs[1] } }
        // y = 3 goes into x = y-1 if that is there, and not into 3x+2y = 12.
        let all = groups.reversed().flatMap(\.chains), own = !isSolved(new) ? [] : all.filter { $0.solvedName == new.chain?.solvedName && !$0.exprs[1].variables.isEmpty && $0.exprs[1].variables.isSubset(of: known.keys) }
        for equation in own.isEmpty ? meant(by: new, all) : own where best?.mistake.weight ?? 0 < 6 && budget.check() {
            let put = known.reduce(equation) { insert($1.key, $1.value, into: $0) }
            if put != equation, put.variables == names { note(rewriting(put, new)) }
            guard let name = equation.solvedName, !names.contains(name), case let value = equation.exprs[1], !value.variables.isEmpty else { continue }
            for other in groups.flatMap(\.chains) where other != equation && other.variables.contains(name) {
                let put = other.replacing(name, with: value)
                guard put.variables == names else { continue }
                if let found = rewriting(put, new) { note(found) } else if let term = dropped(name, value, other, new) {
                    note(.init(mistake: Mistake(.substitution, "Put all of \(value.inline) in for $\(name)$, in brackets: \(term.inline) becomes $\(term.replacing(name, with: value).latex)$.", weight: 5), right: put))
                }
            }
        }
        // "It is 2, not 3+1" says nothing about where 3+1 comes from.
        if own.count == 1, let found = best, found.mistake.kind == .arithmetic, let value = new.chain?.right?.expr, value.terms.count > 1, found.mistake.hint.hasSuffix("not \(value.inline).") {
            let values = own[0].exprs[1].variables.sorted().map { "$\($0)=\(known[$0]!.latex)$" }.joined(separator: " and ")
            best?.mistake = Mistake(.substitution, "Put \(values) into $\(own[0].latex)$ again.", weight: max(5, found.mistake.weight))
        }
        for equation in groups.flatMap(\.chains) where best == nil && equation.variables == names && !isValue(equation) { note(equations.explain(equation, target)) }
        // y = 1 below x = 4: the line with x put in is not on the page, so nobody can check a number in it.
        if let found = best, found.mistake.kind == .illegalCancel || found.mistake.kind == .arithmetic, isSolved(new), let hint = misfit(new, groups.flatMap(\.chains), beside: known) { best?.mistake = Mistake(.differentSolution, hint, weight: found.mistake.weight) }
        // x = 3 below x+y = 7 and y = 2x+1: 3x = 6 is not on the page, so nobody knows what "divide by 3" is about.
        if let kind = best?.mistake.kind, [.coefficient, .wrongInverse, .partOfSideDivided].contains(kind), !groups.contains(where: { $0.chains.contains { $0.variables == names } }), let hint = insertion(new, groups.flatMap(\.chains)) { best?.mistake = hint }
        return best.map { shaped($0, new) }
    }

    /// The equations that have a number of `y = 5-2` or `y = \frac{5-2}{3}`, because that comes from `2x+y = 5` and not from `x-y = 1`. All of them if there is none.
    private func meant(by new: Claim, _ equations: [Chain]) -> [Chain] {
        guard var value = new.chain?.right?.expr, value.variables.isEmpty, new.variables.count == 1 else { return equations }
        if case .quotient(let top, _) = value { value = top }
        let written = value.terms.count > 1 ? value.terms.compactMap { $0.unsigned.1.rational } : []
        let found = equations.filter { $0.solvedName == nil && $0.exprs.contains { $0.terms.contains { t in t.unsigned.1.rational.map(written.contains) == true } } }
        return found.isEmpty ? equations : found
    }

    /// `With x = 4 and y = 1, 3x+2y is 14, not 12.`
    private func misfit(_ new: Claim, _ equations: [Chain], beside known: [String: Expr]) -> String? {
        guard let chain = new.chain, let name = chain.solvedName, let value = chain.right?.expr, value.steps == 0 || value.fractionValue != nil, !equations.contains(where: { $0.solvedName == name }), case let values = known.filter({ $0.value.variables.isEmpty && !$0.value.hasPlusMinus }).merging([name: value], uniquingKeysWith: { $1 }) else { return nil }
        for equation in equations where equation.isEquation && equation.variables.count > 1 && equation.variables.contains(name) && equation.variables.isSubset(of: values.keys) {
            let sides = equation.exprs.map { number($0.replacing(values)) }
            guard sides.count == 2, sides.allSatisfy(\.isFinite), abs(sides[0] - sides[1]) > 1e-6 * max(1, abs(sides[0])) else { continue }
            let texts = equation.variables.sorted().map { "$\($0)=\(algebra.neat(values[$0]!).latex)$" }, start = "With \(texts.dropLast().joined(separator: ", ")) and \(texts.last!), "
            if equation.exprs[1].variables.isEmpty { return start + "\(equation.exprs[0].inline) is $\(Difference.text(sides[0]))$, not \(equation.exprs[1].inline)." }
            return start + "the left side of \(EquationDiagnosis.equation(equation.exprs[0], equation.exprs[1])) is $\(Difference.text(sides[0]))$ and the right side $\(Difference.text(sides[1]))$."
        }
        return nil
    }

    /// Puts a value in for a letter. With `x = \pm 3`, `x^{2}` is `3^{2}`.
    private func insert(_ name: String, _ value: Expr, into equation: Chain) -> Chain {
        guard value.hasPlusMinus else { return equation.replacing(name, with: value) }
        let (a, b) = (equation.replacing(name, with: value.withSign(1)), equation.replacing(name, with: value.withSign(-1)))
        let isEven = zip(a.exprs, b.exprs).allSatisfy { identity.compare($0, $1, explains: false).isEqual }
        return isEven ? a : equation.replacing(name, with: value)
    }

    /// A slip in writing an equation in another way. If one side is still the same, it is in the other.
    private func rewriting(_ old: Chain, _ new: Claim) -> EquationDiagnosis.Found? {
        if let chain = new.chain, chain.isEquation {
            // y = 2\cdot 3+1 is only worked out, nothing is done to both sides.
            if isWorkedOut(old, chain), let found = explain(.chain(old), new) { return found }
            for sides in [old.exprs, old.exprs.reversed()] {
                for i in 0...1 where !sides[1 - i].variables.isEmpty && identity.compare(sides[i], chain.exprs[i], explains: false).isEqual {
                    guard case .different(let found?) = identity.compare(sides[1 - i], chain.exprs[1 - i]), found.mistake.weight >= 3, let right = found.right.flatMap({ shape.of($0, like: chain.exprs[1 - i], after: sides[1 - i])?.expr }) else { continue }
                    return .init(mistake: found.mistake, right: i == 0 ? Chain(chain.exprs[0], .equal, right) : Chain(right, .equal, chain.exprs[1]))
                }
            }
        }
        return equations.explain(old, target(new)).flatMap { $0.mistake.weight >= 3 ? $0 : nil }
    }

    /// `3x+2x-3 = 8` for `3x+2y = 8` with `y = 2x-3`: the factor in front of `y` is gone. Returns the term with the letter.
    private func dropped(_ name: String, _ value: Expr, _ old: Chain, _ new: Claim) -> Expr? {
        guard let chain = new.chain, chain.isEquation else { return nil }
        for (i, side) in old.exprs.enumerated() {
            for (k, term) in side.terms.enumerated() where term.depends(on: name) && term != .variable(name) {
                var terms = side.terms
                terms[k] = term.unsigned.isNegative ? .negative(value) : value
                let put = i == 0 ? Chain(.total(terms), .equal, old.exprs[1]) : Chain(old.exprs[0], .equal, .total(terms))
                if Solver.isMultiple(put, chain) { return term }
            }
        }
        return nil
    }

    /// The corrected line in the shape of the one that was written: `y = 4x-5` rather than `-y-5 = -4x`.
    private func shaped(_ found: EquationDiagnosis.Found, _ new: Claim) -> EquationDiagnosis.Found {
        guard let right = found.right, let chain = new.chain, chain.isEquation else { return found }
        var result = found
        if let name = chain.solvedName, right.solvedName != name {
            if let value = solved(right, for: name) { result.right = Chain(.variable(name), .equal, value) }
        } else if chain.exprs[1].variables.isEmpty, !right.exprs[1].variables.isEmpty {
            let table = EquationRows([right, chain], algebra)
            guard let old = table.rows[0], let new = table.rows[1] else { return found }
            // Scaled so that as many numbers as possible stay as they are
            var best = old, most = 0
            for i in new.indices {
                guard let factor = new[i].divided(by: old[i]), !factor.isZero else { continue }
                let row = old.map { $0 * factor }, count = zip(row, new).filter { $0 == $1 }.count
                if count > most { (best, most) = (row, count) }
            }
            result.right = table.chain(best)
        }
        // x-5+x = 1 for x-5-x = 1, not 2x-5 = 1
        if let own = result.right, own.isEquation, own.exprs.count == 2, chain.exprs.count == 2 {
            let same = zip(own.exprs, chain.exprs).map { algebra.form($0) == algebra.form($1) }
            for (i, j) in [(0, 1), (1, 0)] where same[j] && !same[i] && chain.exprs[i].terms.count > own.exprs[i].terms.count {
                if let side = equations.mended(own.exprs[i], like: chain.exprs[i]) { result.right = i == 0 ? Chain(side, .equal, chain.exprs[1]) : Chain(chain.exprs[0], .equal, side) }
            }
        }
        return result
    }

    /// `14x = 42` for `14x = 38`: the left side stays.
    private func corrected(_ new: Claim, _ points: [Solver.Point]) -> String? {
        // c^{2} = 13 for both values c = \pm\sqrt{13}
        if points.count == 2, !isSolved(new), let chain = new.chain, let x = single(new), chain.isEquation, chain.exprs.count > 1, chain.exprs[0].depends(on: x), chain.exprs[0].terms.count == 1, chain.exprs.dropFirst().allSatisfy(\.variables.isEmpty),
           case let sides = points.compactMap({ $0[x].map { tidy(chain.exprs[0].replacing(x, with: $0.expr)) } }), sides.count == 2, sides[0] == sides[1] { return Chain(chain.exprs[0], .equal, sides[0]).latex }
        guard !isSolved(new), let chain = new.chain, let x = single(new), let value = points.first?[x], points.allSatisfy({ $0[x]?.value == value.value }), points.count == 1 || chain.exprs[0].terms.count == 1, chain.exprs[1].variables.isEmpty else { return written(points, only: new.variables, like: new) }
        return Chain(chain.exprs[0], .equal, tidy(chain.exprs[0].replacing(x, with: value.expr))).latex
    }

    /// The words for a slip in adding or multiplying equations.
    private func elimination(_ slip: RowSlip, _ new: [Rational], _ rows: [[Rational]], _ table: EquationRows) -> Mistake {
        let at = slip.column, isRight = at == table.columns.count
        let written = table.term(at, new[at]).latex, right = table.term(at, slip.right[at]).latex
        let unknown = isRight ? "" : table.algebra.expr(Poly(table.columns[at])).latex
        if slip.parts.count == 1 {
            let factor = slip.parts[0].factor, old = table.term(at, rows[slip.parts[0].row][at])
            if slip.kind == .notMultiplied {
                let isDivided = !factor.isInteger && factor.inverse!.isInteger
                return Mistake(.partOfSideDivided, "\(isDivided ? "Divide" : "Multiply") every term by $\(algebra.number(isDivided ? factor.inverse! : factor).latex)$, also \(old.inline).", weight: slip.weight)
            }
            if factor.isOne { return Mistake(.coefficient, "The equation above has \(old.inline), not $\(written)$.", weight: slip.weight) }
            return Mistake(slip.kind == .sign ? .wrongSign : .arithmetic, slip.kind == .sign ? "Check the sign of $\(written)$." : "Check \(isRight ? "the right side" : "the terms with $\(unknown)$"): \(old.inline) becomes $\(right)$, not $\(written)$.", weight: slip.weight)
        }
        var (p, q) = (slip.parts[0].factor, slip.parts[1].factor), (a, b) = (rows[slip.parts[0].row][at], rows[slip.parts[1].row][at])
        if p.isNegative, !q.isNegative { (p, q, a, b) = (q, p, b, a) }
        let isAdded = p.isNegative == q.isNegative
        /// `2\cdot 5` for numbers, `6y` for terms
        func part(_ factor: Rational, _ value: Rational) -> String {
            isRight && !factor.isOne && !value.isZero ? "\(algebra.number(factor).latex)\\cdot \(value.isNegative ? "(" + algebra.number(value).latex + ")" : algebra.number(value).latex)" : table.term(at, factor * value).latex
        }
        if !isRight, a.isZero || b.isZero { return Mistake(.arithmetic, "Put together, the equations give $\(right)$, not $\(written)$.", weight: slip.weight) }
        let second = part(q.magnitude, b), needsBrackets = second.hasPrefix("-")
        let sum = "\(part(p, a))\(isAdded ? "+" : "-")\(needsBrackets ? "(" + second + ")" : second)"
        switch slip.kind {
        case .otherSign:
            if isRight { return Mistake(.oneSided, "The left sides are \(isAdded ? "added, so add" : "subtracted, so subtract") the right sides as well: $\(sum)=\(right)$.", weight: slip.weight) }
            return Mistake(.wrongSign, "The equations are \(isAdded ? "added" : "subtracted"), and $\(sum)$ is $\(right)$, not $\(written)$.", weight: slip.weight)
        case .notCancelled: return Mistake(.unlikeTerms, "The terms with $\(unknown)$ do not cancel here: $\(sum)$ is $\(right)$.", weight: slip.weight)
        case .sign: return Mistake(.wrongSign, "Check the sign: $\(sum)$ is $\(right)$, not $\(written)$.", weight: slip.weight)
        default: return Mistake(.arithmetic, "Check $\(sum)$: it is $\(right)$, not $\(written)$.", weight: slip.weight)
        }
    }

    /// Values put in with a slip that has no name
    private func substitution(_ new: Claim, _ given: [Chain]) -> Mistake? {
        guard let x = single(new) else { return nil }
        // 2z = 6 stands further up.
        if let item = state.worked.last(where: { single($0.claim) == x && !isSolved($0.claim) }), let found = explain(item.claim, new), found.mistake.weight >= 1 { return found.mistake }
        let known = state.found.filter { $0.key != x }
        if isSolved(new), let hint = misfit(new, given, beside: known) { return Mistake(.differentSolution, hint, weight: 3) }
        guard let equation = given.last(where: { $0.variables.contains(x) && $0.replacing(known).variables == [x] && $0.replacing(known) != $0 }) else { return nil }
        return Mistake(.substitution, "Put the \(known.keys.filter(equation.variables.contains).count == 1 ? "value" : "values") into \(EquationDiagnosis.equation(equation.exprs[0], equation.exprs[1])) again and check the result.")
    }

    /// `x = 2` below `2x+y = 4` and `y = x`: how to get rid of `y`.
    private func insertion(_ new: Claim, _ given: [Chain]) -> Mistake? {
        guard isSolved(new), let x = single(new) else { return nil }
        for row in given {
            guard row.isEquation, row.exprs.count == 2, let y = row.solvedName, y != x, row.exprs[1].variables == [x], let other = given.first(where: { $0 != row && $0.isEquation && $0.exprs.count == 2 && $0.variables == [x, y] }) else { continue }
            if other.solvedName == y { return Mistake(.differentSolution, "Set $\(row.exprs[1].latex)=\(other.exprs[1].latex)$ and solve it for $\(x)$ again.", weight: 3) }
            return Mistake(.differentSolution, "Put $\(row.latex)$ into $\(other.latex)$ and solve it for $\(x)$ again.", weight: 3)
        }
        return nil
    }

    /// The found values with the wrong letters
    private func isSwapped(_ new: Claim, _ points: [Solver.Point]? = nil) -> Bool {
        let chains = new.chains
        guard chains.count == 2, let x = chains[0].solvedName, let y = chains[1].solvedName, x != y else { return false }
        let pairs: [(Double, Double)] = points.map { $0.compactMap { point in point[x].flatMap { a in point[y].map { b in (a.value, b.value) } } } } ?? (state.found[x].flatMap { a in state.found[y].map { b in [(number(a), number(b))] } } ?? [])
        let (p, q) = (number(chains[0].exprs[1]), number(chains[1].exprs[1]))
        return pairs.contains { abs($0.0 - q) < 1e-9 && abs($0.1 - p) < 1e-9 && abs(p - q) > 1e-6 }
    }

    // MARK: Infinitely many solutions

    /// `x = 3-y`: the letters with a pivot by those without
    private func general(_ space: RowSpace, _ table: EquationRows) -> String? {
        let last = table.columns.count
        return zip(space.rows, space.pivots).map { row, pivot in
            var value = Poly(row[last])
            for i in 0..<last where i != pivot { value.add(table.columns[i], -row[i]) }
            return table.term(pivot, .one).latex + "=" + algebra.expr(value).latex
        }.joined(separator: ",\\ ")
    }

    /// `x = 3-2t, y = t`: answers with a letter that may be anything.
    private mutating func parameters(_ new: Claim, _ given: [Chain], _ names: Set<String>) -> Finding? {
        var values: [String: Expr] = [:]
        for chain in new.chains { if let name = chain.solvedName { values[name] = chain.exprs[1] } }
        let free = values.values.reduce(into: Set<String>()) { $0.formUnion($1.variables) }.subtracting(values.keys)
        guard case .all = new, values.count == new.chains.count, names.isSubset(of: values.keys), !free.isEmpty, free.count < names.count else { return nil }
        guard let isRight = holds([given], with: values) else { return nil }
        state.claim = Strand(written: new, fault: isRight ? nil : line, line: line)
        return isRight ? .correct() : .wrong(unfit(new, given, names) ?? Mistake(.differentSolution, "These values do not fit the equations above."))
    }

    /// Not `t = \frac{20\sqrt{1090}}{327}` next to decimals.
    private func isReadable(_ right: Chain, next new: Claim) -> Bool {
        if right.latex.contains("\\approx") || right.exprs.contains(where: \.hasLongNumber) { return false }
        guard right.solvedName != nil, let value = right.right?.expr, value.variables.isEmpty, !value.hasDecimals, value.fractionValue == nil else { return true }
        return !new.hasDecimals && !state.found.values.contains(where: \.hasDecimals)
    }

    /// - Parameter new: The student's line. With decimals in it, a root or a long fraction is shown as a decimal.
    func written(_ points: [Solver.Point], only names: Set<String>? = nil, like new: Claim? = nil) -> String? {
        guard points.count <= 3 else { return nil }
        let isDecimal = new?.hasDecimals == true || new != nil && state.found.values.contains(where: \.hasDecimals)
        func text(_ root: Root) -> String {
            guard isDecimal, root.expr.fractionValue.map({ Expr($0).hasLongNumber }) ?? true else { return "=" + root.expr.latex }
            let value = shown(root, like: new)
            if !value.text.contains(".") { return Relation.approximately.rawValue + " " + Difference.text(root.value, max(2, 3 - Int(clamped: log10(abs(root.value))))) }
            return Printer.join(value.isExact ? "=" : Relation.approximately.rawValue + " ", value.text)
        }
        let all = points.map { point in point.filter { names?.contains($0.key) ?? true }.sorted { $0.key < $1.key }.map { Printer.join($0.key, text($0.value)) }.joined(separator: ",\\ ") }
        return all.indices.filter { !all[..<$0].contains(all[$0]) }.map { all[$0] }.joined(separator: "\\text{ or }")
    }

    /// The equation that a full answer does not solve.
    func misfit(_ new: Claim, _ known: [Chain]) -> Mistake? {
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
}
