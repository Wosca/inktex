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

    private func names(_ old: Claim, _ new: Claim) -> Set<String> { old.variables.union(new.variables) }

    func fit(_ old: Claim, _ new: Claim) -> Fit {
        let result = plainFit(old, new)
        if result == .same, isOff(old, new) { return .different }
        guard result == .different || result == .unrelated, isFactor(new, of: old) else { return result }
        return .narrower(single(old).flatMap { region($0).compare(old, .noSolution) }?.missing.compactMap(\.root) ?? [])
    }

    /// `t = -9\ln 0.8` for `0.8 = e^{-0.1t}`: a result with a logarithm is exact, so the numbers in it are not taken as rounded.
    private func isOff(_ old: Claim, _ new: Claim) -> Bool {
        guard algebra.rough.isEmpty, let a = old.chain, let b = new.chain, a.isEquation, b.isEquation, b.exprs.count == 2, let x = b.solvedName, single(old) == x, a.solvedName == nil, b.exprs[1].variables.isEmpty, b.exprs[1].hasLogarithm, !b.exprs[1].hasPlusMinus, a.exprs.contains(where: \.hasDecimals) || b.exprs[1].hasDecimals else { return false }
        func decimals(_ all: [Expr]) -> Set<Rational> {
            var result = Set<Rational>()
            for e in all { _ = e.contains { if case .decimal(let value, _) = $0 { result.insert(value) }; return false } }
            return result
        }
        // 0.8 from \frac{60}{75} is exact as well.
        var given = decimals(a.exprs)
        for e in a.exprs { _ = e.contains { if let n = $0.rational { given.insert(n) }; return false } }
        guard given.count < 12, decimals([b.exprs[1]]).allSatisfy({ n in given.contains(n) || given.contains { p in given.contains { q in p.divided(by: q) == n || p * q == n } } }) else { return false }
        let at = [x: b.exprs[1].number()], (p, q) = (a.exprs[0].number(at), a.exprs[1].number(at))
        return p.isFinite && q.isFinite && abs(p - q) > 1e-3 * max(abs(p), abs(q))
    }

    /// `r^{2} = 25` for `\pi r^{2} = 78.5`: as exact as the 78.5 is, although 25 has no decimals that say so.
    private func isRoundedWhole(_ a: Chain, _ b: Chain) -> Bool {
        guard b.exprs.count == 2, let n = b.exprs[1].int, abs(n) > 1, a.exprs.count == 2, a.exprs.contains(where: \.hasDecimals), !b.exprs[0].hasDecimals, a.variables.count == 1, a.variables == b.variables, let x = a.variables.first else { return false }
        let values = solver.solve(a.exprs[0], a.exprs[1], for: x).roots.map { put(Solver.written($0.value), b.exprs[0], x) }
        guard let value = values.first, values.allSatisfy({ abs($0 - value) < 1e-9 * max(1, abs(value)) }), abs(value - Double(n)) < 1e-3 * abs(value) else { return false }
        // 78.5 stands for anything from 78.45 to 78.55.
        var error = 0.0
        for side in a.exprs { side.visit { if case .decimal(let value, let places) = $0, !value.isZero { error += 0.5 * pow(10, -Double(places)) / abs(value.double) } } }
        return abs(value - Double(n)) <= error * abs(value)
    }

    /// The negative solutions of `\ln x^{2} = 4` are gone in `2\ln x = 4`, although the terms agree wherever both have a value.
    private func lostWithLogarithm(_ old: Claim, _ new: Claim) -> [Root]? {
        guard let x = single(old), single(new) == x, (old.exprs + new.exprs).contains(where: \.hasLogarithm), let result = region(x).compare(old, new), !result.isCoarse else { return nil }
        let lost = result.missing.compactMap(\.root)
        return !lost.isEmpty && lost.count == result.missing.count && result.extra.isEmpty ? lost : nil
    }

    /// The side that stayed as it was, while the other one was rewritten: 0 in `5^{2x} = 5^{2x+2}` for `5^{2x} = 25^{x+1}`.
    private func keptSide(_ old: Chain, _ new: Chain) -> Int? {
        guard old.exprs.count == 2, new.exprs.count == 2 else { return nil }
        for i in 0..<2 where old.exprs[i] == new.exprs[i] {
            let names = old.exprs[i].variables
            if !old.exprs[1 - i].variables.isDisjoint(with: names), !new.exprs[1 - i].variables.isDisjoint(with: names) { return i }
        }
        return nil
    }

    /// `5^{2x} = 5^{2x+1}` for `5^{2x} = 25^{x+1}`: a multiple if everything stands on one side, but a slip in the power.
    private func hasOneNewSide(_ old: Chain, _ new: Chain) -> Bool {
        func isOpenPower(_ e: Expr) -> Bool { if case .power(_, let n) = e { return !n.variables.isEmpty } else { return false } }
        guard let i = keptSide(old, new) else { return false }
        let p = old.exprs[1 - i], q = new.exprs[1 - i]
        return p != q && p.contains(where: isOpenPower) && q.contains(where: isOpenPower) && Compare.values(p, q) == .different
    }

    /// `x = 0` for `\frac{x^{2}}{x} = 0`: there is no value at 0.
    private func withoutValue(_ old: Chain, _ new: Chain) -> Fit? {
        func isBelow(_ e: Expr) -> Bool { if case .quotient(_, let b) = e { return b.depends(on: new.solvedName ?? "") } else { return false } }
        guard let x = new.solvedName, old.solvedName == nil, old.exprs.contains(where: { $0.contains(where: isBelow) }), let value = new.exprs[1].rational, old.exprs.contains(where: { !$0.number([x: value.double]).isFinite }),
              case .point(let root)? = region(x).stretches(.chain(new))?.first else { return nil }
        return .wider([root])
    }

    private func plainFit(_ old: Claim, _ new: Claim) -> Fit {
        if old == new { return .same }
        if let a = old.chain, let b = new.chain, a.isEquation, b.relations.count == 1, b.relations[0].claimsEquality, let result = roundedFit(a, b) { return result }
        if let a = old.chain, let b = new.chain, a.isEquation, b.isEquation {
            if hasOneNewSide(a, b) { return .different }
            if Solver.isMultiple(a, b) { return lostWithLogarithm(old, new).map { .narrower($0) } ?? withoutValue(a, b) ?? .same }
            if isRoundedWhole(a, b) { return .same }
            let (l, r, m, s) = (a.left!.expr, a.right!.expr, b.left!.expr, b.right!.expr)
            if a.solvedName != nil && a.solvedName == b.solvedName || isWorkedOut(a, b), !(r.hasPlusMinus || s.hasPlusMinus) {
                let verdict = identity.compare(r, s, explains: false)
                return verdict == .equal ? .same : verdict == .unknown ? .unrelated : .different
            }
            // a^{2} = 74-70\cos 50^{\circ} and a^{2} = 74-44.995
            if l == m, r.hasDecimals || s.hasDecimals, identity.compare(r, s, explains: false).isEqual { return .same }
            // x = \frac{\pi}{6}+2\pi n
            if !names(old, new).isDisjoint(with: Cycles.counters), let result = cycleFit(old, new) { return result }
            if (l + r).variables.count > 1 || (m + s).variables.count > 1 {
                guard (l + r).variables.isSuperset(of: (m + s).variables), !(l + r).variables.isDisjoint(with: (m + s).variables) else { return .unrelated }
                if let (p, q) = withOneAngle(a, b), cycleFit(.chain(p), .chain(q)) == .same { return .same }
                let relation = solver.relate(a, b)
                if relation != .unknown, isAnotherPolynomial(a, b) { return .different }
                switch relation {
                case .equivalent: return .same
                case .narrower(_, let isNegativeOnly): return isNegativeOnly ? .positiveBranch : hasOtherFactor(b, than: a) ? .different : .narrower([])
                case .wider: return .wider([])
                case .different: return .different
                case .unknown: return .unrelated
                }
            }
        }
        let names = old.variables.union(new.variables)
        guard names.count == 1, let x = names.first ?? nil, !old.variables.isEmpty else {
            if !names.isDisjoint(with: Cycles.counters), let result = cycleFit(old, new) { return result }
            // y = \pm\sqrt{x}, or several equations at once
            return several(old, new)
        }
        // Values such as 2i are no real ones. z^{3} = 8e^{i\pi} after z^{3} = -8 has i only in the second line.
        if old.exprs.contains(where: \.isComplex) || !isSolved(new) && old.chain?.isEquation == true && new.chain?.isEquation == true && new.exprs.contains(where: \.isComplex), let overlap = solver.overlap(old, new, x) {
            return overlap == .same ? .same : overlap == .different || isSolved(new) ? .different : overlap == .wider ? .wider([]) : .narrower([])
        }
        // (2\sin x-1)(\sin x+1) = 0 after 2\sin^{2}x+3\sin x-2 = 0
        if let a = old.chain, let b = new.chain, a.isEquation, b.isEquation, isAnotherWave(a, b) { return .different }
        if let result = region(x).compare(old, new) {
            // v \approx 9 for 10.44 is too far off to say yes.
            if result.isCoarse, !result.isEqual || new.chain?.relations == [.approximately] { return .unrelated }
            let lost = result.missing.compactMap(\.root), extra = result.extra.compactMap(\.root)
            if let a = old.chain, let b = new.chain, a.isEquation, b.isEquation, b.solvedName == nil && !result.isRounded || result.isEqual && result.shared.isEmpty {
                // Without real solutions, any two equations have the same ones. The steps between them can still be wrong.
                let isNowhere = result.isEqual && result.shared.isEmpty
                if isNowhere, let i = keptSide(a, b), Compare.values(a.exprs[1 - i], b.exprs[1 - i]) == .different { return .different }
                if isNowhere, let isSame = solver.isSameContradiction(a, b, x) { return isSame ? .same : .different }
                if isNowhere, Solver.isUndone(a, b) { return .same }
                // (x-2)^{3} = 0 and x^{3}-8 = 0 have one real solution in common, but they are not the same.
                if let p = solver.polynomial(a, x), let q = solver.polynomial(b, x), p.count == q.count, p.count > 3, let l = p.last, let r = q.last, l != 0, r != 0, zip(p, q).contains(where: { abs($0 * r - $1 * l) > 1e-6 * max(abs($0 * r), abs($1 * l)) }) { return .different }
                switch solver.overlap(old, new, x) {
                case .different?: return .different
                case .narrower? where isNowhere: return .narrower([])
                case nil where isNowhere && !(solver.polynomial(a, x)?.count == 1 && solver.polynomial(b, x)?.count == 1): return .unrelated
                default: break
                }
            }
            if result.isEqual { return .same }
            let isMissingStretch = result.missing.count > lost.count, isExtraStretch = result.extra.count > extra.count
            if isMissingStretch || isExtraStretch {
                if !isExtraStretch, extra.isEmpty, !result.shared.isEmpty { return .narrower(lost) }
                return .different
            }
            if extra.isEmpty { return result.shared.isEmpty ? .different : .narrower(lost) }
            return lost.isEmpty ? .wider(extra) : .different
        }
        // Too many solutions to list, as with \sin x = 0: those of one period stand for all.
        return cycleFit(old, new) ?? .unrelated
    }

    /// `\cos(kL) = \pm 1` after `\sin(kL) = 0` with `x` for `kL`. `nil` if the letters of the angle stand anywhere else.
    private func withOneAngle(_ a: Chain, _ b: Chain) -> (Chain, Chain)? {
        var angles = Set<Expr>()
        for e in a.exprs + b.exprs { e.visit { if case .function(let name, let u) = $0, name.isTrigonometric { angles.insert(u) } } }
        guard angles.count == 1, let u = angles.first, u.variables.count > 1 else { return nil }
        func put(_ chain: Chain) -> Chain { chain.map { side in side.map { $0 == u ? .variable("x") : $0 } } }
        let (p, q) = (put(a), put(b))
        return p.variables == ["x"] && q.variables == ["x"] ? (p, q) : nil
    }

    /// `(x-a)^{2} = 0` after `x^{2}-a^{2} = 0`, or `(x-3)(y+1) = 0` after `xy+2x-3y-6 = 0`. They share solutions, but a step that loses one leaves a lower degree.
    private func isAnotherPolynomial(_ a: Chain, _ b: Chain) -> Bool {
        guard !(a.exprs + b.exprs).contains(where: { $0.hasPlusMinus || $0.hasDecimals }), let f = algebra.form(a.exprs[0] - a.exprs[1]), let g = algebra.form(b.exprs[0] - b.exprs[1]), f.isPolynomial, g.isPolynomial, f.atoms == g.atoms, f.atoms.allSatisfy({ f.top.degree(in: $0) == g.top.degree(in: $0) }) else { return false }
        return (try? algebra.divide(f, g))?.constant == nil
    }

    /// `a-ay+y = 1` after `a-a^{2}y+y = 1`: both hold for a = 1, but the first one is `(1-a)(1-y) = 0` and has y = 1 as well, which is new.
    private func hasOtherFactor(_ b: Chain, than a: Chain) -> Bool {
        guard b.solvedName == nil, !(a.exprs + b.exprs).contains(where: { $0.hasPlusMinus || $0.hasDecimals }), let f = algebra.form(a.exprs[0] - a.exprs[1]), let g = algebra.form(b.exprs[0] - b.exprs[1]), f.isPolynomial, g.isPolynomial, g.atoms.count > 1, g.atoms.isSubset(of: f.atoms), let rest = try? algebra.divide(f, g) else { return false }
        return !rest.isPolynomial
    }

    /// The same for a single sine, exponential or root instead of a letter.
    private func isAnotherWave(_ a: Chain, _ b: Chain) -> Bool {
        guard a.sides.count == 2, b.sides.count == 2, let f = algebra.form(a.exprs[0] - a.exprs[1]), f.atoms.count == 1, let atom = f.atoms.first, !algebra.isConstant(atom), algebra.atoms[atom].name == nil, f.top.degree(in: atom) > 1 else { return false }
        return isAnotherPolynomial(a, b)
    }

    // MARK: Taking the next step

    mutating func follow(_ claim: Claim, _ step: Step) -> Finding {
        partOfSolution(claim, step) ?? partsTogether(claim, step) ?? followWhole(claim, step)
    }

    /// The same without a look at `L_{1}` and `L_{2}`
    mutating func followWhole(_ claim: Claim, _ step: Step) -> Finding {
        let raw = listed(claim.withoutName(state.claim?.written), step), new = raw.isEmptySet ? .noSolution : raw
        let old = state.claim, open = state.trail.leftOut, result = bounded(new, step) ?? sifted(new, followed(new, step))
        // x = b two lines below (x-a)(x-b) = 0
        if let open, open.line < line, fit(open.written, new) == .same {
            cleared.insert(open.line)
            if result.rank != 1 { return .correct() }
        }
        if result.rank == 1, let old, new == .noSolution || isSolved(new) { takeBack(old, before: new) }
        if result.rank == 1, let old, shortened(new, below: old.written) > .no { return .silent }
        return result
    }

    /// `x = 10` or `x < 10` below `2x = 20.8`
    private func shortened(_ new: Claim, below old: Claim) -> Shortened {
        guard let x = single(new), single(old) == x, new.isAnswer || isSolved(new), new.exprs.allSatisfy({ $0 == .variable(x) || WrittenNumber($0.withSign(1)) != nil }) else { return .no }
        // n \leq 3 for n^{2} < 10 counts something.
        let isCount = new.isBound && (Cycles.counters.contains(x) || state.limits.contains { if case .member = $0 { return $0.variables.contains(x) } else { return false } })
        return isCount ? .no : region(x).compare(old, new)?.shortened ?? .no
    }

    /// `\frac{5}{\omega\sqrt{\omega^{2}+1}}` for `\left|\frac{5}{i\omega(i\omega+1)}\right|`, where frequencies are positive
    private func withLengths(_ claim: Claim) -> Claim {
        guard claim.exprs.contains(where: { $0.isComplex && $0.contains { if case .function(.abs, let u) = $0 { return u.isComplex } else { return false } } }) else { return claim }
        let diagnosis = ComplexDiagnosis(algebra: algebra, budget: budget)
        func length(_ e: Expr) -> Expr? {
            switch e {
            case .negative(let a): return length(a)
            case .product(let all):
                let parts = all.compactMap(length)
                return parts.count == all.count ? .times(parts) : nil
            case .quotient(let a, let b): return length(a).flatMap { a in length(b).map { .quotient(a, $0) } }
            case .power(let a, let n) where n.int != nil: return length(a).map { .power($0, n) }
            default:
                guard let (re, im) = diagnosis.split(e) else { return nil }
                func size(_ e: Expr) -> Expr { e.rational != nil || e.name?.hasPrefix("\\omega") == true ? e.unsigned.1 : .function(.abs, e) }
                return im.isZero ? size(re) : re.isZero ? size(im) : .sqrt(.total([re ^ 2, im ^ 2]))
            }
        }
        return claim.map { e in
            e.map { node -> Expr in if case .function(.abs, let u) = node, u.isComplex, u.variables.allSatisfy({ $0.hasPrefix("\\omega") || ["t", "R", "L", "C", "K", "k", "T"].contains($0) }), let result = length(u) { return result } else { return node } }
        }
    }

    mutating func followed(_ new: Claim, _ step: Step) -> Finding {
        if let current = state.claim, case let old = withLengths(current.written), old != current.written {
            state.claim = Strand(written: old, truth: current.truth.map(withLengths), fault: current.fault, line: current.line)
            if state.origin == current.written { state.origin = old }
        }
        let new = withLengths(new)
        readDegrees(new)
        if let finding = lostDegrees(new, step) { return finding }
        guard let current = state.claim else {
            if let result = notOnly(new, step) ?? beyondIdentity(new) { return result }
            begin(new)
            return .silent
        }
        defer { keep(new) }
        if let result = nextWhole(new, current) ?? misrounded(new, current) ?? movedPercent(new, current) { return result }
        if let result = solvesOpen(new, current, step) { return result }
        if restarts(new, step) { return .silent }
        if let result = putBack(new, current, step) { return result }
        join(current)
        if let result = nextCase(new, current, step) { return result }
        if let finding = followPlainAngles(new, step) { return finding }
        if state.hasMatrixLetters, (current.written.variables.union(new.variables)).contains(where: { Expr.variable($0).isMatrixLike }) { return fresh(new, current) }
        if current.written.exprs.contains(where: \.hasOpenPart) || new.exprs.contains(where: \.hasOpenPart) { return open(new, current, step) }
        if let result = beside(new, current, step) { return result }
        if isIdentity(new) {
            see(new)
            // x-x = 0 says nothing about x^{2}-x = 0.
            return isEmptyIdentity(new) && !isIdentity(current.written) ? .silent : .correct()
        }
        if let chain = new.chain, chain.isEquation, isPythagoras(chain) { return .correct() }
        // \frac{1}{2} \leq \frac{2}{3}: just true, unless everything has come down to it.
        if new.variables.isEmpty, let chain = new.chain, chain.sides.count == chain.exprs.count, chain.relations.contains(where: \.isInequality), !current.written.variables.isEmpty, region("x").compare(new, .allReals)?.isEqual == true,
           single(current.written).map({ region($0).compare(current.written, .allReals)?.isEqual != true }) ?? true { return .correct() }
        if hasRoundedFactor(new, current.written) || isTooCoarse(new, current.written) { return fresh(new, current) }
        if current.written.variables.count > 1, let result = lettered(new, current) { return result }
        if isTrivial(new) { return .silent }
        if isTrivial(current.written) || isIdentity(current.written) { return fresh(new, current) }
        // w = \infty
        if new.chain?.solvedName != nil, new.chain?.right?.expr.isInfinite == true { return .silent }
        let names = current.written.variables.union(new.variables), isBound = new.contains { (r: Relation) in r.isInequality }
        if names.count > 1, (current.written.exprs + new.exprs).contains(where: \.isComplex) {
            // x = \pm i for u = -1 with u = x^{2}
            if case let seen = linked(current, new), seen.written.variables == new.variables, let result = complex(new, seen) { return result }
            return complexStep(new, current)
        }
        // "No real solution", and then the complex ones
        if current.written == .noSolution, isSolved(new), new.exprs.contains(where: \.isComplex), let x = single(new), let problem = problem(x), let result = complex(new, Strand(written: problem, line: line)) { return result }
        if isExample(new, of: current.written) { return .silent }
        // With several letters, a term may have been dropped.
        if isBound, names.count > 1, current.written.chain?.isEquation == true { return new.isAnswer ? .silent : fresh(new, current) }
        // |a| = 5 \Rightarrow a^{5} = e is about a group.
        if case .power(let a, _)? = new.chain?.left?.expr, a.name != nil, new.chain?.right?.expr == .e, case .function(.abs, _)? = current.written.chain?.left?.expr { return .silent }
        // 10x = 3.\overline{3} below x = 0.\overline{3}
        if let start = current.written.chain, let x = start.solvedName, let value = start.right?.expr, isRepeating(value), let chain = new.chain, chain.isEquation, chain.solvedName == nil, single(new) == x, let l = chain.left?.expr, let r = chain.right?.expr {
            let (p, q) = (l.replacing(x, with: value), r.replacing(x, with: value)), verdict = identity.compare(p, q)
            if verdict.isEqual { return accept(new, current) }
            if case .different(let diagnosis?) = verdict {
                fail(new, current)
                return .wrong(diagnosis.mistake, correction: r.variables.isEmpty ? Chain([chain.left, Side(tidy(p))], [.equal]).latex : nil)
            }
        }
        // l = 1 \Rightarrow l(l+1) = 2: true for the value, so it follows.
        if names.count == 1, !isSolved(new), step.isDerived || isBound && !state.bounds.hasParts, let x = names.first, isSolved(current.written), current.written != .noSolution {
            // x = 1 \Rightarrow (x-1)(x^{2}+5x+6) = 0 takes the equation above apart.
            if !isBound, state.trail.claims.count > 1, let result = takenOut(new) ?? turn(new, isNext: true) { return result }
            if let result = region(x).compare(current.written, new), !result.isCoarse, result.missing.isEmpty, step.isDerived || result.shared.allSatisfy({ $0.root != nil }) { return .correct(follows: current.fault) }
            if isBound, !step.isDerived { return fresh(new, current) }
        }
        // A bound says little about an equation that comes later.
        if !isBound, current.written.contains(where: { (r: Relation) in r.isInequality }), new.chain?.isEquation == true { return fresh(new, current) }
        // |z-i| < |z+i| is about the plane.
        if names.isSubset(of: ["z", "w"]), new.hasDistance, isBound || step.isDerived || !current.written.hasDistance || current.written.isBound { return fresh(new, current) }
        // After an answer comes another case or the next problem.
        if isSolved(current.written) || state.trail.isAnswered, !isSolved(new), !step.isDerived, new.variables == current.written.variables || current.written == .noSolution, new.chains.contains(where: \.isEquation) {
            if let result = ruledOut(by: new) ?? takenOut(new) ?? turn(new, isNext: true) ?? mislinked(new, current) ?? takenApart(new, current) ?? otherComplexRoot(new) { return result }
            return anotherAngle(new, current) ?? formal(new, current) ?? factorSlip(new) ?? caseSlip(new, current) ?? new.chain.flatMap(settled) ?? fresh(new, current)
        }
        if isBound, !step.isDerived, let old = current.written.chain, old.isEquation { return unequal(new, old, current) }
        if let result = summary(new, current, step) ?? related(new, current, step) { return result }
        let above = waveAbove(new, current) ?? linked(rounded(current, for: new), new), finding = lowering(new, current, next(new, above, step))
        guard above.written != current.written, case .wrong(var mistake, let correction, let fault) = finding, let u = single(new), let g = link(u) else { return finding }
        // The line above is not written with u.
        mistake.hint = mistake.hint.replacingOccurrences(of: "The line above has", with: "With $\(u)=\(g.latex)$ the line above has")
        return .wrong(mistake, correction: correction, follows: fault)
    }

    /// An inequality below an equation: `x^{2}-4 < 0` is the next question, `2x < 4` for `2x+1 = 5` has the wrong sign.
    private mutating func unequal(_ new: Claim, _ old: Chain, _ current: Strand<Claim>) -> Finding {
        guard let chain = new.chain, chain.exprs.count == 2, chain.sides.count == 2, chain.exprs != old.exprs, case let right = Chain(chain.sides, [.equal]), fit(current.written, .chain(right)) == .same else { return fresh(new, current) }
        fail(new, current)
        return .wrong(Mistake(.inequalityFlip, "The line above is an equation, so the sign stays $=$."), correction: right.latex, follows: current.fault)
    }

    /// Compares a line with the one that it should come from.
    mutating func next(_ new: Claim, _ current: Strand<Claim>, _ step: Step) -> Finding {
        var finding = Finding.silent, isDecided = true
        let fit = caseFit(current.written, new)
        // n = 4 for 4.1 may count something.
        if fit == .same, shortened(new, below: current.written) == .yes, !new.variables.isSubset(of: Cycles.counters) { return elsewhere(new, current, step, isDifferent: false) }
        switch fit {
        case .same:
            // x-2+1 = 0 for x^{2}-2x+1 = 0
            if let x = single(new), single(current.written) == x, let result = changedTermwise(new, current, step, x, isSame: true) { return result }
            finding = accept(new, current)
            if case .correct(nil, let follows) = finding, let other = zeroFactor(new, current) {
                state.trail.leftOut = Strand(written: other.claim, line: line)
                finding = .correct(note: other.note, follows: follows)
            }
        case .positiveBranch:
            if let mistake = otherProduct(new, current) {
                fail(new, current)
                return .wrong(mistake, correction: nil, follows: current.fault)
            }
            finding = accept(new, current)
            if case .correct(nil, let follows) = finding {
                let other = negativeSolution(new, current)
                state.trail.leftOut = other.claim.map { Strand(written: $0, line: line) }
                finding = .correct(note: other.note, follows: follows)
            }
        case .narrower(let lost): finding = (isSolved(new) ? nil : expansion(new, current) ?? kernelSlip(new, current)) ?? narrower(new, current, lost, step)
        // x = n\pi for \cos x = 1
        case .wider(let extra): finding = beyondEmpty(new, current) ?? (extra.isEmpty && !new.variables.isDisjoint(with: Cycles.counters) ? wrongTurns(new, current) : nil) ?? kernelSlip(new, current) ?? wider(new, current, extra, step)
        case .different, .unrelated: isDecided = false
        }
        if isDecided { return finding }
        return elsewhere(new, current, step, isDifferent: fit == .different)
    }

    /// `x = \pm 4` below `u = 16` and `u = -9` with `u = x^{2}`: the last value brings nothing, so this belongs to the one before.
    private mutating func beyondEmpty(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard let x = single(new), single(current.written) == x, region(x).compare(current.written, .noSolution)?.isEqual == true else { return nil }
        return turn(new)
    }

    /// `(x-a)(x-a) = 0` below `x^{2}-a^{2} = 0`: no factor was left out, so the products have to be the same.
    private func otherProduct(_ new: Claim, _ current: Strand<Claim>) -> Mistake? {
        guard let a = current.written.chain, let b = new.chain, a.isEquation, b.isEquation, a.exprs.count == 2, b.exprs.count == 2, b.exprs[1].isZero, a.exprs[1].isZero, b.exprs[0].contains(where: { $0.terms.count > 1 }), let p = algebra.form(a.exprs[0]), let q = algebra.form(b.exprs[0]), p.isPolynomial, q.isPolynomial else { return nil }
        func degree(_ f: Fraction) -> Int { f.top.terms.keys.map { $0.powers.reduce(0) { $0 + $1.power } }.max() ?? 0 }
        guard degree(p) == degree(q), let ratio = algebra.form(.quotient(algebra.expr(p), algebra.expr(q))), ratio.constant == nil else { return nil }
        return Mistake(.factoring, "Multiply out to check: \(b.exprs[0].inline) is \(algebra.expr(q).inline).", weight: 6)
    }

    /// Statements with functions that have no formula, such as `y' = 2y`: they can be rewritten, not solved.
    private mutating func open(_ new: Claim, _ current: Strand<Claim>, _ step: Step) -> Finding {
        if let result = integratedOnce(new, current) ?? values(new, current, step) { return result }
        var (a, b) = (current.written.map(\.lettered), new.map(\.lettered)), fit = fit(a, b)
        // \frac{dP}{dT} = \frac{S}{V} with S = 109 and V = 0.0306, \omega' = \gamma\omega(1-\beta\cos\theta) with \theta = \pi
        if fit == .different || fit == .unrelated {
            let known = state.found.merging(state.scope.values.filter(\.value.variables.isEmpty)) { $1 }.filter { a.variables.contains($0.key) && !b.variables.contains($0.key) }
            if !known.isEmpty { (a, fit) = (a.map { $0.replacing(known) }, self.fit(a.map { $0.replacing(known) }, b)) }
        }
        switch fit {
        case .same, .positiveBranch, .narrower, .wider:
            advance(new, current)
            return .correct(follows: current.fault)
        case .unrelated: return fresh(new, current)
        case .different:
            // T' = 0 below \frac{d}{dr}(r^{2}T') = 0 has another reason than the terms that are gone.
            guard a.chain?.solvedName == nil, b.variables.isSubset(of: a.variables), !current.written.exprs.contains(where: { $0.contains(where: \.hidesOpenPart) }), let found = explain(a, b), found.mistake.weight >= 5 else { return fresh(new, current) }
            fail(new, current)
            return .wrong(found.mistake, correction: found.latex, follows: current.fault)
        }
    }

    /// An inequality that holds wherever it makes sense, such as `\ln x \leq x-1`, leads nowhere.
    func isTrivial(_ claim: Claim) -> Bool {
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

    func isIdentity(_ claim: Claim) -> Bool {
        guard let chain = claim.chain, chain.isEquation else { return false }
        return chain.exprs[0] == chain.exprs[1] || algebra.form(chain.exprs[0] - chain.exprs[1])?.isZero == true
    }

    /// `\sin^{2}x+\cos^{2}x = 1`, quoted to go on with
    private func isPythagoras(_ chain: Chain) -> Bool {
        guard chain.variables.count == 1, chain.exprs.contains(where: { $0.contains { if case .power(.function(let f, _), 2) = $0 { return f.isTrigonometric } else { return false } } }) else { return false }
        return Compare.values(chain.exprs[0], chain.exprs[1]) == .equal
    }

    /// `x = x` and `x-x = 0`
    func isEmptyIdentity(_ claim: Claim) -> Bool {
        guard let chain = claim.chain else { return false }
        return chain.exprs[0] == chain.exprs[1] || chain.exprs.contains(where: \.isZero) && chain.exprs.contains { side in side.terms.count == 2 && side.terms[0].unsigned.1 == side.terms[1].unsigned.1 }
    }

    /// `2x+2 = 2x+3` below `2(x+1) = 2x+2`, which is true for every value.
    private mutating func beyondIdentity(_ new: Claim) -> Finding? {
        guard let b = new.chain, let x = single(new), b.isEquation, let found = changedSide(b), solver.solve(b.exprs[0], b.exprs[1], for: x).roots.isEmpty else { return nil }
        begin(new)
        return .wrong(found.mistake, correction: found.latex)
    }

    /// `2x+2 = 2x+3` below `2(x+1) = 2x+2`: one side is still the same, the other one changed.
    func changedSide(_ new: Chain) -> EquationDiagnosis.Found? {
        guard let old = state.bounds.identity?.written, let a = old.chain, let x = single(old), new.variables == [x], a.isEquation, new.isEquation else { return nil }
        for k in [1, 0] where identity.compare(a.exprs[1 - k], new.exprs[1 - k], explains: false).isEqual {
            guard case .different(let found?) = identity.compare(a.exprs[k], new.exprs[k]) else { continue }
            let right = shape.repaired(a.exprs[k], new.exprs[k])?.expr ?? found.right ?? a.exprs[k]
            return .init(mistake: found.mistake, right: Chain(k == 0 ? right : new.exprs[0], .equal, k == 1 ? right : new.exprs[1]))
        }
        return nil
    }

    /// `m = 3x^{2}-12` for `m = \frac{dy}{dx}` with a known y
    private func differentiated(_ fact: Chain) -> Chain {
        guard fact.isEquation, fact.solvedName != nil, let right = fact.right?.expr, right.usesCalculus, !right.hasIntegral, case let value = worked(right), !value.usesCalculus else { return fact }
        return Chain(fact.exprs[0], .equal, value)
    }

    mutating func begin(_ new: Claim) {
        // x = \pm 4 belongs to x^{2} = 16 only once: below the next equation it is a new claim.
        let isAnswered = state.claim.map { last in last.written.isAnswer && state.origin.map { $0 != last.written && single($0) != nil && fit($0, last.written) == .same } == true } == true
        state.bounds = state.claim == nil ? state.bounds : state.bounds.renewed(given: state.claim.flatMap { $0.written == state.origin && $0.written.isBound && $0.written.isAnswer ? $0.written : nil }, after: isAnswered ? nil : state.origin)
        if let chain = new.chain, chain.solvedName != nil, let body = chain.right?.expr, body.variables.count == 1 { state.bounds.formula = body }
        // x_{1} = 2 may be given in front of the equation, or next to it.
        let isGiven = state.origin != nil && state.claim?.written == state.origin && state.origin?.chain?.solvedName?.contains("_{") == true, given = isGiven ? state.trail.values : [:]
        // x = \frac{\pi}{2} was written as x_{1} = \frac{\pi}{2}.
        let own = new.chain?.solvedName.map { x in state.trail.values.filter { $0.key.hasPrefix(x + "_{") && $0.value == new.chain?.right?.expr } } ?? [:]
        state.claim = Strand(written: new, line: line)
        state.origin = new
        if single(new) != nil, new.chain?.relations.allSatisfy(\.isInequality) == true { state.limits.append(new) }
        state.known = new.facts.filter(\.isEquation).map(differentiated)
        state.worked = []
        state.found = [:]
        state.given = plainValues(new)
        (state.hasLeftClaim, state.solved, state.trails) = (false, 0, [:])
        state.trail = Trail(new, line: line, values: given.merging(own) { $1 }.merging(numberedValues(new)) { $1 })
        if let x = single(new) { state.bounds.restrictions += conditions.filter { single($0) == x } }
        note(solution: new)
    }

    mutating func advance(_ new: Claim, _ current: Strand<Claim>) {
        remember(new, after: current.written)
        if current.written.exprs.contains(where: \.hasPlusMinus), !new.exprs.contains(where: \.hasPlusMinus) { state.branches = current.written }
        stand(Strand(written: new, truth: current.truth, fault: current.fault, line: line))
        note(solution: new)
    }

    /// Goes on from here.
    mutating func stand(_ strand: Strand<Claim>) {
        state.claim = strand
        state.trail.note(strand)
    }

    /// Remembers values such as `x = 3`.
    mutating func note(solution: Claim) {
        guard !{ if case .any = solution { return true } else { return false } }() else { return }
        for chain in solution.chains { if let name = chain.solvedName, let value = chain.right?.expr, value.variables.isEmpty, !value.hasPlusMinus { state.found[name] = value } }
        if isSolved(solution) { state.solved = state.known.count }
    }

    func isSolved(_ claim: Claim) -> Bool {
        switch claim {
        case .chain(let chain): return chain.solvedName != nil && chain.right?.expr.variables.isEmpty == true || chain.relations.allSatisfy(\.isInequality) && chain.exprs.allSatisfy { $0.name != nil || $0.variables.isEmpty }
        case .any(let all), .all(let all): return all.allSatisfy(isSolved)
        case .member, .solutionSet, .noSolution, .allReals: return true
        case .undefined: return false
        }
    }

    mutating func accept(_ new: Claim, _ current: Strand<Claim>) -> Finding {
        // A solution that fits the line above but not the start: it came in on the way.
        if current.fault == nil, let result = extraneous(new, current) { return result }
        if current.fault == nil, let x = single(new), let result = outOfBounds(new, current, x) ?? anglesLeft(new, current, x) { return result }
        advance(new, current)
        settle(new)
        return .correct(note: single(new).flatMap { boundNote(new, $0) } ?? remark(new, after: current.written), follows: current.fault)
    }

    /// An answer with values that do not solve the problem: they came in by squaring, or by multiplying with something that is zero there.
    private mutating func extraneous(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard isSolved(new), let x = single(new) ?? (new.variables.isEmpty ? single(current.written) : nil), let problem = problem(x), problem != current.written,
              // (1-e^{\pi i})x = 4 has a value only among the complex numbers.
              !problem.exprs.contains(where: \.isComplex), let result = region(x).compare(problem, new), !result.isCoarse else { return nil }
        let extra = result.extra.compactMap(\.root)
        guard !extra.isEmpty, extra.count == result.extra.count else { return nil }
        // h = 31.25 from 0.625 = \frac{h}{50}, where 0.625 stood for \tan 32^{\circ}
        let roots = result.missing.compactMap(\.root)
        if !algebra.rough.isEmpty, extra.allSatisfy({ value in roots.contains { abs($0.value - value.value) <= 0.02 * abs($0.value) } }) { return nil }
        advance(new, current)
        // The same values as in the line above, which has the remark already
        if isSolved(current.written), let before = state.pending.last(where: { $0.isExtra && $0.x == x && $0.line == current.line }) {
            // x = -2 below x = 3, x = -2: the wrong one was kept.
            guard result.shared.isEmpty, let good = roots.first(where: { isWanted($0.value, x, seen: []) && includes(current.written, x, $0.value) }) else { return .correct(follows: before.line) }
            cleared.insert(before.line)
            state.pending.removeAll { $0 == before }
            return .wrong(Mistake(.extraneousSolution, "\(reason(extra[0], x, problem)) \(text(x, [good], like: new)) does."), correction: solutions(problem, x))
        }
        let hint = extra.map { reason($0, x, problem) }.joined(separator: " ")
        // In a case of its own a value is found first and tried afterwards.
        if state.trail.isFormal || state.trail.only != nil { return .correct(note: hint) }
        blame(extra, x, problem)
        // x = \pm 3 for x^{2} = 1 has nothing right to keep, so x = \pm 1 further down does not mend it.
        if result.shared.isEmpty, !roots.isEmpty {
            if !isSolved(current.written) || current.written.exprs.contains(where: \.hasPlusMinus), extra.allSatisfy({ includes(current.written, x, $0.value) }) { state.pending[state.pending.count - 1].isAlone = true } else { state.pending.removeLast() }
        }
        return .wrong(Mistake(.extraneousSolution, hint), correction: solutions(problem, x))
    }

    /// This line gets the remark about values that do not solve the problem, and no longer the step where they came in.
    private mutating func blame(_ extra: [Root], _ x: String, _ parent: Claim) {
        for i in state.pending.indices.reversed() where state.pending[i].isExtra && state.pending[i].x == x && state.pending[i].values.allSatisfy({ value in extra.contains { abs($0.value - value) <= 1e-7 * max(1, abs(value)) } }) {
            cleared.insert(state.pending.remove(at: i).line)
        }
        state.pending.append(.init(line: line, x: x, values: extra.map(\.value), isExtra: true, parent: parent))
    }

    /// `x = 2` and `x = 3`, with decimals where the student has them.
    func text(_ x: String, _ roots: [Root], like new: Claim? = nil) -> String {
        let all = roots.map { root in
            let value = shown(root, like: new)
            return "$\(Printer.join(x + (value.isExact ? "=" : Relation.approximately.rawValue + " "), value.text))$"
        }
        return all.count > 2 ? all.dropLast().joined(separator: ", ") + " and " + all[all.count - 1] : all.joined(separator: " and ")
    }

    private mutating func narrower(_ new: Claim, _ current: Strand<Claim>, _ lost: [Root], _ step: Step) -> Finding {
        let unknown = single(new) ?? (new.variables.isEmpty ? single(current.written) : angle(current.written, new))
        if let x = unknown {
            // Equal to the first line: an extra solution was thrown out. Or only the extra one was kept.
            let isWhole = problem(x).map { $0 != current.written && caseFit($0, new) == .same } ?? false
            if !isWhole, current.fault == nil, let result = extraneous(new, current) ?? outOfBounds(new, current, x) { return result }
            if isWhole {
                advance(new, current)
                settle(new)
                return .correct(follows: current.fault)
            }
        }
        // Whole numbers with some property: which of them are meant is not said.
        let isCounted = current.written.contains { (e: Expr) in if case .list(let name, _) = e { return name != .mixed && name != .ratio } else if case .function(let name, _) = e { return name == .floor || name == .ceil || name == .factorial } else { return false } }
        if isCounted || rejects(lost, new, step) {
            advance(new, current)
            settle(new)
            return isCounted ? .silent : .correct(follows: current.fault)
        }
        // x = 4, 3x = -6 \to x = -2: the other value stands there already.
        if case .any(let all) = current.written, !lost.isEmpty, !all.allSatisfy(isSolved), let x = unknown, lost.allSatisfy({ root in all.contains { isSolved($0) && includes($0, x, root.value) } }) {
            advance(new, current)
            settle(new)
            return .correct(follows: current.fault)
        }
        guard let x = unknown, !lost.isEmpty || current.written.variables.subtracting(Cycles.counters).count < 2 else {
            advance(new, current)
            settle(new)
            if lost.isEmpty, let missing = twoBranches(new) { return .incomplete(missing) }
            guard lost.isEmpty, let other = otherSolution(new, current) ?? zeroFactor(new, current) else { return .correct(follows: current.fault) }
            state.trail.leftOut = Strand(written: other.claim, line: line)
            return .correct(note: other.note, follows: current.fault)
        }
        if lost.isEmpty, let result = oneComplexRoot(new, current, x) { return result }
        let isBranch = current.written.chain?.exprs.contains(where: \.hasPlusMinus) == true && isFactor(new, of: current.written)
        if !isBranch, new.variables == [x], let old = current.written.chain, let chain = new.chain, old.isEquation, chain.isEquation, !isDivided(old, chain) || !isSolved(new) && !isDividedCleanly(old, chain) && explain(current.written, new)?.mistake.weight ?? 0 >= 5 { return elsewhere(new, current, step, isDifferent: true) }
        if !isBranch, new.variables == [x], let result = changedTermwise(new, current, step, x) { return result }
        // N = 8 was given.
        if let chain = new.chain, chain.left?.expr.name == x, chain.relations[0] == .equal, let known = state.scope.values[x], known == chain.sides[1]?.expr { return .correct(follows: current.fault) }
        // A solution set has to hold everything, also what was written down before.
        var isSet = false
        if case .member = new { isSet = true }
        let before = state, solves = lost.filter { isSet ? isWanted($0.value, x, seen: []) : isWanted($0.value, x) && !(isNumbered(new, x) && isNumbered($0.value, x)) }
        advance(new, current)
        settle(new)
        // What got lost was wrong anyway, or stands somewhere else on the page.
        if solves.isEmpty, !lost.isEmpty { return .correct(follows: current.fault) }
        state.pending.append(.init(line: line, x: x, values: solves.map(\.value), parent: current.written, parts: [new]))
        if lost.isEmpty {
            if let result = lostTurns(new, current, x) { return result }
            if isFactor(new, of: current.written) {
                state.pending.removeLast()
                return .correct(follows: current.fault)
            }
            if let result = lostComplex(new, current, x) { return result }
            guard current.written.contains(where: { (r: Relation) in r.isInequality }) else {
                state = before
                return .silent
            }
        }
        // |C|^{2} = 1/4\pi: the sign is free.
        if current.written.contains(where: { (e: Expr) in if case .function(.abs, let u) = e { return u.depends(on: x) } else { return false } }), current.written.contains(where: { (e: Expr) in if case .power(.function(.abs, _), _) = e { return true } else { return false } }) {
            state.pending.removeLast()
            return .correct(note: "The sign can be chosen freely: \(text(x, solves, like: new)) also works.", follows: current.fault)
        }
        let isOpposite = isSolved(new) && solves.count == 1 && includes(new, x, -solves[0].value) && solves[0].value != 0
        // Both were written down before; one of them is what the question asks for.
        if !isSet, isSolved(current.written), isSolved(new), current.written.chains.count > 1 || current.written.chain?.exprs.contains(where: \.hasPlusMinus) != false {
            return .correct(note: isNumbered(new, x) ? nil : "\(text(x, solves, like: new)) \(solves.count == 1 ? "solves" : "solve") it as well. Leave it out only if the question says so.", follows: current.fault)
        }
        if let note = positiveNote(x, solves, new) {
            state.pending.removeLast()
            // Everybody knows that \sigma is not negative.
            let isSpread = x.hasPrefix("\\sigma") || x.hasPrefix("s") && state.scope.values.keys.contains { $0.contains("bar{x}") || $0.contains("overline{x}") }
            return .correct(note: isSpread ? nil : note, follows: current.fault)
        }
        let hint = text(x, solves, like: new) + (solves.count == 1 ? " also works." : " also work.")
        let divisor = isSolved(new) ? nil : divisor(from: current.written, to: new, x) ?? (solves.contains { abs($0.value) < 1e-9 } ? .variable(x) : nil)
        let reason = withoutLogarithm(solves, x, new) ?? divisor.map { " \(solves.count == 1 ? "It" : "They") got lost when you divided by \($0.inline)." } ?? ""
        return .incomplete(Mistake(isOpposite ? .missingPlusMinus : .lostSolution, hint + reason), correction: solutions(current.written, x, like: new))
    }

    /// `2\ln x` has no value for the negative solution of `\ln x^{2} = 4`.
    private func withoutLogarithm(_ lost: [Root], _ x: String, _ new: Claim) -> String? {
        var result: String?
        _ = new.contains { (e: Expr) in
            guard result == nil, let (u, base) = LogarithmDiagnosis.parts(e), lost.contains(where: { region(x).value(u, at: $0.value) < 0 }) else { return false }
            result = " It got lost because \(e.inline) has no value there. With bars, as in \(LogarithmDiagnosis.log(.function(.abs, u), base).inline), it stays."
            return true
        }
        return result
    }

    /// `x-1 = \pm 4` from `\sqrt{x-1} = 2`
    private mutating func needlessSign(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard let chain = new.chain, chain.isEquation, chain.exprs[1].hasPlusMinus, !chain.exprs[0].hasPlusMinus, !current.written.exprs.contains(where: \.hasPlusMinus), case let plain = Chain(chain.exprs[0], .equal, tidy(chain.exprs[1].withSign(1))), fit(current.written, .chain(plain)) == .same else { return nil }
        fail(new, current)
        return .wrong(Mistake(.extraneousSolution, "There is no $\\pm$ here. It only comes from taking the root of a square.", weight: 6), correction: plain.latex, follows: current.fault)
    }

    /// `L = \{1, 4\}` below `x_{1} = 1` and `x_{2} = 4` is about the problem, not only about the last line.
    private mutating func summary(_ new: Claim, _ current: Strand<Claim>, _ step: Step) -> Finding? {
        // x = 3, x = -4 below x = 3, x = -2
        var isList = false
        if case .any(let all) = new, all.count > 1, case .any = current.written, current.fault == nil, !step.isDerived, state.trail.links.isEmpty { isList = true }
        if case .member(_, .finite, false) = new {} else if !isList { return nil }
        guard let x = single(new), !isList || isSolved(new), isSolved(current.written), state.trail.claims.allSatisfy({ $0.fault == nil }), let problem = problem(x), problem.chain?.isEquation == true, let result = region(x).compare(problem, new), !result.isCoarse else { return nil }
        switch fit(current.written, new) {
        case .same, .narrower: return nil
        default: break
        }
        let lost = result.missing.compactMap(\.root).filter { !breaksBound($0.value, x) }, old = Strand(written: problem, line: state.trail.claims[0].line)
        guard let extra = result.extra.lazyCompactMap(\.root).first else {
            if isList { return nil }
            // A length of 5, not of -8
            let isKnown = lost.allSatisfy { root in state.trail.claims.contains { isSolved($0.written) && single($0.written) == x && includes($0.written, x, root.value) } }
            guard isKnown, (lost.map(\.value).max() ?? 0) < 0, result.shared.compactMap(\.root).allSatisfy({ $0.value > 0 }) else { return lost.isEmpty ? nil : narrower(new, old, lost, step) }
            advance(new, old)
            return .correct(note: "\(text(x, lost, like: new)) \(lost.count == 1 ? "solves" : "solve") it as well. Leave it out only if the question says so.")
        }
        if isList, result.shared.isEmpty { return nil }
        fail(new, old)
        return .wrong(Mistake(.extraneousSolution, reason(extra, x, problem)), correction: solutions(problem, x))
    }

    /// Whether the lost solutions break a bound that was given, as in `x = 2 > 0`.
    private func rejects(_ lost: [Root], _ new: Claim, _ step: Step) -> Bool {
        guard !lost.isEmpty, let x = single(new) else { return false }
        var bounds = (state.limits + state.bounds.restrictions + step.conditions).filter { single($0) == x }
        if let chain = new.chain, chain.sides.count == 3, chain.left?.expr.name == x, chain.relations[0] == .equal, chain.relations[1].isInequality, let bound = chain.sides[2] { bounds.append(.chain(Chain(.variable(x), chain.relations[1], bound.expr))) }
        // The entries of a Cholesky factor are positive.
        if state.scope.values.values.contains(where: \.hasMatrix), x.contains("_{"), lost.allSatisfy({ $0.value < 0 }) { return true }
        return lost.allSatisfy { root in bounds.contains { !includes($0, x, root.value) } }
    }

    /// `y = \sqrt{a}` for `y^{2} = a`
    private func twoBranches(_ new: Claim) -> Mistake? {
        guard let chain = new.chain, let name = chain.solvedName, let (isNegative, size) = chain.right?.expr.unsigned, case .root = size else { return nil }
        return Mistake(.missingPlusMinus, "The \(isNegative ? "positive" : "negative") root solves it as well: $\(name)=\\pm \(size.latex)$.")
    }

    private mutating func wider(_ new: Claim, _ current: Strand<Claim>, _ extra: [Root], _ step: Step) -> Finding {
        if !isSolved(new), let result = needlessSign(new, current) { return result }
        let extra = single(new).map { x in extra.filter { !breaksBound($0.value, x) || isSolved(new) } } ?? extra
        guard let x = single(new), !extra.isEmpty, !(isPositive(x) && !isSolved(new) && extra.allSatisfy { $0.value < 0 }) else {
            // With several letters nothing more can be told than that it follows.
            advance(new, current)
            return .correct(follows: current.fault)
        }
        if let result = imaginarySlip(new, current) { return result }
        if let mistake = impossible(current.written, new, x) {
            fail(new, current)
            return .wrong(mistake, correction: "\\text{no solution}", follows: current.fault)
        }
        // x^{2} = 4 for x|x| = 4 is no case, but a rule that does not hold for all numbers.
        let hidesBars = current.written.exprs.flatMap(\.terms).contains { term in term.factors.filter { $0.depends(on: x) }.count > 1 && !term.turns(on: x).isEmpty }
        if !hidesBars, let result = formal(new, current) ?? caseSlip(new, current) { return result }
        if isSolved(new) {
            if let truth = current.truth, fit(truth, new) == .same { return recover(new) }
            if let result = turn(new) ?? anglesLeft(new, current, x) ?? estimated(new) { return result }
            // x = 2, x = 3 after x-2 = 0 and x-3 = 0, one of which was wrong
            if current.fault != nil, extra.allSatisfy({ root in state.trail.claims.contains { view($0.written, x).map { includes($0, x, root.value) } == true } }) {
                stand(Strand(written: new, truth: current.truth, fault: current.fault, line: line))
                return .correct(follows: current.fault)
            }
            // x = 1, x = -\frac{1}{3} sums up several cases, one of which has no solution.
            if current.fault == nil, let problem = problem(x), extra.allSatisfy({ includes(problem, x, $0.value) }) {
                state.trail.only = nil
                if let result = extraneous(new, current) { return result }
            }
            if let result = unlinked(new, current) { return result }
            let mistake: Mistake
            let excluded = extra.compactMap { EquationDiagnosis.undefined($0, x, (state.origin ?? current.written).exprs) }
            // The reason is about the line above, even if that one is wrong itself, so the solution has to be as well.
            var problem = current.written
            if excluded.isEmpty, let found = explain(current.written, new), found.mistake.weight >= 3 { mistake = found.mistake } else {
                mistake = Mistake(.extraneousSolution, excluded.first ?? extra.map { reason($0, x, state.origin ?? current.written) }.joined(separator: " "))
                problem = current.truth ?? current.written
            }
            let correction = worked(problem, x, new)
            fail(new, current)
            state.pending.append(.init(line: line, x: x, values: extra.map(\.value), isExtra: true, parent: current.written))
            return .wrong(mistake, correction: correction, follows: current.fault)
        }
        // (x-2)(x^{2}-x-6) = 0 below x^{2}-x-6 = 0: the whole equation again, with the factor that was split off.
        if state.trail.only == nil, extra.allSatisfy({ root in state.trail.seen.contains { abs($0 - root.value) < 1e-7 * max(1, abs($0)) } }), let problem = problem(x), fit(problem, new) == .same {
            advance(new, Strand(written: problem, line: line))
            return .correct(follows: current.fault)
        }
        if let old = current.written.chain, let chain = new.chain, old.isEquation, chain.isEquation, !gains(old, chain, x, extra) { return elsewhere(new, current, step, isDifferent: true) }
        // Squaring, or multiplying by the unknown, can add solutions. That is allowed, but they have to be sorted out.
        stand(Strand(written: new, truth: current.truth, fault: current.fault, line: line))
        state.pending.append(.init(line: line, x: x, values: extra.map(\.value), isExtra: true, parent: current.written))
        return .correct(note: broughtIn(extra, x, current.written, new), follows: current.fault)
    }

    mutating func recover(_ new: Claim) -> Finding {
        stand(Strand(written: new, line: line))
        note(solution: new)
        settle(new)
        return .correct()
    }

    mutating func fail(_ new: Claim, _ current: Strand<Claim>) {
        stand(Strand(written: new, truth: current.truth ?? current.written, fault: current.fault ?? line, line: line))
        note(solution: new)
    }

    /// Why a value is no solution of an equation.
    func reason(_ root: Root, _ x: String, _ claim: Claim) -> String {
        if let found = EquationDiagnosis.undefined(root, x, claim.exprs) { return found }
        // y = 2x and x = 6: an equation in y alone is not on the page.
        if !state.trail.claims.contains(where: { $0.written == claim }), let g = link(x), let u = g.variables.first, let value = state.trail.claims.last(where: { $0.written.chain?.solvedName == u })?.written.chain, value.exprs[1].variables.isEmpty, !value.exprs[1].hasPlusMinus {
            return "Put $\(value.latex)$ into $\(x)=\(g.latex)$ again."
        }
        let at = "$\(x)=\(root.expr.latex)$"
        if let chain = claim.chain, chain.isEquation, let l = chain.left?.expr, let r = chain.right?.expr {
            var env = Env()
            env.push(x, Lanes(root.value))
            let (p, q) = (l.lanes(&env).v[0], r.lanes(&env).v[0])
            if p.isFinite, q.isFinite, abs(p - q) <= 1e-9 * max(1, abs(p)) { return "\(at) does not come from the line above." }
            if p.isFinite, q.isFinite, Difference.text(p) != Difference.text(q) { return "\(at) does not solve \(EquationDiagnosis.equation(l, r)): the left side is $\(Difference.text(p))$ and the right side $\(Difference.text(q))$." }
        }
        return "\(at) does not solve \(claim.chain.flatMap { $0.latex.utf8.count < 50 ? "$\($0.latex)$" : nil } ?? "the first line")."
    }

    func target(_ claim: Claim) -> EquationDiagnosis.Target {
        switch claim {
        case .chain(let chain): return .relation(chain)
        case .any(let all):
            let chains = all.compactMap(\.chain)
            if let name = chains.first?.solvedName, chains.allSatisfy({ $0.solvedName == name }) { return .values(name, chains.map { $0.right!.expr }) }
            if chains.count == all.count { return .cases(chains) }
        case .all(let all):
            // The vector of \lambda_{1} = 2, v_{1} = \begin{pmatrix}1\\0\end{pmatrix} is known by its value.
            let chains = all.compactMap(\.chain).filter { !$0.variables.isEmpty }
            if all.allSatisfy({ $0.chain != nil }), chains.flatMap(\.exprs).variables.count == 1 { return chains.count == 1 ? .relation(chains[0]) : .cases(chains) }
        case .member(let side, .finite(let all), false): if let name = side.expr.name { return .values(name, all) }
        case .solutionSet(.finite(let all)): if let x = state.claim.flatMap({ single($0.written) }) { return .values(x, all) }
        default: break
        }
        return .values("", [])
    }

    // MARK: When the line above does not lead here

    /// The other half of a line with several letters and `\pm`.
    private mutating func branch(_ new: Claim) -> Finding? {
        guard single(new) == nil, let branches = state.branches, [.same, .narrower([]), .positiveBranch].contains(fit(branches, new)) else { return nil }
        state.claim = Strand(written: new, line: line)
        return .correct()
    }

    /// `\tan x = x` and `x = 0`: one of more solutions than can be listed.
    private mutating func oneOfMany(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard current.fault == nil, let x = single(current.written), let old = current.written.chain, old.isEquation, old.exprs.count == 2, old.exprs.contains(where: \.hasTrigonometry), isSolved(new), case .values(_, let values) = target(new).asValues, !values.isEmpty, !Cycles.isWave(old.exprs, x), case let found = solver.solve(old.exprs[0], old.exprs[1], for: x), !found.isComplete || found.hasMany else { return nil }
        var env = Env()
        guard values.allSatisfy({ Solver.holds(old.exprs[0], old.exprs[1], x, $0.lanes(&env).v[0]) == true }) else { return nil }
        _ = recover(new)
        // With 0 \leq x \leq 1, those are not all wanted.
        guard found.hasMany || found.roots.count > values.count, !state.bounds.restrictions.contains(where: { single($0) == x }) else { return .correct() }
        return .incomplete(Mistake(.lostSolution, "There are more solutions: the two sides are equal again and again.", weight: 5))
    }

    /// `y = 0` below `y(x-3) = 0` and `x(y-2) = 0`: a case of the first one.
    private mutating func earlierCase(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard let chain = new.chain, chain.isEquation, let name = chain.solvedName, let value = chain.right?.expr, !value.hasPlusMinus, current.written.variables.count > 1 else { return nil }
        // T = \frac{3\pi}{\omega} below \omega T = 2\pi: that line has chosen one of the solutions already.
        let own = current.line >= line - 1 && current.written.variables == new.variables ? current.written.chain.flatMap { $0.isEquation && $0.exprs.count == 2 ? Isolation($0.exprs[0], $0.exprs[1], for: name, algebra)?.rights.last : nil } : nil
        func isSolution(_ name: String, _ value: Expr, of fact: Chain) -> Bool {
            let gap = (fact.exprs[0] - fact.exprs[1]).replacing(name, with: value)
            return algebra.form(gap)?.isZero == true || value == own && Compare.values(gap, .zero).isEqual
        }
        let isCase = state.known.contains { fact in
            fact.isEquation && fact.exprs.count == 2 && .chain(fact) != current.written && fact.variables.count > 1 && fact.variables.contains(name) && isSolution(name, value, of: fact) && !(own.map { isSolution(name, $0, of: fact) } ?? false)
        }
        guard isCase else { return nil }
        _ = fresh(new, current)
        return .correct()
    }

    /// Whether the line above has chosen one of several solutions already, and this one has another: `T = \frac{3\pi}{\omega}` below `\omega T = 2\pi` for `\sin(\omega T) = 0`.
    func leavesChoice(_ new: Claim, _ current: Strand<Claim>) -> Bool {
        guard current.line >= line - 1, current.fault == nil, new.variables.count > 1, current.written.variables == new.variables, let chain = new.chain, chain.isEquation, let name = chain.solvedName, let value = chain.right?.expr, !value.hasPlusMinus,
              let old = current.written.chain, old.isEquation, old.exprs.count == 2, old.solvedName == nil, let own = Isolation(old.exprs[0], old.exprs[1], for: name, algebra)?.rights.last, !own.hasPlusMinus, Compare.values(own, value) == .different else { return false }
        return state.known.contains { fact in
            fact.isEquation && fact.exprs.count == 2 && .chain(fact) != current.written && fact.variables.contains(name) && Compare.values((fact.exprs[0] - fact.exprs[1]).replacing(name, with: own), .zero).isEqual
        }
    }

    mutating func elsewhere(_ new: Claim, _ current: Strand<Claim>, _ step: Step, isDifferent: Bool) -> Finding {
        // Back on the right track after a slip
        if let truth = current.truth, fit(truth, new) == .same { return recover(new) }
        if isDifferent, let result = ofOpenCase(new, step) { return result }
        if hasOwnName(step, new, isDone: false) { return fresh(new, current) }
        if let result = complexRoots(new) { return result }
        // A^{2}\frac{L}{2} = 1 below \int_{0}^{L}A^{2}\sin^{2}(kx)\,dx = 1
        if let a = current.written.chain, let b = new.chain, a.isEquation, b.isEquation, state.integral == a.exprs[0], a.exprs[1] == b.exprs[1], identity.isAtWholePeriods(a.exprs[0], b.exprs[0]) { return fresh(new, current) }
        // x = \pm\sqrt{-1} \text{ is no solution}
        if new == .noSolution, case .values(_, let all) = target(current.written).asValues, !all.isEmpty, all.variables.isEmpty, all.allSatisfy({ !number($0.withSign(1)).isFinite && $0.complex([:]).isFinite }) { return accept(new, current) }
        if let result = takenApart(new, current) ?? bracket(new, current, step) ?? constant(new, current) ?? earlierCase(new, current) { return result }
        if let result = dividedAway(new, current) { return result }
        if let result = squaredValue(new, current) ?? openRootSlip(new, current) ?? otherSign(new, current) ?? unlinked(new, current) ?? mislinked(new, current) ?? unmarkedAngles(new, current) ?? oneOfMany(new, current) { return result }
        if let result = compoundAngle(new, current) ?? branch(new) ?? turn(new) ?? formal(new, current) ?? expansion(new, current) { return result }
        if let result = letteredRoots(new, current) ?? letteredCase(new, current) ?? factorSlip(new) ?? caseSlip(new, current) ?? openFactorSlip(new) ?? imaginarySlip(new, current) ?? complex(new, current) { return result }
        if let result = estimated(new) { return result }
        if let result = sameFunction(new, current) ?? angles(new, current) ?? wrongTurns(new, current) ?? roundedKernel(new, current) ?? kernelSlip(new, current) ?? secondValue(new, current) ?? numberedValue(new, current) { return result }
        // x^{2}-5x+6 = 0 says all about x that there is to say.
        if !isDifferent || single(current.written) == nil || single(current.written) != single(new), let result = system(new, current, step) { return result }
        if hasOwnName(step, new) { return fresh(new, current) }
        if let result = values(new, current, step) ?? formulas(new, current) { return result }
        if let result = derivative(new, current, step) { return result }
        if let result = evaluated(new, current) { return result }

        if let result = sameQuantity(new, current) ?? solvedAgain(new, current) { return result }
        // Not implied. Either a slip or a new statement. Several letters and a value for one of them: that is given.
        let names = current.written.variables
        // y = (x-2)^{2} below y = x^{2} is another curve.
        if let a = current.written.chain, let b = new.chain, let name = a.solvedName, name == b.solvedName, let p = a.right?.expr, let q = b.right?.expr, !p.variables.isEmpty, !step.isDerived, hasSameShape(p, q) || areTwoCurves(p, q) || isAnswer(p) && q.size(limit: 40) > p.size(limit: 40) && !isWrongRule(from: p, to: q) || state.origin.map({ $0 != current.written && $0.chain?.solvedName == name && hasSameShape($0.chain!.exprs[1], q) }) == true { return fresh(new, current) }
        if names.count > 1, let result = withoutCommonLetters(new, current, step) { return result }
        if names.count > 1, isSolved(new) || !new.variables.subtracting(["C", "c", "k", "K"]).isSubset(of: names) || current.written.exprs.contains(where: \.hasMatrixLetters) || new.exprs.contains(where: \.hasMatrixLetters) || givesValue(new, current.written) { return fresh(new, current) }
        // \lambda_{1} = 3, v_{1} = (1,1): nothing here says whether the vector is right, but \lambda can be checked.
        if names.count == 1, case .all(let all) = new, let own = all.first(where: { $0.variables == names }), all.count > 1, all.allSatisfy({ $0 == own || $0.variables.isDisjoint(with: names) && !($0.variables.isEmpty && !$0.contains(where: \.isMatrixNode)) }) {
            let result = next(own, current, step)
            return result.rank == 1 ? .silent : result
        }
        // \gamma^{2}-\gamma^{2}v^{2}/c^{2} is gone, but the page says what \gamma is.
        if names.count > 1, !names.subtracting(new.variables).isDisjoint(with: state.scope.values.keys) {
            // s_{n} itself stands there, and only the checker has put its formula in.
            return step.claim != new && step.claim.variables == names ? elsewhere(step.claim, current, step, isDifferent: fit(current.written, step.claim) == .different) : fresh(new, current)
        }
        if !step.isDerived, !followsNote(new, current.written), isNextEquation(new, current.written) || isNextDerivative(new, current.written) || isSlackness(new, current.written) || isMirrored(new, current.written) || state.trail.claims.count < 2 && state.trail.links.isEmpty && isNextExercise(new, current.written) { return fresh(new, current) }
        if names.count > 1, isOther(current.written, new) || isInserted(new, current.written) || knowsStart(new, current.written) { return fresh(new, current) }
        let diagnosis = explain(current.written, new)
        // A letter may be gone because its value is known.
        if case let gone = names.subtracting(new.variables).subtracting(cancelled(current.written)).count, names.count > 1, gone > 0, gone > 1 || (diagnosis?.mistake.weight ?? 0) < (new.chain?.solvedName == nil ? 6 : 5) { return fresh(new, current) }
        if !step.isDerived, !state.page.hasOperation, let diagnosis, isNextCurve(new, current.written, diagnosis.mistake) { return fresh(new, current) }
        if !step.isDerived, (diagnosis?.mistake.weight ?? 0) < 5, isOtherCalculation(current.written, new) { return fresh(new, current) }
        // s = \sqrt{-g}/c is what comes out, up to the signs of the letters.
        if let a = diagnosis?.right, let b = new.chain, let name = a.solvedName, b.solvedName == name, a.isEquation, b.isEquation, [.equal, .equalInPart].contains(Compare.values(a.exprs[1], b.exprs[1])) {
            advance(new, current)
            return .correct(follows: current.fault)
        }
        let isExplained = (diagnosis?.mistake.weight ?? 0) >= 3
        if !isExplained, isDifferent, let result = innerSlip(new, current) ?? wrongQuotient(new, current) { return result }
        guard isExplained || isDifferent && isMeant(current.written, new, step) else {
            return state.claim.map { _ in fresh(new, current) } ?? .silent
        }
        let mistake = diagnosis?.mistake ?? fallback(current.written, new)
        guard let mistake else { return fresh(new, current) }
        // x = 3\pm\sqrt{4} and x = \frac{-2+4}{6} are the lines that should stand here, not yet the solutions.
        // So is x = 5\cdot 3+2 for x = 5\cdot 3-2.
        let isTurned = mistake.kind == .signOnMoving && isSolved(new) && diagnosis?.right?.solvedName != nil && diagnosis?.right?.right?.expr.contains(where: { $0.terms.count > 1 && algebra.form($0)?.constant != nil }) == true
        let isOnTheWay = isTurned || isSolved(current.written) && diagnosis?.right != nil && current.truth == nil || current.truth == nil && new.exprs.contains(where: \.hasPlusMinus) && diagnosis?.right?.exprs.contains(where: \.hasPlusMinus) == true
        var worked: String?
        if !isOnTheWay, let x = single(new) ?? single(current.written), new == .noSolution || isSolved(new) && x == single(current.written) {
            worked = putRight(new, mistake) ?? self.worked(current.written, x, new)
        }
        let right = worked ?? asDecimal(diagnosis?.right, like: new, after: current.written) ?? diagnosis?.latex ?? likeWritten(new, current.written, mistake)
        // Right, but for a sign that was left out.
        if mistake.isNotation {
            advance(new, current)
            return .incomplete(mistake, correction: diagnosis?.right?.latex)
        }
        fail(new, current)
        return .wrong(mistake, correction: right, follows: current.fault)
    }

    /// `y = (x-1)(x-3)` for `y = (x+1)(x+3)` below `y = x^{2}-4x+3`
    private func likeWritten(_ new: Claim, _ old: Claim, _ mistake: Mistake) -> String? {
        guard let a = old.chain, let b = new.chain, a.isEquation, b.isEquation, a.sides.count == 2, b.sides.count == 2, let name = b.solvedName, name == a.solvedName, let p = a.right?.expr, let q = b.right?.expr, !p.variables.isEmpty, !q.variables.isEmpty else { return nil }
        return correction(Diagnosis(mistake: mistake), p, q).map { "\(Expr.variable(name).latex)=" + $0 }
    }

    /// `x = -2` straight below `\sqrt{x+6} = x`: it solves `x+6 = x^{2}`, which the student did not write down.
    private mutating func squaredValue(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard current.fault == nil, isSolved(new), let x = single(new), single(current.written) == x, let old = current.written.chain, old.isEquation, old.exprs.count == 2, old.exprs.contains(where: { $0.contains { if case .root(let u, let n) = $0 { return u.depends(on: x) && n.int.map { $0 % 2 == 0 } == true } else { return false } } }),
              let roots = region(x).stretches(new)?.compactMap(\.root), !roots.isEmpty, case let wrong = roots.filter({ !includes(current.written, x, $0.value) }), !wrong.isEmpty, wrong.allSatisfy({ isTurned(old.exprs[0], old.exprs[1], x, $0.value) }) else { return nil }
        advance(new, current)
        state.pending.append(.init(line: line, x: x, values: wrong.map(\.value), isExtra: true, parent: current.written))
        state.pending[state.pending.count - 1].isAlone = wrong.count == roots.count
        return .wrong(Mistake(.extraneousSolution, wrong.map { reason($0, x, current.written) }.joined(separator: " ") + " Squaring brings in such values, so try every solution in the first line."), correction: solutions(current.written, x))
    }

    /// `m` and `g` for `\mu mg\cos\alpha = mg\sin\alpha`: every term has them.
    private func cancelled(_ claim: Claim) -> Set<String> {
        guard let chain = claim.chain, chain.isEquation, chain.exprs.count == 2, let f = algebra.form(chain.exprs[0] - chain.exprs[1]) else { return [] }
        return chain.variables.filter { name in
            let atom = algebra.atom(.variable(name)), powers = Set(f.top.terms.keys.map { $0.power(of: atom) })
            return powers.count == 1 && f.top.terms.count > 1 && f.bottom.degree(in: atom) == 0 && !f.atoms.contains { $0 != atom && algebra.expr(Poly(Monomial(atom: $0), .one)).depends(on: name) }
        }
    }

    /// `t = 0.2\ln 2` below `\frac{V_{0}}{2} = V_{0}e^{-0.2t}`: V_{0} cancels, so that t has one value only.
    private mutating func withoutCommonLetters(_ new: Claim, _ current: Strand<Claim>, _ step: Step) -> Finding? {
        guard current.fault == nil, let old = current.written.chain, old.isEquation, old.exprs.count == 2, let chain = new.chain, chain.exprs.count == 2, chain.relations[0].claimsEquality, let x = chain.solvedName, chain.exprs[1].variables.isEmpty, old.variables.contains(x), old.exprs.allSatisfy({ !$0.isZero && !$0.hasUnknownFunction && !$0.usesCalculus && !$0.hasMatrix }),
              case let others = old.variables.subtracting([x]), others.allSatisfy({ state.found[$0] == nil && state.given[$0] == nil }),
              let ratio = algebra.form(.quotient(old.exprs[0], old.exprs[1])).map(algebra.expr), ratio.variables == [x] else { return nil }
        let ones = Dictionary(uniqueKeysWithValues: others.map { ($0, Expr.one) }), plain = Chain(old.exprs[0].replacing(ones).neat, .equal, old.exprs[1].replacing(ones).neat)
        // t\approx 14.2 below 2N = N\cdot 1.05^{t} is judged as below 2 = 1.05^{t}.
        var alone = self
        let above = Strand(written: .chain(plain), truth: current.truth, fault: current.fault, line: current.line)
        if let result = alone.nextWhole(new, above) {
            self = alone
            return result
        }
        let result = alone.next(new, above, step)
        // 14 for 14.2
        if result.rank == 1, shortened(new, below: .chain(plain)) > .no { return .silent }
        switch result {
        case .correct, .wrong:
            self = alone
            return result
        default: break
        }
        guard let found = explain(.chain(plain), new), found.mistake.weight > 4 else { return nil }
        fail(new, current)
        return .wrong(found.mistake, correction: found.latex)
    }

    /// `AB = \sqrt{9+16}` and `AB = 7`, `KE = \frac{1}{2}\cdot 2\cdot 9` and `KE = 18`: letters that only name something, with a calculation and what came out.
    private mutating func sameQuantity(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard let a = current.written.chain, let b = new.chain, a.sides.count == 2, b.sides.count == 2, a.relations[0].claimsEquality, b.relations[0].claimsEquality, let name = a.left?.expr, name == b.left?.expr, isQuantity(name),
              let p = a.right?.expr, let q = b.right?.expr, p.variables.isEmpty, q.variables.isEmpty, !isPlain(p), !p.isUndefined, !q.isUndefined, q.steps < max(1, p.steps),
              case .different(let diagnosis) = identity.compare(p, q, isApproximate: b.relations[0] == .approximately) else { return nil }
        let mistake = diagnosis?.mistake ?? Mistake(.arithmetic, "Check \(p.inline) again.")
        let value = diagnosis?.correction ?? (diagnosis?.right ?? algebra.neat(p)).latex
        fail(new, current)
        return .wrong(mistake, correction: value.hasPrefix("\\") && value.hasPrefix("\\approx") ? name.latex + value : name.latex + "=" + value, follows: current.fault)
    }

    /// `AB`, `KE`, `|\vec{a}|`, `AB^{2}`
    private func isQuantity(_ e: Expr) -> Bool {
        switch e {
        case .product(let all): return all.count < 9 && all.contains { $0.name != nil } && all.allSatisfy { $0.name != nil || $0 == .constant(.e) || $0 == .constant(.i) }
        case .function(.abs, let a): return a.name != nil || isQuantity(a)
        case .power(let a, let n): return n.int.map { $0 > 1 } == true && (a.name != nil || isQuantity(a))
        default: return false
        }
    }

    /// `\frac{1}{2}\cdot 2v^{2} = 100` after `\frac{1}{2}mv^{2} = 100`: a number stands for the letter that is gone.
    private func isInserted(_ new: Claim, _ old: Claim) -> Bool {
        guard let a = old.chain, let b = new.chain, a.isEquation, b.isEquation, case let gone = old.variables.subtracting(new.variables), gone.count == 1, let u = gone.first else { return false }
        var values: [Rational] = []
        for e in b.exprs { e.visit { if case .number(let n) = $0, !n.isOne, !n.isZero, !values.contains(n), values.count < 8 { values.append(n) } } }
        return values.contains { value in [value, -value].contains { n in Solver.isMultiple(Chain(a.exprs[0].replacing(u, with: Expr(n)), .equal, a.exprs[1].replacing(u, with: Expr(n))), b) } }
    }

    /// `|H|^{2} = 1/2` after a formula for `|H|^{2}`
    private func givesValue(_ new: Claim, _ old: Claim) -> Bool {
        guard let a = old.chain, let b = new.chain, a.isEquation, b.isEquation else { return false }
        // (x+y)^{2} = 8 below x^{2}+2xy+y^{2} = 9: that had a value before.
        let isOpen = !a.exprs.contains { $0.variables.isEmpty && !$0.isZero }
        return zip(b.exprs, b.exprs.reversed()).contains { part, value in value.variables.isEmpty && part.name == nil && (a.exprs.contains(part) || isOpen && a.exprs.contains { identity.compare($0, part, explains: false).isEqual }) }
    }

    /// `B` for `B = 3\cdot 4`: the name of a value that is still to be worked out
    private func calculated(_ claim: Claim) -> String? {
        guard let chain = claim.chain, chain.isEquation, chain.exprs.count == 2, case let value = chain.exprs[1], value.variables.isEmpty, !value.hasPlusMinus, !value.hasMatrix else { return nil }
        return chain.solvedName
    }

    /// A statement of its own. It joins what is known if it shares a letter.
    mutating func fresh(_ new: Claim, _ current: Strand<Claim>) -> Finding {
        if single(new) != nil, new.chain?.relations.allSatisfy(\.isInequality) == true || { if case .member = new { return true } else { return false } }() { state.limits.append(new) }
        // Another value for the same letter: what was worked out for the last one no longer counts.
        if let name = new.chain?.solvedName, isSolved(new), state.known.contains(where: { $0.solvedName == name && $0.exprs[1].variables.isEmpty }) {
            state.known.removeAll { $0.solvedName != nil && $0.exprs[1].variables.isEmpty }
            state.worked = []
            state.found = [:]
        }
        let isShared = !new.variables.isDisjoint(with: state.known.flatMap(\.exprs).variables) || isAboutSolutions(new), values = plainValues(new)
        // m = 2, v = 3, B = 3\cdot 4, ... line by line
        let names = values.isEmpty ? [calculated(new)].compactMap { $0 } : Array(values.keys)
        let isList = !names.isEmpty && names.allSatisfy { state.given[$0] == nil } && !state.known.isEmpty && state.known.allSatisfy { $0.solvedName.map { state.given[$0] != nil } ?? false }
        // y = -2 below x = 1 is the height of f or of y_{1} there.
        let hasCurve = !state.scope.functions.isEmpty || state.scope.values.contains { $0.key.hasPrefix("y_") && $0.value.variables == ["x"] }
        let isCoordinate = hasCurve && values.count == 1 && values.keys.first!.hasPrefix("y") && isSolved(current.written) && single(current.written)?.hasPrefix("x") == true
        // `x = 3` was the end of a problem; what follows is the next one.
        if !isList, !isCoordinate, !isShared || single(current.written) != nil && single(new) != nil && values.isEmpty {
            state.pending = []
            leaveOpen(current, for: new)
            begin(new)
        } else {
            state.given.merge(values) { $1 }
            state.known += new.facts.filter { $0.relations.allSatisfy(\.claimsEquality) && $0.sides.first ?? nil != nil }.map(differentiated)
            state.claim = Strand(written: new, line: line)
            state.origin = nil
            if single(new) != nil {
                state.leaveTrail(for: new)
                state.trail = Trail(new, line: line, values: state.trail.values)
                if !isCoordinate { state.pending = [] }
            }
            note(solution: new)
        }
        return .silent
    }

    func explain(_ old: Claim, _ new: Claim) -> EquationDiagnosis.Found? {
        if budget.isTrial { return nil }
        if let a = old.chain, a.sides.count == 2 {
            if a.relations[0].isInequality { return nil }
            if let b = new.chain, a.isEquation, b.isEquation, let left = a.left, left.expr == b.left?.expr, left.expr.name == nil || a.solvedName != nil && b.solvedName != nil, let p = a.right?.expr, let q = b.right?.expr {
                func calculated() -> EquationDiagnosis.Found? {
                    equations.calculated(p, q, isApproximate: b.relations == [.approximately]).map { .init(mistake: $0.mistake, right: Chain([left, Side($0.right)], [$0.relation ?? .equal])) }
                }
                if p.hasPlusMinus || q.hasPlusMinus { return calculated() ?? branchSlip(a, new) ?? equations.explain(a, target(new)) }
                let verdict = identity.compare(p, q)
                if case .different(let found) = verdict {
                    if found?.mistake.weight ?? 0 < 3, let worked = calculated(), worked.mistake.weight >= 3 { return worked }
                    // x^{2}+6x = x(x+4) can be an equation, but not y = x^{2}+6x and y = x(x+4).
                    if let found, found.isExplained || found.mistake.kind == .factoring && found.mistake.weight >= 4 { return .init(mistake: found.mistake, right: (shape.repaired(p, q) ?? found.right.flatMap { shape.of($0, like: q, after: p) }).map { Chain([left, Side($0.expr)], [$0.relation]) }) }
                }
                if isWorkedOut(a, b), !verdict.isEqual, verdict != .unknown {
                    var mistake = Mistake(.arithmetic, "Check \(p.inline): it is not \(q.inline).", weight: 3)
                    if case .different(let found?) = verdict { mistake = Mistake(found.mistake.kind, found.mistake.hint, weight: max(3, found.mistake.weight)) }
                    return .init(mistake: mistake, right: Chain([left, Side(algebra.neat(p))], [.equal]))
                }
                if left.expr.name != nil { return equations.squaredOne(left.expr, p, q) }
            }
            return branchSlip(a, new) ?? equations.explain(a, target(new))
        }
        if old.contains(where: { (r: Relation) in r.isInequality }) { return nil }
        // x-3 = 5, x-3 = -5 \to x = 8, x = 2
        if case .any(let all) = old, case .any(let written) = new, all.count == written.count {
            for (i, pair) in zip(all, written).enumerated() where fit(pair.0, pair.1) != .same {
                guard var found = explain(pair.0, pair.1) else { continue }
                found.written = found.right.map { right in written.enumerated().compactMap { $0.offset == i ? right.latex : $0.element.chain?.latex }.joined(separator: "\\text{ or }") }
                return found
            }
        }
        // One of several equations or cases
        var best: EquationDiagnosis.Found?, targets = [target(new)]
        // x = 4 after x^{2} = 1 \text{ or } x^{2} = 4: only the wrong ones
        if let x = single(old), case .values(x, let values) = targets[0].asValues { targets = values.flatMap(\.branches).filter { !includes(old, x, number($0)) }.map { .values(x, [$0]) } }
        for chain in old.chains.prefix(4) where chain.isEquation {
            for target in targets.prefix(4) { if let found = equations.explain(chain, target), found.mistake.weight > best?.mistake.weight ?? 2 { best = found } }
        }
        if targets.count > 1 || old.chains.count > 1 { best?.right = nil }
        return best
    }

    /// Whether the line is meant to come from the one above, although it does not.
    private func isMeant(_ old: Claim, _ new: Claim, _ step: Step) -> Bool {
        let (a, b) = (old.variables, new.variables)
        guard !a.isDisjoint(with: b) || b.isEmpty else { return false }
        // An arrow says that it follows, but with several letters it may rest on things that are not on the page.
        if step.isDerived { return a.count == 1 && b.isSubset(of: a) }
        // x = \frac{4\pm\sqrt{12}}{2} on the way from an equation
        if isSolved(old) { return a == b && old.chain?.exprs.contains(where: \.hasPlusMinus) == true && state.trail.claims.first.map { !isSolved($0.written) } == true }
        if a.count == 1, a == b, let value = state.origin?.chain?.right?.expr, state.origin?.chain?.solvedName != nil, isRepeating(value) { return true }
        if new == .noSolution || new == .allReals { return true }
        if a.count == 1, a == b {
            if isSolved(new) || state.page.hasOperation { return true }
            if case .any(let all) = old, case .any(let written) = new, all.count == written.count { return zip(all, written).filter { fit($0, $1) == .same }.count == all.count - 1 }
            guard let p = old.chain, let q = new.chain, p.sides.count == 2, q.sides.count == 2 else { return false }
            // No exercise begins with x-5 = \pm 3.
            if p.isEquation, q.isEquation, q.exprs[1].hasPlusMinus, !p.exprs.contains(where: \.hasPlusMinus) { return true }
            return isNear(p, q) || isWorkedOut(p, q) || p.isEquation && q.isEquation && isVersion(p, q)
        }
        // With several letters it may just as well be the next equation of a system.
        guard a == b, let p = old.chain, let q = new.chain, p.sides.count == 2, q.sides.count == 2 else { return false }
        if isMultipliedOut(p, q) { return true }
        if p.solvedName != nil, p.solvedName == q.solvedName, let old = p.right?.expr, let new = q.right?.expr, isRewriting(old, new), state.origin?.chain?.right.map({ hasSameShape($0.expr, new) }) != true { return true }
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

    /// `(x-2a)(x-4a) = 0` after `x^{2}-5ax+6a^{2} = 0`, `(x+y)^{2} = 8` after `x^{2}+2xy+y^{2} = 9`: one has brackets, and multiplied out they begin alike.
    private func isMultipliedOut(_ old: Chain, _ new: Chain) -> Bool {
        // \lambda x = 0 \text{ and } \lambda(x-1) = 0 are two conditions for an extremum.
        guard !new.variables.contains(where: Self.isMultiplier) else { return false }
        func hasBrackets(_ e: Expr) -> Bool { e.terms.contains { $0.unsigned.1.factors.contains { if case .power(let u, _) = $0 { return u.terms.count > 1 } else { return $0.terms.count > 1 } } } }
        for (k, i) in [(0, 0), (0, 1), (1, 0), (1, 1)] where new.exprs[1 - i].variables.isEmpty && old.exprs[1 - k].variables.isEmpty && hasBrackets(old.exprs[k]) != hasBrackets(new.exprs[i]) {
            guard let f = algebra.form(old.exprs[k]), let g = algebra.form(new.exprs[i]), f.isPolynomial, g.isPolynomial, f.atoms == g.atoms, f.atoms.allSatisfy({ f.top.degree(in: $0) == g.top.degree(in: $0) }) else { continue }
            if f == g || old.exprs[1 - k] == new.exprs[1 - i] && f.top.leading == g.top.leading { return true }
        }
        return false
    }

    /// Whether two equations share enough terms to be two versions of one.
    func isNear(_ p: Chain, _ q: Chain) -> Bool {
        // 6+8 counts as one number.
        func terms(_ chain: Chain) -> [Fraction] { chain.exprs.flatMap { $0.variables.isEmpty ? [$0] : $0.terms }.compactMap { algebra.form($0.unsigned.1) }.filter { !$0.isZero } }
        let old = terms(p), new = terms(q)
        let shared = new.filter(old.contains), hasUnknown = shared.contains { $0.constant == nil }
        // The factored form of something with the same degree
        if q.right?.expr.isZero == true, p.right?.expr.isZero == true, let l = q.left?.expr.unsigned.1, l.factors.filter({ $0.terms.count > 1 }).count > 1, let r = p.left?.expr, r.terms.count > 1 { return true }
        return hasUnknown && new.count - shared.count <= 1 || isSameSquare(p, q)
    }

    /// `x^{2}+2x+5 = 0 \to (x+1)^{2} = 4`, `(z+1)^{2} = -4 \to z+1 = \pm 2`: the same terms with the unknown, and another number.
    private func isSameSquare(_ p: Chain, _ q: Chain) -> Bool {
        guard let x = single(.chain(p)), single(.chain(q)) == x, let a = solver.polynomial(p, x), a.count == 3 else { return false }
        if let b = solver.polynomial(q, x) { return b.count == 3 && a[1] != 0 && abs(b[1] * a[2] - a[1] * b[2]) < 1e-9 * abs(a[1] * b[2]) }
        // The root of both sides
        guard q.exprs[1].hasPlusMinus, q.exprs[1].variables.isEmpty, let zero = solver.solve(q.exprs[0], .zero, for: x).roots.first else { return false }
        return abs(2 * a[2] * zero.value + a[1]) < 1e-9 * max(1, abs(a[1]))
    }

    private func fallback(_ old: Claim, _ new: Claim) -> Mistake? {
        if let a = old.chain, let b = new.chain, a.solvedName != nil, a.solvedName == b.solvedName, let p = a.right?.expr, let q = b.right?.expr, !p.variables.isEmpty, case .different(let found?) = identity.compare(p, q) { return found.mistake }
        guard let x = single(old), let chain = old.chain, chain.isEquation, let l = chain.left?.expr, let r = chain.right?.expr else {
            if new == .noSolution { return Mistake(.noSolution, "There are solutions. Look again.") }
            if let x = single(old), let hint = fitsNone(new, old, x) { return Mistake(.differentSolution, hint) }
            return single(old) == nil ? Mistake(.differentSolution, "This does not follow from the line above.") : Mistake(.differentSolution, "This has other solutions than the line above.")
        }
        let found = solver.solve(l, r, for: x)
        if new == .noSolution { return found.roots.isEmpty ? nil : Mistake(.noSolution, found.coefficients.count == 3 ? "There are real solutions: the discriminant $b^{2}-4ac$ is not negative." : "There is a solution. Look again.", weight: 3) }
        if new == .allReals { return Mistake(.noSolution, "Only some values solve this, not all.", weight: 3) }
        if found.isEverything { return Mistake(.noSolution, "The line above is true for every \(Expr.variable(x).inline).", weight: 3) }
        if isSolved(new) {
            if found.roots.isEmpty, found.isComplete { return Mistake(.noSolution, found.excluded.isEmpty ? "The line above has no real solution." : reason(found.excluded[0], x, old), weight: 3) }
            // Show that the value does not fit.
            let values = new.chains.compactMap { $0.right?.expr } + { if case .member(_, .finite(let all), _) = new { return all } else { return [] } }()
            if let value = values.count == 1 ? values[0] : values.first(where: { Solver.holds(l, r, x, number($0), error: rounding($0)) != true }), !value.hasPlusMinus {
                let (p, q) = (put(value, l, x), put(value, r, x))
                if p.isFinite, q.isFinite, Difference.text(p) != Difference.text(q) { return Mistake(.differentSolution, "Put $\(x)=\(value.latex)$ into the line above to check: the left side is $\(Difference.text(p))$ and the right side $\(Difference.text(q))$.") }
            }
        }
        if let other = new.chain, other.isEquation, let root = found.roots.first, Solver.holds(other.exprs[0], other.exprs[1], x, root.value) != true {
            return Mistake(.differentSolution, "This does not have the same solutions as the line above. Check what changed on each side.")
        }
        return Mistake(.differentSolution, "This has other solutions than the line above.")
    }

    /// `x = 3` after `2^{x} = 2 \text{ or } 2^{x} = 4`
    private func fitsNone(_ new: Claim, _ old: Claim, _ x: String) -> String? {
        let chains = old.chains
        guard chains.count > 1, chains.allSatisfy(\.isEquation), case .values(x, let values) = target(new).asValues, let value = values.flatMap(\.branches).first(where: { !includes(old, x, number($0)) }) else { return nil }
        let left = chains[0].exprs[0], shown = put(value, left, x)
        guard left.name == nil, chains.allSatisfy({ $0.exprs[0] == left }), shown.isFinite else { return "$\(x)=\(value.latex)$ solves none of the equations above." }
        return "For $\(x)=\(value.latex)$, \(left.inline) is $\(Difference.text(shown))$. That is none of the values above."
    }

    func number(_ e: Expr) -> Double {
        var env = Env()
        return e.lanes(&env).v[0]
    }

    /// How far a decimal may be from the value that it stands for.
    func rounding(_ e: Expr) -> Double { e.hasDecimals ? 0.5 * pow(10, -Double(e.decimalPlaces)) : 0 }

    func put(_ value: Expr, _ e: Expr, _ x: String) -> Double { number(e.replacing(x, with: value)) }
}

extension Expr {
    func visit(_ body: (Expr) -> Void) {
        body(self)
        for child in children { child.visit(body) }
    }
}
