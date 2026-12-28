import Foundation

/// The integral that the page works on, and what was written beside it: substitutions, `du`, the halves for integration by parts.
struct Integration: Equatable {
    /// The integral at the top of the working.
    var origin: Expr?
    /// The end of the working so far. Notes in between do not touch it.
    var strand: Strand<Expr>?
    /// `I` in `I = \int ...`
    var name: String?
    /// 2 while the lines are about `2I = ...`
    var multiple: Rational?
    /// Some step since the origin could not be followed, so answers are compared with the origin itself.
    var isOpen = false
    /// `x` was solved wrongly from `u = 2x+1`, so what follows cannot be judged.
    var hasSlip = false
    /// What was said about the derivatives of `u` and `v`.
    var slopes: [String: Slope] = [:]
    /// The last note, `v = \int e^{x}\,dx`, which a line that starts with `=` may go on from.
    var aside: Aside?
    /// The value of `x` for which a new bound is being worked out.
    var corner: Corner?
    /// `\int_{0}^{2}(3x^{2}+k)dx = 14` as it was written
    var equation: Strand<Chain>?

    /// `du = 2x\,dx` or `v' = e^{x}`
    struct Slope: Equatable {
        var x: String
        /// As the student wrote it.
        var value: Expr
        /// The line, if it does not fit what `u` is.
        var fault: Int?
    }

    struct Aside: Equatable {
        var name: String
        var line: Int
    }

    struct Corner: Equatable {
        var x: String
        var value: Expr
    }
}

/// Integrals that change their variable on the way.
extension Judge {
    // MARK: The working as a whole

    /// Notes where an integral starts. Called before the line itself is judged.
    mutating func openIntegral(_ claim: Claim) {
        guard let chain = claim.chain, let first = chain.sides[0]?.expr else { return }
        var start = first, name: String?
        if !first.hasIntegral {
            guard let letter = first.name, chain.sides.count > 1, chain.relations[0] == .equal, let value = chain.sides[1]?.expr, value.hasIntegral, !value.depends(on: letter) else { return }
            (start, name) = (value, letter)
        }
        start = state.scope.resolve(start)
        // \int u^{3}\,du on its own still belongs to the integral in x.
        if chain.sides.count == 1, let old = state.integration.strand, old.line == state.expression?.line, let x = old.written.integralLetter, let u = start.integralLetter, x != u, inner(u, of: x) != nil || inner(x, of: u) != nil { return }
        // \int x^{2}\,dx = ... on the way to an integral with bounds
        if let old = state.integration.strand, old.written.contains(where: \.hasBounds), start.isIndefiniteIntegral, identity.compare(old.written.unbounded, start, explains: false).isEqual {
            state.integration.isOpen = true
            return
        }
        if let old = state.integration.strand, old.written == start || chain.sides.count > 1 && identity.compare(old.written, start, explains: false).isEqual { return }
        state.integration = Integration(origin: start, name: name, slopes: state.integration.origin == nil ? state.integration.slopes : [:])
    }

    /// Notes how far the working has come. Called after the line was judged.
    mutating func continueIntegral(_ claim: Claim, from before: Derivation) {
        guard let chain = claim.chain else { return }
        if chain.isEquation, chain.sides.count == 2, chain.exprs.contains(where: { $0.contains(where: \.hasBounds) }) { state.integration.equation = Strand(written: chain, line: line) }
        guard state.integration.origin != nil else { return }
        let first = chain.sides[0]?.expr
        let isStart = first?.hasIntegral == true || first?.name != nil && first?.name == state.integration.name
        let isNext = (first == nil || chain.sides.count == 1) && (before.integration.strand.map { $0.line == before.expression?.line } ?? false || state.integration.strand?.line == line)
        guard isStart || isNext else { return }
        state.integration.strand = state.expression
        state.integration.strand?.line = line
        if state.expression == nil { state.integration.origin = nil }
    }

    /// A line that starts with `=` goes on from the integral, even if something was worked out on the side in between.
    func resumed(_ new: Expr) -> Strand<Expr>? {
        guard let strand = state.integration.strand, let current = state.expression, current.line != strand.line else { return nil }
        if identity.compare(current.written, new, explains: false).isEqual { return nil }
        func isWork(_ e: Expr) -> Bool { e.contains { $0.isIndefiniteIntegral || $0.hasBounds } }
        if isWork(new), !isWork(current.written) { return strand }
        let constants = new.variables.filter(Expr.isConstantOfIntegration)
        if strand.written.hasIndefiniteIntegral, !constants.isEmpty, constants.isDisjoint(with: current.written.variables) { return strand }
        return identity.compare(strand.written, new, explains: false).isEqual ? strand : nil
    }

    /// An integral with bounds whose antiderivative was found on the side: the next number is its value.
    var awaitsNumber: Bool { state.integration.isOpen && state.integration.origin?.contains(where: \.hasBounds) == true && state.integration.origin?.variables.isEmpty == true }

    /// `I = \frac{u^{4}}{8}+C` goes on from `I = \int ...`, and `2I = ...` can be compared with twice the integral.
    mutating func named(_ claim: Claim, _ step: Step) -> Finding? {
        guard let name = state.integration.name, let strand = state.integration.strand, let origin = state.integration.origin, let chain = claim.chain, chain.sides.count > 1, chain.relations.allSatisfy(\.claimsEquality),
              let left = chain.sides[0]?.expr, let right = chain.sides[1]?.expr, left.depends(on: name) else { return nil }
        if left.name == name, !right.depends(on: name) {
            // The next integral has the same name.
            if right.hasIntegral, !strand.written.hasIntegral { return nil }
            // I = \int ... = R-I
            let isCircular = strand.fault == nil && strand.written.depends(on: name), whole = state.integration.multiple == nil ? nil : state.expression?.written
            let above = isCircular ? Chain(.variable(name), .equal, strand.written) : state.claim?.written.chain
            (state.expression, state.main, state.earlier) = (divided(origin, right) ?? (isCircular ? Strand(written: origin, line: strand.line) : strand), nil, [])
            defer { state.integration.multiple = nil }
            var finding = self.chain(Chain([nil] + chain.sides.dropFirst(), chain.relations), step)
            if finding == .silent || !finding.isAccepted, chain.sides.count == 2, let slip = undivided(name, origin, whole, above, right) { finding = slip }
            state.claim = Strand(written: .chain(Chain([chain.sides[0], chain.sides[chain.sides.count - 1]], [.equal])), line: line)
            note(solution: claim)
            return finding
        }
        guard chain.isEquation else { return nil }
        let (p, q) = (left.replacing(name, with: origin), right.replacing(name, with: origin))
        let verdict = identity.compare(p, q)
        switch verdict {
        case .equal, .missingConstant:
            state.claim = Strand(written: claim, line: line)
            // 2I = \int_{0}^{1}1\,dx, and = 1 in the next line
            if !right.depends(on: name) { goOn(from: Strand(written: right, line: line), algebra.form(.quotient(left, .variable(name)))?.constant) }
            return .correct()
        case .different:
            // 2I = ...
            guard strand.fault == nil, let factor = algebra.form(.quotient(left, .variable(name)))?.constant, !factor.isZero, !right.depends(on: name) else { return nil }
            let above = state.claim?.written.chain
            var result = finding(verdict, p, q, isCertain: true)
            guard case .wrong(var mistake, var correction, let follows) = result else { return nil }
            if let above, let (count, whole) = gathered(name, above), !whole.usesCalculus {
                // I = R-I, and then 2I = R
                let body = Expr.total(right.terms.filter { $0.name.map(Expr.isConstantOfIntegration) != true }), own = tidy(.divide(.multiply([Expr(factor), whole]), Expr(count)))
                if factor != count, identity.compare(whole, body, explains: false).isEqual {
                    let shown = Expr.multiply([Expr(count), .variable(name)])
                    state.claim = Strand(written: claim, line: line)
                    return .wrong(Mistake(.signOnMoving, "Bring all $\(name)$ to the left side: together that is \(shown.inline).", weight: 6), correction: shown.latex + "=" + right.latex, follows: follows)
                }
                if case .different(let found?) = identity.compare(own, body), found.mistake.weight >= 3 { mistake = found.mistake }
                correction = shape.of(own, like: body, after: own)?.expr.latex ?? own.latex
            } else if case .different(let found?) = verdict, let terms = found.right?.terms {
                correction = Expr.total(terms.filter { term in term.name.map(Expr.isConstantOfIntegration) != true || right.terms.contains(term) }).latex
            }
            result = .wrong(mistake, correction: correction.map { left.latex + "=" + $0 }, follows: follows)
            state.claim = Strand(written: claim, line: line)
            goOn(from: Strand(written: right, truth: .multiply([Expr(factor), origin]), fault: line, line: line), factor)
            return result
        default: return nil
        }
    }

    /// The right side of `2I = \pi`, which is no value of `I`
    private mutating func goOn(from right: Strand<Expr>, _ multiple: Rational?) {
        (state.expression, state.main, state.integration.multiple) = (right, nil, multiple)
    }

    /// `\frac{\pi}{2}` for `I` below `2I = \pi`, if the lines in between are no better than that
    private func divided(_ origin: Expr, _ new: Expr) -> Strand<Expr>? {
        guard let multiple = state.integration.multiple, var strand = state.expression, strand.fault != nil || strand.written.variables.isEmpty && !strand.written.usesCalculus else { return nil }
        strand.written = tidy(.quotient(strand.written, Expr(multiple)))
        // The constant of integration may come in here.
        if origin.hasIndefiniteIntegral, !strand.written.hasIntegral, let constant = new.terms.first(where: { $0.name.map(Expr.isConstantOfIntegration) == true }), !strand.written.depends(on: constant.name!) { strand.written = strand.written + constant }
        if strand.fault != nil { strand.truth = origin }
        return strand
    }

    /// `(2, R)` for `I = R-I`
    private func gathered(_ name: String, _ chain: Chain) -> (count: Rational, whole: Expr)? {
        guard chain.isEquation, chain.exprs.count == 2, chain.exprs.allSatisfy({ $0.depends(on: name) }) else { return nil }
        let whole = chain.exprs[0] - chain.exprs[1], rest = whole.replacing(name, with: .zero)
        guard let count = algebra.form(whole.replacing(name, with: .one) - rest)?.constant, !count.isZero, Compare.values(whole, .multiply([Expr(count), .variable(name)]) + rest).isEqual else { return nil }
        return (count, tidy(rest.negated))
    }

    /// `I = R` below `I = R-I` or `2I = R`: there are two of them.
    private func undivided(_ name: String, _ origin: Expr, _ whole: Expr?, _ above: Chain?, _ right: Expr) -> Finding? {
        guard let count = state.integration.multiple ?? above.flatMap({ gathered(name, $0)?.count }), !count.isOne, let part = count.inverse else { return nil }
        let constants = right.terms.filter { $0.name.map(Expr.isConstantOfIntegration) == true }, body = Expr.total(right.terms.filter { !constants.contains($0) })
        if whole.map({ identity.compare($0, body, explains: false) }) != .equal {
            switch identity.compare(.multiply([Expr(count), origin]), right, explains: false) {
            case .equal, .missingConstant: break
            default: return nil
            }
        }
        let shown = Expr.multiply([Expr(count), .variable(name)])
        let hint = state.integration.multiple == nil ? "Together that is \(shown.inline) on the left. So divide the right side by $\(Expr(count).latex)$ as well." : "That is \(shown.inline). Divide by $\(Expr(count).latex)$ to get $\(name)$."
        let share = body.variables.isEmpty ? tidy(.quotient(body, Expr(count))) : count.isInteger && !count.isNegative ? .quotient(body, Expr(count)) : .multiply([Expr(part), body]).neat
        return .wrong(Mistake(.oneSided, hint, weight: 6), correction: "\(name)=" + Expr.total([share] + constants).latex)
    }

    // MARK: Steps

    /// `u = x^{2}+1` for `u` and `x`
    func inner(_ u: String, of x: String) -> Expr? {
        guard let g = state.scope.values[u], g.depends(on: x), !g.depends(on: u), !g.usesCalculus else { return nil }
        return g
    }

    /// A step that changes the variable, or that comes after one. `nil` leaves the step to the usual rules.
    mutating func transformed(_ strand: Strand<Expr>, _ new: Expr, isCertain: Bool) -> Finding? {
        let old = strand.written
        guard old.hasIntegral || new.hasIntegral || state.integration.isOpen || state.integration.origin != nil && !state.scope.values.isEmpty else { return nil }
        if let finding = answer(strand, new, isCertain) { return finding }
        if let found = identity.movedOut(old, new) { return fail(strand, new, found) }
        // The bounds may be left out on the way, or put back in.
        if old.hasIndefiniteIntegral != new.hasIndefiniteIntegral, old.contains(where: \.hasBounds) || new.contains(where: \.hasBounds) { return undecided(new) }
        guard let x = old.integralLetter ?? state.integration.origin?.integralLetter else { return nil }
        if let finding = returned(strand, new) { return finding }
        // With a slip further up, = \frac{\cos^{4}x}{4}+C can still follow from \int u^{3}\,du.
        func isPartner(_ name: String) -> Bool { name != x && (inner(name, of: x) != nil || inner(x, of: name) != nil) }
        let u = new.integralLetter ?? old.variables.first { $0 != x && inner($0, of: x) != nil } ?? (strand.fault != nil && old.hasIndefiniteIntegral ? new.variables.sorted().first(where: isPartner) : nil) ?? x
        if u == x { return consistent(strand, new, x) }
        let isDefinite = old.contains(where: \.hasBounds) && new.contains(where: \.hasBounds), isKnown = inner(u, of: x) != nil || inner(x, of: u) != nil
        if isDefinite {
            let verdict = identity.compare(old, new, explains: false)
            if verdict == .equal { return nil }
            if !isKnown { guard case .different = verdict else { return nil } }
        }
        if !isKnown, let g = guessed(isDefinite ? old.unbounded : old, isDefinite ? new.unbounded : new, x, allowsFactor: isDefinite) { state.scope.values[u] = g }
        let limits = isDefinite ? self.limits(old, new, x, u) : .fitting
        if case .wrong(let mistake) = limits { return fail(strand, new, mistake) }
        guard inner(u, of: x) != nil || inner(x, of: u) != nil else { return isDefinite || !old.hasIntegral && !new.hasIntegral ? nil : undecided(new) }
        let before = isDefinite ? old.unbounded : old, after = isDefinite ? limits == .swapped ? new.swapped.unbounded : new.unbounded : new
        guard let (p, q) = together(before, after, x, u, asWritten: false) else { return nil }
        // Both without integrals, and nothing to put in
        if p == old, q == new { return nil }
        // \int_{0}^{\infty}ke^{-x}\,dx = 1 asks for k.
        if q.variables.isEmpty, !p.variables.isEmpty { return nil }
        switch identity.compare(p, q, explains: false) {
        case .equal, .partly:
            if limits == .unknown { return undecided(new) }
            state.expression = Strand(written: new, truth: strand.truth, fault: strand.fault, line: line)
            return .correct(follows: strand.fault)
        case .missingConstant: return nil
        case .different:
            if let truth = strand.truth, let (r, s) = together(isDefinite ? truth.unbounded : truth, after, x, u, asWritten: false), identity.compare(r, s, explains: false).isEqual {
                state.expression = Strand(written: new, line: line)
                return .correct()
            }
            // It fits the du that stands on the page, although that was wrong.
            if let fault = state.integration.slopes[u]?.fault ?? state.integration.slopes[x]?.fault, let (r, s) = together(before, after, x, u, asWritten: true), identity.compare(r, s, explains: false).isEqual {
                state.expression = Strand(written: new, truth: strand.truth ?? old, fault: strand.fault ?? fault, line: line)
                return .correct(follows: strand.fault ?? fault)
            }
            if state.integration.hasSlip { return undecided(new) }
            if limits == .swapped, let (r, s) = together(before, new.unbounded, x, u, asWritten: false), identity.compare(r, s, explains: false).isEqual, let diagnosis = turned(old, new, x, u) { return fail(strand, new, diagnosis) }
            let diagnosis = substitution(old, new, p, q, x, u)
            let result = finding(.different(diagnosis), p, q, isCertain: isCertain)
            guard case .wrong(let mistake, _, _) = result, isCertain || mistake.weight >= 3 else { return undecided(new) }
            return fail(strand, new, diagnosis)
        default: return undecided(new)
        }
    }

    /// What `u` is in `\int \sin^{3}x\cos x\,dx = \int u^{3}\,du`, if nobody says so: a part of the first integrand that fits, maybe up to a number in front.
    private func guessed(_ old: Expr, _ new: Expr, _ x: String, allowsFactor: Bool) -> Expr? {
        /// `a` and its letter for `k\int a\,dx`, with the factor put inside
        func inside(_ e: Expr) -> (Expr, String)? {
            guard e.terms.count == 1, case .integral(let a, let x, nil, nil)? = e.firstIntegral, !a.usesCalculus else { return nil }
            let factor = e.map { $0 == e.firstIntegral ? .one : $0 }
            return factor.usesCalculus || factor.depends(on: x) ? nil : (.multiply([factor, a]), x)
        }
        guard let (a, letter) = inside(old), letter == x, let (b, u) = inside(new), u != x, !a.depends(on: u), !b.depends(on: x) else { return nil }
        var parts: [Expr] = []
        a.visit { if $0.name == nil, $0 != a, $0.depends(on: x), !parts.contains($0), parts.count < 8 { parts.append($0) } }
        func inX(_ g: Expr) -> Expr { .multiply([b.replacing(u, with: g), g.differentiated(by: x)]) }
        if let g = parts.first(where: { budget.check() && Compare.values(a, inX($0)).isEqual }) { return g }
        guard allowsFactor else { return nil }
        return parts.first { g in budget.check() && algebra.form(.quotient(inX(g), a))?.constant?.isZero == false }
    }

    /// `= \frac{\sin^{4}x}{4}+C` below `\int u^{3}\,du`: the answer to the integral in x, straight from one in u.
    private mutating func returned(_ strand: Strand<Expr>, _ new: Expr) -> Finding? {
        guard strand.fault == nil, !state.integration.isOpen, !state.integration.hasSlip, let origin = state.integration.origin, origin.hasIndefiniteIntegral, let x = origin.integralLetter, !new.hasIntegral, new.depends(on: x), !strand.written.depends(on: x),
              strand.written.variables.contains(where: { inner($0, of: x) != nil || inner(x, of: $0) != nil }), new.variables.subtracting(origin.variables).allSatisfy(Expr.isConstantOfIntegration) else { return nil }
        let verdict = identity.compare(origin, new)
        switch verdict {
        case .equal, .partly:
            state.expression = Strand(written: new, line: line)
            return .correct()
        case .missingConstant:
            state.expression = Strand(written: new + .variable("C"), line: line)
            return state.hasBounds ? .correct() : finding(verdict, origin, new, isCertain: true)
        case .different(let diagnosis?): return fail(strand, new, diagnosis)
        default: return nil
        }
    }

    private mutating func undecided(_ new: Expr) -> Finding {
        state.expression = Strand(written: new, line: line)
        state.integration.isOpen = true
        return .silent
    }

    private mutating func fail(_ strand: Strand<Expr>, _ new: Expr, _ diagnosis: Diagnosis) -> Finding {
        state.expression = Strand(written: new, truth: strand.truth ?? strand.written, fault: strand.fault ?? line, line: line)
        return .wrong(diagnosis.mistake, correction: diagnosis.correction ?? diagnosis.right?.latex, follows: strand.fault)
    }

    /// An answer in the first variable, or a number for an integral with bounds, after a step that could not be followed.
    private mutating func answer(_ strand: Strand<Expr>, _ new: Expr, _ isCertain: Bool) -> Finding? {
        guard state.integration.isOpen, !state.integration.hasSlip, strand.fault == nil, let origin = state.integration.origin, origin != strand.written, let x = origin.integralLetter else { return nil }
        let isDefinite = origin.contains(where: \.hasBounds)
        let others = new.variables.subtracting(origin.variables).filter { !Expr.isConstantOfIntegration($0) }
        guard others.isEmpty, !new.hasIndefiniteIntegral || !isDefinite && new.integralLetter == x, isDefinite || new.depends(on: x) else { return nil }
        let verdict = measure(origin, new)
        switch verdict {
        case .equal, .missingConstant:
            state.integration.isOpen = false
            let isComplete = verdict == .equal || state.hasBounds
            state.expression = Strand(written: isComplete ? new : new + .variable("C"), line: line)
            return isComplete ? .correct() : finding(verdict, origin, new, isCertain: true)
        case .different(let diagnosis):
            // The slip may be in this very step.
            if !strand.written.hasOpenPart, strand.written.variables.subtracting(origin.variables).allSatisfy(Expr.isConstantOfIntegration), strand.written.integralLetter ?? x == x, strand.written.hasIndefiniteIntegral || !new.hasIndefiniteIntegral { return nil }
            let result = finding(verdict, origin, new, isCertain: isCertain)
            guard case .wrong(let mistake, let correction, _) = result, isCertain || mistake.weight >= 3 else { return nil }
            state.integration.isOpen = false
            state.expression = Strand(written: new, truth: diagnosis?.right ?? origin, fault: line, line: line)
            return .wrong(mistake, correction: correction)
        default: return nil
        }
    }

    /// Both expressions with one variable: `\int u^{3}\,du` becomes `\int (x^{2}+1)^{3}\cdot 2x\,dx`.
    private func together(_ old: Expr, _ new: Expr, _ x: String, _ u: String, asWritten: Bool) -> (Expr, Expr)? {
        func slope(_ name: String, _ by: String, _ g: Expr) -> Expr { asWritten ? state.integration.slopes[name]?.value ?? g.differentiated(by: by) : g.differentiated(by: by) }
        if let g = inner(u, of: x) {
            let k = slope(u, x, g)
            return k.isUndefined ? nil : (old.changing(u, to: g, by: x, k), new.changing(u, to: g, by: x, k))
        }
        guard let h = inner(x, of: u) else { return nil }
        let k = slope(x, u, h)
        return k.isUndefined ? nil : (old.changing(x, to: h, by: u, k), new.changing(x, to: h, by: u, k))
    }

    /// The step fits what `u`, `v` and their derivatives are on this page, one of which is wrong: `uv-\int v\,du`.
    private mutating func consistent(_ strand: Strand<Expr>, _ new: Expr, _ x: String) -> Finding? {
        guard new.hasIntegral, strand.fault == nil, state.integration.slopes.contains(where: { $0.value.fault != nil }) else { return nil }
        guard identity.compare(strand.written, new, explains: false) != .equal else { return nil }
        let names = state.integration.slopes.filter { $0.value.x == x }.map(\.key), others = state.scope.values.filter { $0.value.depends(on: x) }.map(\.key)
        for v in names {
            guard let g = known(v, x) else { continue }
            for u in Set(names + others) where u != v {
                guard let f = known(u, x), let fault = [v, u].compactMap({ state.integration.slopes[$0]?.fault }).max() else { continue }
                let slope = state.integration.slopes[u]?.value ?? f.differentiated(by: x), whole = Expr.product([f, g]) - .integral(.product([g, slope]), by: x, from: nil, to: nil)
                guard identity.compare(whole, new.unbounded, explains: false).isEqual else { continue }
                state.expression = Strand(written: new, truth: strand.written, fault: fault, line: line)
                return .correct(follows: fault)
            }
        }
        return nil
    }

    /// `u = x` or `u(x) = x`
    func known(_ name: String, _ x: String) -> Expr? {
        if let value = state.scope.values[name], !value.depends(on: name) { return value }
        guard let f = state.scope.functions[name], f.parameters == [x] else { return nil }
        return f.body
    }

    // MARK: Why it is wrong

    /// How the bounds of a new integral go with the substitution.
    private enum Limits: Equatable {
        case fitting, swapped, unknown
        case wrong(Diagnosis)
    }

    /// `u = g(x)` at a bound. `nil` if that depends on a sign that is not known, as for `u = ax` at `\infty`.
    private func image(_ g: Expr, _ x: String, _ p: Expr) -> Expr? {
        let value = tidy(g.replacing(x, with: p))
        if !p.isInfinite, !value.isUndefined { return value }
        guard g.variables == [x], p.variables.isEmpty else { return nil }
        var env = Env()
        let limit = Expr.evaluated(g, by: x, from: nil, to: p).lanes(&env).v[0]
        return limit.isNaN ? nil : limit.isInfinite ? limit > 0 ? .infinity : .negative(.infinity) : Solver.written(limit)
    }

    private func limits(_ old: Expr, _ new: Expr, _ x: String, _ u: String) -> Limits {
        guard case .integral(_, _, let p?, let q?)? = old.firstIntegral, case .integral(let b, _, let r?, let s?)? = new.firstIntegral else { return .fitting }
        // \int_{0}^{u}e^{s}\,ds with u = x^{2} from above
        let values = state.scope.values.filter { name, value in name != x && name != u && !value.depends(on: name) }
        func isSame(_ a: Expr, _ b: Expr) -> Bool { a == b || identity.compare(a.replacing(values), b.replacing(values), explains: false).isEqual }
        let isKept = isSame(p, r) && isSame(q, s)
        /// For bounds of u that `u = g` gives, and what is wrong if they are not there.
        func compared(_ g: Expr) -> Limits {
            guard let lower = image(g, x, p), let upper = image(g, x, q) else { return .unknown }
            if isSame(lower, r), isSame(upper, s) { return .fitting }
            if isSame(lower, s), isSame(upper, r) { return .swapped }
            let right = new.map { node in if case .integral(b, u, r, s) = node { return .integral(b, by: u, from: lower, to: upper) } else { return node } }
            let correction = identity.compare(old, right, explains: false).isEqual ? right.latex : nil
            if isKept { return .wrong(Diagnosis(mistake: Mistake(.boundsNotChanged, "These bounds are still values of \(Expr.variable(x).inline). Put them into $\(u)=\(g.latex)$ to get the bounds for \(Expr.variable(u).inline).", weight: 6), correction: correction)) }
            let isLower = !isSame(lower, r), at = isLower ? p : q, value = isLower ? lower : upper
            return .wrong(Diagnosis(mistake: Mistake(.boundsNotChanged, "Check the \(isLower ? "lower" : "upper") bound: for $\(x)=\(at.latex)$, $\(u)=\(g.latex)$ is \(value.inline).", weight: 6), correction: correction))
        }
        if let g = inner(u, of: x) { return compared(g) }
        if let h = inner(x, of: u) {
            guard let lower = image(h, u, r), let upper = image(h, u, s) else { return .unknown }
            if isSame(lower, p), isSame(upper, q) { return .fitting }
            if isSame(lower, q), isSame(upper, p) { return .swapped }
            if isKept { return .wrong(Diagnosis(mistake: Mistake(.boundsNotChanged, "These bounds are still values of \(Expr.variable(x).inline). Which values of \(Expr.variable(u).inline) give them in $\(x)=\(h.latex)$?", weight: 6))) }
            let isLower = !isSame(lower, p), at = isLower ? r : s, value = isLower ? lower : upper, wanted = isLower ? p : q
            return .wrong(Diagnosis(mistake: Mistake(.boundsNotChanged, "Check the \(isLower ? "lower" : "upper") bound: for $\(u)=\(at.latex)$, $\(x)=\(h.latex)$ is \(value.inline), not \(wanted.inline).", weight: 6)))
        }
        return .fitting
    }

    /// `-\int_{0}^{1}u^{5}\,du` for `u = 1-x`: the minus sign is there, and the bounds have changed places as well.
    private func turned(_ old: Expr, _ new: Expr, _ x: String, _ u: String) -> Diagnosis? {
        guard case .integral(_, _, let p?, _)? = old.firstIntegral, case .integral(_, _, let r?, let s?)? = new.firstIntegral else { return nil }
        let right = new.map { node in if case .integral(let b, u, r, s) = node { return .integral(b, by: u, from: s, to: r) } else { return node } }
        return Diagnosis(mistake: Mistake(.boundsSwapped, "The lower bound $\(x)=\(p.latex)$ belongs to $\(u)=\(s.latex)$. So the integral in \(Expr.variable(u).inline) goes from \(s.inline) to \(r.inline).", weight: 6), correction: right.latex, right: right)
    }

    /// `p` and `q` are the two sides with one variable.
    private func substitution(_ old: Expr, _ new: Expr, _ p: Expr, _ q: Expr, _ x: String, _ u: String) -> Diagnosis {
        if !new.hasIntegral || new.integralLetter == old.integralLetter, case .different(let found?) = identity.compare(p, q), found.mistake.weight >= 2 || found.correction != nil { return found }
        let isForward = inner(u, of: x) != nil, (w, z) = isForward ? (u, x) : (x, u)
        let g = inner(w, of: z)!, slope = shorter(g.differentiated(by: z)), rule = "$\(w)=\(g.latex)$ gives $d\(w)=\(Expr.multiply([slope]).withDifferential(z))$"
        guard new.hasIntegral else {
            return Diagnosis(mistake: Mistake(.substitution, "Put $\(u)=\(g.latex)$ back in: this gives \(short(p).inline).", weight: 3), right: short(p))
        }
        let a = p.differentiated(by: z), b = q.differentiated(by: z)
        if let ratio = algebra.form(.quotient(a, b))?.constant, !ratio.isZero {
            let right = scaled(new, ratio)
            return Diagnosis(mistake: Mistake(.integralFactor, "\(rule). Check the factor in front.", weight: 4), correction: right.latex, right: right)
        }
        return Diagnosis(mistake: Mistake(.substitution, "\(rule). Replace every \(Expr.variable(x).inline) and \(Expr.variable("d" + x).inline) with that.", weight: 3))
    }

    private func short(_ e: Expr) -> Expr { e.hasIntegral ? e : tidy(e) }

    /// The integral with another factor in front: `\frac{1}{2}\int u^{3}\,du`.
    private func scaled(_ e: Expr, _ ratio: Rational) -> Expr {
        let (isNegative, size) = e.unsigned
        var factor = isNegative ? -ratio : ratio, rest: [Expr] = []
        for part in size.factors {
            if let value = part.rational { factor = factor * value; continue }
            // \int 3t^{5}\,dt
            if case .integral(.product(let all), let x, nil, nil) = part, let value = all[0].rational {
                factor = factor * value
                rest.append(.integral(.times(Array(all.dropFirst())), by: x, from: nil, to: nil))
            } else { rest.append(part) }
        }
        let front = Expr(factor.magnitude), whole = Expr.times((front.isOne ? [] : [front]) + rest)
        return factor.isNegative ? .negative(whole) : whole
    }
}

extension Judge {
    /// `\int_{1}^{2}2x\,dx = k` asks for k, but nobody means `3+C` as an equation.
    func asksForLetter(_ left: Expr, _ right: Expr) -> Bool {
        guard left.variables.isEmpty, !right.variables.isEmpty, !right.hasMatrix, left.contains(where: \.hasBounds), !left.hasOpenPart, !right.hasOpenPart else { return false }
        var letters: Set<String> = []
        left.visit { node in
            switch node {
            case .integral(_, let x, _, _), .evaluated(_, let x, _, _): letters.insert(x)
            default: break
            }
        }
        return right.variables.isDisjoint(with: letters) && (right.terms.count < 2 || !right.terms.contains { $0.name.map { Expr.isConstantOfIntegration($0) && $0 != "k" } == true })
    }

    /// `[x^{3}+k]_{0}^{2} = 14` or `8+k = 14` after `\int_{0}^{2}(3x^{2}+k)dx = 14`: the slip is in the integral, not in the equation.
    mutating func bracket(_ new: Claim, _ current: Strand<Claim>, _ step: Step) -> Finding? {
        guard let old = state.integration.equation, old.line == current.line, let chain = step.claim.chain, chain.isEquation, chain.sides.count == 2 else { return nil }
        let hasBracket = chain.exprs.map { side in side.contains { if case .evaluated(_, _, _?, _) = $0 { return true } else { return false } } }
        guard let i = hasBracket.firstIndex(of: true) ?? old.written.exprs.firstIndex(where: { $0.contains(where: \.hasBounds) }), old.written.exprs[1 - i] == chain.exprs[1 - i],
              hasBracket[i] || !isSolved(new) && !chain.exprs[i].usesCalculus && !chain.exprs[i].variables.isDisjoint(with: old.written.exprs[i].variables),
              case .different(var found?) = identity.compare(old.written.exprs[i], chain.exprs[i]), found.isExplained || !hasBracket[i] else { return nil }
        if !found.isExplained || found.mistake.weight < 2, let value = identity.result(old.written.exprs[i]) {
            found.mistake = Mistake(.integral, "Work out \(old.written.exprs[i].inline) again: it is \(value.inline), not \(chain.exprs[i].inline).", weight: 3)
        }
        let right = correction(found, old.written.exprs[i], chain.exprs[i]), value = chain.exprs[1 - i].latex
        fail(new, current)
        return .wrong(found.mistake, correction: right.map { i == 0 ? $0 + "=" + value : value + "=" + $0 }, follows: current.fault)
    }
}

extension Expr {
    var firstIntegral: Expr? {
        if case .integral = self { return self }
        for child in children { if let found = child.firstIntegral { return found } }
        return nil
    }

    var hasIntegral: Bool { firstIntegral != nil }

    /// The letter behind the `d` of the first integral.
    var integralLetter: String? { if case .integral(_, let x, _, _)? = firstIntegral { return x } else { return nil } }

    /// Every integral without its bounds.
    var unbounded: Expr { map { if case .integral(let a, let x, _?, _) = $0 { return .integral(a, by: x, from: nil, to: nil) } else { return $0 } } }

    /// Integrals with bounds the other way round: `-\int_{b}^{a}` for `\int_{a}^{b}`.
    fileprivate var swapped: Expr { map { if case .integral(let a, let x, let from?, let to?) = $0 { return .negative(.integral(a, by: x, from: to, to: from)) } else { return $0 } } }

    /// `2x\,dx`
    func withDifferential(_ x: String) -> String { isOne ? "d\(x)" : self == .minusOne ? "-d\(x)" : terms.count > 1 ? "\\left(\(latex)\\right)\\,d\(x)" : "\(latex)\\,d\(x)" }

    /// Integrals in `u` as integrals in `x`, and `u` itself by its formula. `slope` is `\frac{du}{dx}`.
    fileprivate func changing(_ u: String, to g: Expr, by x: String, _ slope: Expr) -> Expr {
        switch self {
        case .integral(let a, u, nil, nil): return .integral(.multiply([a.replacing(u, with: g), slope]), by: x, from: nil, to: nil)
        case .variable(u): return g
        default:
            let children = children
            return children.isEmpty ? self : with(children.map { $0.changing(u, to: g, by: x, slope) })
        }
    }
}
