import Foundation

/// Equations with sine, cosine and tangent. Their solutions repeat, with or without a counter in what the student writes.
extension Judge {
    private func isAngular(_ claim: Claim) -> Bool {
        if claim.contains(where: { (e: Expr) in if case .function(let name, _) = e { return name.isTrigonometric } else { return false } }) { return true }
        // In 3x+2z = 9 nothing is counted.
        return Cycles.hasCounter(claim) && claim.chains.allSatisfy { chain in
            chain.exprs.contains { !$0.variables.isDisjoint(with: Cycles.counters) && ($0.variables.isSubset(of: Cycles.counters) || $0.contains { if case .degrees = $0 { return true } else { return $0 == .pi } }) }
        }
    }

    func cycle(_ claim: Claim, _ x: String) -> Cycle? { claim == .noSolution ? Cycle(period: 2 * .pi, roots: []) : isAngular(claim) ? Cycles(x: x).cycle(claim) : nil }

    /// `\cos x = 2` or `x^{2} = -4`: no number solves it.
    func isHopeless(_ claim: Claim) -> Bool {
        guard let x = single(claim) else { return false }
        return cycle(claim, x)?.roots.isEmpty ?? (region(x).stretches(claim)?.isEmpty == true)
    }

    /// Compares all solutions of two lines, if both of them have solutions that repeat.
    func cycleFit(_ old: Claim, _ new: Claim) -> Fit? {
        guard isAngular(old), let x = angle(old, new), let a = cycle(old, x), let b = cycle(new, x), let result = a.compare(b) else { return nil }
        // \sin x = 1.5 and \sin x = 2.5: neither has a solution, but they are not the same.
        if a.roots.isEmpty, b.roots.isEmpty, new != .noSolution, old != .noSolution, kernelFit(old, new, x) == .different { return .different }
        if result.missing.isEmpty { return result.extra.isEmpty ? .same : result.shared == 0 ? .different : .wider([]) }
        return result.extra.isEmpty && result.shared > 0 ? .narrower([]) : .different
    }

    /// The unknown, which is not one of the letters that count.
    func angle(_ old: Claim, _ new: Claim) -> String? {
        let names = old.variables.union(new.variables)
        if names.count == 1 { return names.first }
        let rest = names.subtracting(Cycles.counters)
        guard names.count <= 3, rest.count == 1 else { return nil }
        // In \sin(kL) the k counts nothing.
        let hasFactor = (old.exprs + new.exprs).contains { $0.contains { if case .function(let name, let u) = $0, name.isTrigonometric { return u.terms.contains { $0.variables.count > 1 } } else { return false } } }
        return hasFactor ? nil : rest.first
    }

    // MARK: Values without a counter

    /// Angles as numbers, with the error of their digits. `isDegrees` if the degree sign was left out.
    func numbers(_ values: [Expr], isDegrees: Bool, for cycle: Cycle? = nil) -> [(value: Double, error: Double)] {
        let found = values.flatMap(\.branches).map { value -> (value: Double, error: Double) in
            var env = Env()
            env.rough = value.decimals
            let e = isDegrees ? Expr.degrees(value) : value, v = e.lanes(&env)
            // 37^{\circ} for 36.87^{\circ}
            let isWhole = !value.hasDecimals && e.contains { if case .degrees = $0 { return true } else { return false } }
            return (v.v[0], isWhole ? -.pi / 360 : value.hasDecimals ? v.e[0] * 1.02 : 0)
        }
        return cycle.map { all in found.map { uncut($0, all) } } ?? found
    }

    /// `45.5^{\circ}` for `45.57^{\circ}` is cut off, not rounded. The middle of all values that start like this stands for it.
    private func uncut(_ number: (value: Double, error: Double), _ cycle: Cycle) -> (value: Double, error: Double) {
        let middle = (value: number.value + (number.value < 0 ? -number.error : number.error), error: number.error)
        return number.error > 0 && number.error <= 0.025 * abs(number.value) && !solves(number, cycle) && solves(middle, cycle) ? middle : number
    }

    private func cutNote(_ values: [Expr], _ found: [(value: Double, error: Double)], isDegrees: Bool, _ cycle: Cycle) -> String? {
        for (value, (number, plain)) in zip(values.flatMap(\.branches), zip(found, numbers(values, isDegrees: isDegrees))) where number.value != plain.value {
            let roots = cycle.roots.map { $0 + ((number.value - $0) / cycle.period).rounded() * cycle.period }
            guard let root = roots.min(by: { abs($0 - number.value) < abs($1 - number.value) }), let right = Rounding.rounded(isDegrees ? root * 180 / .pi : root, like: value) else { return nil }
            return "\(value.inline) \(Rounding.cutText) Rounded, it is \(right.inline)."
        }
        return nil
    }

    func solves(_ number: (value: Double, error: Double), _ cycle: Cycle) -> Bool {
        if cycle.contains(number.value, within: max(0, number.error)) { return true }
        // Whole degrees are only rounded if the angle is not a whole number itself.
        return number.error < 0 && cycle.roots.contains { root in
            let degrees = root * 180 / .pi
            return abs(degrees - degrees.rounded()) >= 1e-4 && Cycle(period: cycle.period, roots: [root]).contains(number.value, within: -number.error)
        }
    }

    /// The solutions that lie in the interval given for them, or `nil` without such an interval.
    func inside(_ cycle: Cycle, _ x: String) -> (roots: [Double], isDegrees: Bool)? {
        let bounds = state.bounds.restrictions.filter { single($0) == x }
        guard !bounds.isEmpty, let stretches = region(x).stretches(.all(bounds)), let low = stretches.first, let high = stretches.last else { return nil }
        func end(_ stretch: Stretch, _ isLow: Bool) -> Double? {
            switch stretch {
            case .point(let root): return root.value
            case .open(let a, let b): return isLow ? a?.value : b?.value
            }
        }
        guard let from = end(low, true), let to = end(high, false), to > from else { return nil }
        // 0 \leq x \leq 360 without the sign for degrees
        let isDegrees = cycle.period < 7 && max(abs(from), abs(to)) >= 90 && !bounds.contains { $0.contains { (e: Expr) in if case .degrees = e { return true } else { return e == .pi } } }
        let unit = isDegrees ? .pi / 180 : 1.0
        guard (to - from) * unit / cycle.period < 60, max(abs(from), abs(to)) * unit / cycle.period < 1e9 else { return nil }
        var result: [Double] = []
        let slack = cycle.slack
        /// The end of the interval instead of a value right next to it.
        func near(_ value: Double) -> Double { [from, to].first { abs($0 - value) < slack } ?? value }
        for k in Int(clamped: (from * unit / cycle.period).rounded(.down)) - 1...Int(clamped: (to * unit / cycle.period).rounded(.up)) + 1 {
            for root in cycle.roots {
                let value = root + Double(k) * cycle.period
                if value >= from * unit - slack, value <= to * unit + slack, bounds.allSatisfy({ region(x).holds($0, at: near(value / unit)) }) { result.append(value) }
            }
        }
        return (result, isDegrees)
    }

    /// The values that a line gives for `x`: `x = 30^{\circ}, 150^{\circ}` and also `2x = 60^{\circ}`.
    private func listed(_ new: Claim, _ x: String) -> [Expr]? {
        switch new {
        case .chain(let chain):
            guard chain.sides.count == 2, chain.relations[0].claimsEquality, chain.variables == [x], let l = chain.left?.expr, let r = chain.right?.expr else { return nil }
            if l.name == x, r.variables.isEmpty { return [r] }
            // 2x-\frac{\pi}{3} = \frac{\pi}{2}
            guard r.variables.isEmpty, !Cycles.isWave([l], x), let f = algebra.form(l), f.isPolynomial, case let c = f.top.coefficients(in: algebra.atom(.variable(x))), c.count == 2, !algebra.expr(c[1]).depends(on: x), !algebra.expr(c[0]).depends(on: x) else { return nil }
            return [.quotient(r - algebra.expr(c[0]), algebra.expr(c[1]))]
        case .any(let all):
            let parts = all.map { listed($0, x) }
            return parts.contains { $0 == nil } ? nil : parts.flatMap { $0! }
        case .member(let side, .finite(let all), false): return side.expr.name == x ? all : nil
        case .solutionSet(.finite(let all)): return all
        default: return nil
        }
    }

    /// Single angles after an equation with sine and the like: right or wrong, and all of them or not if an interval was given.
    mutating func angles(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard let x = angle(current.written, new), let values = listed(new, x), !values.isEmpty, values.variables.isEmpty, ([current] + state.trail.claims).contains(where: { isAngular($0.written) }) else { return nil }
        var first: (old: Strand<Claim>, cycle: Cycle)?
        for old in [current] + shortened(current) + state.trail.claims.reversed() {
            guard let seen = view(old.written, x), let cycle = cycle(seen, x) else { continue }
            if first == nil { first = (Strand(written: seen, truth: old.truth, fault: old.fault, line: old.line), cycle) }
            for isDegrees in [false, true] {
                let found = numbers(values, isDegrees: isDegrees, for: cycle)
                guard found.allSatisfy({ solves($0, cycle) }) else { continue }
                // Only a number above a full turn looks like degrees.
                if isDegrees, !values.contains(where: { $0.rational.map { $0.magnitude > 1 } ?? false }) { continue }
                let finding = right(new, values, found, isDegrees, old, cycle, x)
                if case .correct(nil, let follows) = finding { return .correct(note: cutNote(values, found, isDegrees: isDegrees, cycle), follows: follows) }
                return finding
            }
        }
        guard let (old, cycle) = first else { return nil }
        return wrong(new, values, old, cycle, x)
    }

    /// `x = \frac{\pi}{4}` from `2x = \frac{\pi}{2}` solves `\sin 2x = 1`, but the interval may hold more solutions.
    mutating func anglesLeft(_ new: Claim, _ current: Strand<Claim>, _ x: String) -> Finding? {
        guard current.fault == nil, isSolved(new), !isSolved(current.written), !isAngular(current.written), let values = listed(new, x), values.variables.isEmpty else { return nil }
        for old in state.trail.claims.reversed() {
            guard let seen = view(old.written, x), let cycle = cycle(seen, x) else { continue }
            let found = numbers(values, isDegrees: false, for: cycle)
            guard old.fault == nil, inside(cycle, x) != nil, found.allSatisfy({ solves($0, cycle) }) else { return nil }
            return right(new, values, found, false, Strand(written: seen, truth: old.truth, line: old.line), cycle, x)
        }
        return nil
    }

    /// `x+\frac{\pi}{6} = \frac{5\pi}{6}` after `x+\frac{\pi}{6} = \frac{\pi}{6}` was worked out: the second angle of `\sin(x+\frac{\pi}{6}) = \frac{1}{2}`.
    mutating func anotherAngle(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard let x = single(new), case .chain(let chain) = new, chain.isEquation, chain.solvedName == nil, listed(new, x) != nil, current.fault == nil,
              state.trail.claims.contains(where: { $0.written.chain?.exprs.first == chain.exprs[0] && listed($0.written, x) != nil }), state.trail.claims.contains(where: { isAngular($0.written) }) else { return nil }
        return angles(new, current)
    }

    /// The equation with sine and the like that `x = 15^{\circ}+60^{\circ}n` goes back to, if only `3x = 45^{\circ}` stands in between.
    func waveAbove(_ new: Claim, _ current: Strand<Claim>) -> Strand<Claim>? {
        guard current.fault == nil, Cycles.hasCounter(new), !isAngular(current.written), let x = angle(current.written, new), new.variables != [x], cycle(new, x) != nil else { return nil }
        return state.trail.claims.last { $0.fault == nil && $0.written.variables == [x] && isAngular($0.written) && cycle($0.written, x) != nil }
    }

    /// `2x = x+30^{\circ}` from `\sin 2x = \sin(x+30^{\circ})`: two angles with the same sine need not be the same.
    mutating func sameFunction(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard current.fault == nil, let a = current.written.chain, let b = new.chain, a.isEquation, b.isEquation, case .function(let name, let u) = a.exprs[0], case .function(name, let v) = a.exprs[1], [.sin, .cos, .tan].contains(name),
              let x = single(new), u.depends(on: x), v.depends(on: x), Solver.isMultiple(Chain(u, .equal, v), b), let cycle = cycle(current.written, x) else { return nil }
        let found = solver.solve(b.exprs[0], b.exprs[1], for: x).roots.map(\.value), interval = inside(cycle, x)
        advance(new, current)
        if let (all, isPlain) = interval, all.allSatisfy({ value in found.contains { abs((isPlain ? $0 * .pi / 180 : $0) - value) < cycle.slack } }) { return .correct() }
        guard interval != nil || x == "x" else { return .silent }
        let rule: [MathFunction: String] = [.sin: "$\\sin$ is the same for $u$ and $180^{\\circ}-u$", .cos: "$\\cos$ is the same for $u$ and $-u$"]
        state.pending.append(.init(line: line, x: x, values: [], parent: current.written, parts: [new]))
        return .incomplete(Mistake(.lostSolution, (rule[name].map { "\($0), and it repeats" } ?? "$\\\(name.rawValue)$ repeats") + " after every full turn, so there are more solutions."))
    }

    private mutating func right(_ new: Claim, _ values: [Expr], _ found: [(value: Double, error: Double)], _ isDegrees: Bool, _ old: Strand<Claim>, _ cycle: Cycle, _ x: String) -> Finding {
        let isWhole = found.count > 1 && cycle.roots.allSatisfy { root in found.contains { Cycle(period: cycle.period, roots: [root]).contains($0.value, within: abs($0.error)) } }
        if !isSolved(new) {
            // 2x = 60^{\circ}: the working goes on with it.
            advance(new, old)
            return isWhole ? .correct(follows: old.fault) : .silent
        }
        note(solution: new)
        state.trail.isAnswered = true
        let sign: String? = isDegrees ? "Write the degree sign: \(Expr.degrees(values[0]).inline)." : nil
        let slack = cycle.slack
        func isListed(_ value: Double) -> Bool { found.contains { abs($0.value - value) <= max(2 * slack, abs($0.error)) } }
        if let (all, isPlain) = inside(cycle, x) {
            if let outer = zip(found, values.flatMap(\.branches)).first(where: { number, _ in !all.contains { abs($0 - number.value) <= max(2 * slack, abs(number.error)) } }) {
                // -41.8^{\circ} from the calculator leads to the angles between 0^{\circ} and 360^{\circ}.
                if found.count == 1, !all.isEmpty, state.trail.angles.isEmpty, abs(found[0].value) <= .pi + 1e-6 {
                    state.pending.append(.init(line: line, x: x, values: all, parent: old.written, isListed: true, isOutside: true))
                    return .incomplete(Mistake(.lostSolution, "$\(x)=\(outer.1.latex)$ solves the equation, but it is not in the interval that was given. Use it to find the angles that are."), correction: written(all, x, isDegrees || isPlain || usesDegrees(new)))
                }
                return .wrong(Mistake(.extraneousSolution, "$\(x)=\(outer.1.latex)$ solves the equation, but it is not in the interval that was given."), correction: written(all, x, isDegrees || isPlain || usesDegrees(new)))
            }
            for i in state.pending.indices.reversed() where state.pending[i].x == x && state.pending[i].isListed {
                state.pending[i].values.removeAll(where: isListed)
                if state.pending[i].values.isEmpty || state.pending[i].isOutside { cleared.insert(state.pending.remove(at: i).line) }
            }
            var missing = all.filter { !isListed($0) }
            // Found on lines of their own
            for part in state.trail.angles { missing.removeAll { abs($0 - part) <= 1e4 * slack } }
            state.trail.angles += found.map(\.value)
            settleAngles(x)
            if missing.isEmpty { return .correct(note: sign, follows: old.fault) }
            state.pending.append(.init(line: line, x: x, values: missing, parent: old.written, isListed: true))
            return .incomplete(Mistake(.lostSolution, missing.count == 1 ? "There is one more solution in the interval that was given." : "There are more solutions in the interval that was given."), correction: written(all, x, isDegrees || isPlain || usesDegrees(new)))
        }
        if let sign { return .correct(note: sign, follows: old.fault) }
        // Without an interval, everything within one period is a full answer. A triangle has only one such angle, but an unknown x may have more.
        state.trail.angles += found.map(\.value)
        return isWhole || values.allSatisfy({ $0.unsigned.1.isDegrees && (x != "x" || $0.hasDecimals) || $0.hasTrigonometry }) ? .correct(follows: old.fault) : .silent
    }

    /// `2\sin x-1 = 0` below `\cos x(2\sin x-1) = 0` lacks nothing once the angles of both factors stand on the page.
    private mutating func settleAngles(_ x: String) {
        for i in state.pending.indices.reversed() where state.pending[i].x == x && !state.pending[i].isExtra && !state.pending[i].isListed {
            guard let cycle = cycle(state.pending[i].parent, x), let all = inside(cycle, x)?.roots, all.allSatisfy({ value in state.trail.angles.contains { abs($0 - value) <= 1e4 * cycle.slack } }) else { continue }
            cleared.insert(state.pending.remove(at: i).line)
        }
    }

    /// Whether there is a sine, a `\pi`, a degree sign, or a number such as 180.
    private func hasAngles(_ claim: Claim) -> Bool {
        claim.exprs.contains { e in e.hasTrigonometry || e.contains { $0 == .pi || $0.isDegrees || $0.rational.map { $0.isInteger && [90, 180, 270, 360, 720].contains($0.int.map(abs) ?? 0) } == true } }
    }

    func usesDegrees(_ claim: Claim) -> Bool { claim.contains { (e: Expr) in if case .degrees = e { return true } else { return false } } }

    /// `x = 30^{\circ} or x = 150^{\circ}`
    func written(_ roots: [Double], _ x: String, _ isDegrees: Bool, period: String? = nil) -> String? {
        guard !roots.isEmpty else { return "\\text{no solution}" }
        guard roots.count <= 8 else { return nil }
        // An angle of a triangle
        let isTriangle = isDegrees && x != "x" && period == nil && inside(Cycle(period: 2 * .pi, roots: roots), x) == nil, small = isTriangle ? roots.filter { $0 < .pi } : []
        let roots = small.isEmpty ? roots : small
        return roots.map { root in
            let value = angleText(root, isDegrees)
            return "\(x)=" + (period.map { root == 0 ? $0 : "\(value)+\($0)" } ?? value)
        }.joined(separator: "\\text{ or }")
    }

    private func angleText(_ value: Double, _ isDegrees: Bool) -> String {
        guard isDegrees else {
            // \frac{\pi}{1000}, 2000\pi
            if value != 0, let share = Rational(near: value / .pi, tolerance: 1e-11), share.bottom < 25 || share.top.magnitude < 25 { return tidy(.multiply([Expr(share), .pi])).latex }
            // t = \frac{1}{600} for \sin 100\pi t = \frac{1}{2}
            if let near = Rational(near: value, largestDivisor: 2000, tolerance: 1e-12), near.decimalPlaces.map({ $0 > 4 }) ?? true { return Expr(near).latex }
            let e = tidy(Solver.written(value))
            return e.contains { $0 == .pi } || e.rational?.isInteger == true ? e.latex : abs(value) < 0.1 ? Difference.text(value, significant: 3) : Difference.text(value, 3)
        }
        let degrees = value * 180 / .pi
        return (abs(degrees - (degrees * 2).rounded() / 2) < 1e-4 ? Difference.text((degrees * 2).rounded() / 2) : Difference.text(degrees, 2)) + "^{\\circ}"
    }

    /// `2\pi n`, `180^{\circ}n`
    func periodText(_ period: Double, _ isDegrees: Bool, _ counter: String) -> String {
        let size = angleText(period, isDegrees)
        return counter.isEmpty || isDegrees ? size + counter : Printer.join(size, counter)
    }

    // MARK: Values with a counter

    /// The general solution lacks something: its period is too long, or the second angle is missing.
    mutating func lostTurns(_ new: Claim, _ current: Strand<Claim>, _ x: String) -> Finding? {
        // l = 2b is about two lengths.
        guard hasAngles(current.written) || hasAngles(new) else { return nil }
        guard let old = cycle(current.written, x), let own = cycle(new, x) else { return nil }
        let isDegrees = usesDegrees(new), counter = new.variables.subtracting([x]).first ?? "n", step = old.step
        let isShort = own.roots.contains { !own.contains($0 + step) }
        if new.variables == [x] {
            // \sin x = 1 of (2\sin x-1)(\sin x-1) = 0
            if let chain = current.written.chain, let hint = lostFactor(chain, own, x) { return .incomplete(Mistake(.lostSolution, hint)) }
            if let (hint, right) = lostValue(new, current.written, x) { return .incomplete(Mistake(.lostSolution, hint), correction: right) }
            // 2\sin x for \sin 2x may keep some of them by chance.
            if let found = explain(current.written, new), found.mistake.weight >= 5, found.mistake.kind == .functionIsNotFactor || found.mistake.kind == .trigIdentity {
                state.pending.removeLast()
                state.claim?.truth = current.truth ?? current.written
                state.claim?.fault = current.fault ?? line
                return .wrong(found.mistake, correction: found.right?.latex, follows: current.fault)
            }
            return .incomplete(Mistake(.lostSolution, "This leaves out some of the solutions of the line above."))
        }
        let period = periodText(step, isDegrees, counter)
        if isShort {
            state.pending.removeLast()
            if let chain = current.written.chain, !Cycles.isWave(chain.exprs, x), let (c, term) = countedTerm(chain, x) {
                state.claim?.truth = current.truth ?? current.written
                state.claim?.fault = current.fault ?? line
                return .wrong(Mistake(.partOfSideDivided, "Divide every term by \(c.inline), also \(term.inline).", weight: 6), correction: written(rootsOfStep(old), x, isDegrees, period: period), follows: current.fault)
            }
            return .incomplete(Mistake(.lostSolution, "The solutions repeat more often here: add $\(period)$."), correction: written(rootsOfStep(old), x, isDegrees, period: period))
        }
        return .correct(note: "There is another angle between $0$ and \(isDegrees ? "$360^{\\circ}$" : "$2\\pi$") that solves this as well.", follows: current.fault)
    }

    func rootsOfStep(_ cycle: Cycle) -> [Double] { cycle.roots.filter { $0 < cycle.step - cycle.slack } }

    /// The number in front of `x` and the term with the counter in `3x = \frac{\pi}{3}+2k\pi`.
    private func countedTerm(_ chain: Chain, _ x: String) -> (Expr, Expr)? {
        guard let term = chain.exprs[1].terms.first(where: { !$0.variables.isDisjoint(with: Cycles.counters) }), let f = algebra.form(chain.exprs[0]), f.isPolynomial else { return nil }
        let c = f.top.coefficients(in: algebra.atom(.variable(x)))
        return c.count == 2 && !c[1].isOne ? (algebra.expr(c[1]), term.unsigned.1) : nil
    }

    /// Which factor was forgotten, or divided by.
    private func lostFactor(_ chain: Chain, _ own: Cycle, _ x: String) -> String? {
        guard chain.isEquation else { return nil }
        let left = chain.exprs[1].isZero ? chain.exprs[0] : chain.exprs[0].isZero ? chain.exprs[1] : nil, factors = left?.factors ?? []
        for factor in factors where factors.count > 1 && factor.depends(on: x) {
            if let zeros = cycle(.chain(Chain(factor, .equal, .zero)), x), !zeros.roots.allSatisfy({ own.contains($0) }) { return "A product is zero if one of its factors is zero. Look at \(factor.inline) as well." }
        }
        guard left == nil else { return nil }
        for factor in chain.exprs[0].factors where factor.depends(on: x) && chain.exprs[1].factors.contains(factor) { return "Dividing by \(factor.inline) loses the solutions where it is zero. Look at \(factor.inline)$=0$ as well.".replacingOccurrences(of: "$$", with: "") }
        return nil
    }

    // MARK: Angles that came in on the way

    /// `x = \frac{k\pi}{2}` for `\sin x+\cos x = 1`: right for `\sin 2x = 0` above it, but squaring brought in angles that do not solve the problem.
    mutating func sifted(_ new: Claim, _ finding: Finding) -> Finding {
        guard case .correct(_, nil) = finding, state.trail.only == nil, state.claim?.fault == nil, let old = state.origin ?? state.trail.claims.first?.written, let x = angle(old, new), let problem = problem(x), problem != new, let chain = problem.chain, chain.isEquation, chain.exprs.count == 2,
              isAngular(problem), !new.exprs.contains(where: \.hasDecimals), let all = cycle(problem, x), let found = angles(in: new, x, all) else { return finding }
        let values = found.map(\.value), extra = found.filter { angle in
            EquationDiagnosis.undefined(Root(value: angle.value, expr: .zero), x, chain.exprs) != nil || !solves(angle, all) && Solver.holds(chain.exprs[0], chain.exprs[1], x, angle.value) == false
        }.map(\.value)
        for i in state.pending.indices.reversed() where state.pending[i].isExtra && state.pending[i].x == x {
            state.pending[i].values.removeAll { value in !values.contains { abs($0 - value) < all.slack } }
            if state.pending[i].values.isEmpty { cleared.insert(state.pending.remove(at: i).line) } else { return .correct(follows: state.pending[i].line) }
        }
        guard let first = extra.first else { return finding }
        state.pending.append(.init(line: line, x: x, values: extra, isExtra: true, parent: problem))
        let isDegrees = usesDegrees(new) || inside(all, x)?.isDegrees == true, right = Cycle(period: all.period, roots: all.roots.filter { EquationDiagnosis.undefined(Root(value: $0, expr: .zero), x, chain.exprs) == nil })
        let root = Root(value: first, expr: isDegrees ? .degrees(Expr(Int(clamped: (first * 180 / .pi).rounded()))) : tidy(Solver.written(first)))
        let period = Cycles.hasCounter(new) ? periodText(right.step, isDegrees, new.variables.subtracting([x]).first ?? "n") : nil
        return .wrong(Mistake(.extraneousSolution, reason(root, x, problem)), correction: written(period == nil ? inside(right, x)?.roots ?? right.roots : rootsOfStep(right), x, isDegrees, period: period))
    }

    /// The angles in a solution, over a period of the problem if they repeat.
    private func angles(in claim: Claim, _ x: String, _ problem: Cycle) -> [(value: Double, error: Double)]? {
        if let values = listed(claim, x) {
            let isDegrees = values.contains { $0.rational.map { $0.magnitude > 1 } ?? false }
            return values.variables.isEmpty && (!isDegrees || inside(problem, x)?.isDegrees == true) ? numbers(values, isDegrees: isDegrees) : nil
        }
        guard Cycles.hasCounter(claim), claim.chains.contains(where: { $0.exprs[0].name == x }), let own = cycle(claim, x), let whole = Cycle.common(problem.period, own.period), whole / own.period < 60 else { return nil }
        return own.repeated(Int(clamped: (whole / own.period).rounded())).map { ($0, 0) }
    }

    // MARK: Wrong angles

    /// Solutions with a counter that do not fit, or one of several cases.
    mutating func wrongTurns(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        // y = 3+4(n-1) counts as well, but it holds no angles.
        guard hasAngles(current.written) || hasAngles(new) || current.written.exprs.isEmpty, let x = angle(current.written, new), let old = cycle(current.written, x), let own = cycle(new, x), new.variables != [x], !Cycle.areFar(old.period, own.period) else { return nil }
        let isDegrees = usesDegrees(new), counter = new.variables.subtracting([x]).first ?? "n", step = old.step
        let correction = written(rootsOfStep(old), x, isDegrees, period: periodText(step, isDegrees, counter))
        if new == .noSolution {
            fail(new, current)
            return .wrong(Mistake(.noSolution, range(current.written, x) ?? "There are solutions. Look again."), correction: correction, follows: current.fault)
        }
        // Another case, after one that was right
        if let pending = state.pending.last(where: { !$0.isExtra && !$0.isListed && $0.x == x && $0.line == current.line }), let whole = cycle(pending.parent, x), !own.roots.contains(where: { whole.contains($0) }), let known = cycle(current.written, x) {
            fail(new, Strand(written: pending.parent, line: pending.line))
            let right = known.roots + known.roots.map { $0 - known.period }
            return .wrong(slip(pending.parent, own.roots, right, x, isDegrees) ?? Mistake(.differentSolution, "These angles do not solve the equation above."), correction: written(rootsOfStep(whole), x, isDegrees, period: periodText(whole.step, isDegrees, counter)))
        }
        fail(new, current)
        let base = own.roots.filter { old.contains($0) }
        // \pm 60^{\circ}+180^{\circ}k: some of these solve the equation for every k, or every other k.
        let turns = max(1, Int(clamped: (step / own.step).rounded()))
        if !own.roots.isEmpty, turns < 60, own.roots.allSatisfy({ root in (0...turns).contains { old.contains(root + Double($0) * own.step) } }), own.step < step - old.slack {
            return .wrong(Mistake(.extraneousSolution, "Adding $\(angleText(own.step, isDegrees))$ does not always give another solution. The solutions repeat every $\(angleText(step, isDegrees))$.", weight: 5), correction: correction, follows: current.fault)
        }
        let off = own.roots.filter { !old.contains($0) }
        return .wrong(slip(current.written, off, base, x, isDegrees) ?? Mistake(.differentSolution, off.count == own.roots.count ? "These angles do not solve the line above." : "Not all of these angles solve the line above."), correction: correction, follows: current.fault)
    }

    /// Why `\cos x = \frac{2}{3}` has solutions.
    private func range(_ claim: Claim, _ x: String, isInside: Bool = true) -> String? {
        guard let chain = claim.chain, chain.isEquation, case .function(let name, _) = chain.exprs[0], chain.exprs[1].variables.isEmpty else { return nil }
        if name == .tan || name == .cot { return "\(chain.exprs[0].inline) takes every value, so there are solutions." }
        guard name == .sin || name == .cos else { return nil }
        return isInside ? "\(chain.exprs[0].inline) takes every value from $-1$ to $1$, also \(chain.exprs[1].inline)." : "\(chain.exprs[0].inline) is always between $-1$ and $1$, so it is never \(chain.exprs[1].inline)."
    }

    private mutating func wrong(_ new: Claim, _ values: [Expr], _ old: Strand<Claim>, _ cycle: Cycle, _ x: String) -> Finding {
        if let result = unmarkedAngles(new, old) { return result }
        let found = numbers(values, isDegrees: false, for: cycle), isDegrees = usesDegrees(new)
        // x = \sin^{-1}(1.5)
        if cycle.roots.isEmpty, found.contains(where: { !$0.value.isFinite }), let hint = range(old.written, x, isInside: false) {
            fail(new, old)
            return .wrong(Mistake(.noSolution, hint), correction: written([], x, isDegrees), follows: old.fault)
        }
        let off = found.filter { !solves($0, cycle) }.map(\.value), right = found.filter { solves($0, cycle) }.map(\.value)
        let all = inside(cycle, x)?.roots ?? cycle.roots
        let known = old.written.chain.flatMap { equations.explain($0, target(new)) }
        fail(new, old)
        let mistake: Mistake
        if let found = slip(old.written, off, right, x, isDegrees), found.weight > known.map({ $0.mistake.kind == .wrongSign || $0.mistake.kind == .oneSided || $0.mistake.kind == .signOnMoving ? 0 : $0.mistake.weight }) ?? 0 { mistake = found }
        else if let known, known.mistake.weight >= 3, ![.wrongSign, .signOnMoving].contains(known.mistake.kind) { mistake = known.mistake }
        else if let chain = old.written.chain, chain.isEquation, !chain.exprs.contains(where: \.hasPlusMinus), let at = found.indices.first(where: { !solves(found[$0], cycle) }), !values.contains(where: \.hasPlusMinus) {
            let (p, q) = (put(Expr.decimalValue(found[at].value), chain.exprs[0], x), put(Expr.decimalValue(found[at].value), chain.exprs[1], x))
            mistake = p.isFinite && q.isFinite && isSolved(new) ? Mistake(.differentSolution, "Put $\(x)=\(values[at].latex)$ into the line above to check: the left side is $\(Difference.text(p))$ and the right side $\(Difference.text(q))$.") : Mistake(.differentSolution, "This angle does not solve the line above.")
        } else { mistake = Mistake(.differentSolution, off.count == found.count ? "These angles do not solve the line above." : "Not all of these angles solve the line above.") }
        return .wrong(mistake, correction: (mistake.kind == .wrongInverse ? inverseAngle(new, old.written) : nil) ?? written(all, x, isDegrees), follows: old.fault)
    }

    /// `\alpha = \arcsin\frac{3}{5}` for `\alpha = \sin\frac{3}{5}`: that says more than two rounded angles.
    private func inverseAngle(_ new: Claim, _ old: Claim) -> String? {
        guard let chain = new.chain, let x = chain.solvedName, case .function(let name, _)? = chain.right?.expr, let undo = Isolation.inverse[name], let above = old.chain, above.isEquation, above.exprs[0] == .function(name, .variable(x)), above.exprs[1].variables.isEmpty,
              case let angle = Expr.function(undo, above.exprs[1]), tidy(angle) == angle else { return nil }
        return Chain(.variable(x), .equal, angle).latex
    }

    /// The usual ways to a wrong angle in `\sin u = c`: the wrong quadrant, the wrong second angle, and the factor inside.
    private func slip(_ old: Claim, _ off: [Double], _ right: [Double], _ x: String, _ isDegrees: Bool) -> Mistake? {
        guard !off.isEmpty, let chain = old.chain, chain.isEquation, case .function(let name, let u) = chain.exprs[0], [.sin, .cos, .tan].contains(name), chain.exprs[1].variables.isEmpty, !chain.exprs[1].hasPlusMinus else { return nil }
        let c = number(chain.exprs[1]), title = "$\\\(name.rawValue)$"
        func value(_ v: Double, _ e: Expr) -> Double { put(Expr.decimalValue(v), e, x) }
        func isNear(_ a: Double, _ b: Double) -> Bool { abs(a - b) < 1e-6 }
        // The first angle is right, and the second one comes from the rule for another function.
        if !right.isEmpty, u.name == x {
            let half = isDegrees ? "180^{\\circ}" : "\\pi", full = isDegrees ? "360^{\\circ}" : "2\\pi"
            let isShifted = off.allSatisfy { v in right.contains { isNear(sin(v - $0), 0) } }, isMirrored = off.allSatisfy { v in right.contains { isNear(cos(v + $0), 1) } }, isTurned = off.allSatisfy { v in right.contains { isNear(cos(v + $0), -1) } }
            let hint: String? = name == .sin && (isShifted || isMirrored) ? "For \(title) the second angle is $\(half)-\(x)$." : name == .cos && (isShifted || isTurned) ? "For \(title) the second angle is $\(full)-\(x)$, or just $-\(x)$." : name == .tan && (isMirrored || isTurned) ? "For \(title) the next angle is $\(x)+\(half)$." : nil
            if let hint { return Mistake(.trigValue, hint, weight: 7) }
        }
        if c != 0, abs(c) < 1 || name == .tan, off.allSatisfy({ isNear(value($0, chain.exprs[0]), -c) }) {
            let place: [MathFunction: (String, String)] = [.sin: ("first and second", "third and fourth"), .cos: ("first and fourth", "second and third"), .tan: ("first and third", "second and fourth")]
            return Mistake(.trigValue, "\(title) is \(c < 0 ? "negative" : "positive") in the \(c < 0 ? place[name]!.1 : place[name]!.0) quadrant. Which angles are there?", weight: 7)
        }
        let written = off.map { value($0, chain.exprs[0]) }
        if let first = written.first, first.isFinite, written.allSatisfy({ isNear($0, first) }), Difference.text(first) != Difference.text(c) {
            let isLong = chain.exprs[1].isCalculation && (chain.exprs[1].size(limit: 12) > 9 || chain.exprs[1].contains { if case .function = $0 { return true } else { return false } })
            return Mistake(.trigValue, "\(u.name == x ? "\(title) of \(off.count == 1 ? "this angle" : "these angles")" : "Here \(chain.exprs[0].inline)") is $\(Difference.text(first))$, not $\(isLong ? Difference.text(c) : chain.exprs[1].latex)$.", weight: 4)
        }
        if u.name != x, off.allSatisfy({ isNear(value($0, .function(name, .variable(x))), c) }) { return Mistake(.functionIsNotFactor, "This is the value of \(u.inline). Solve for \(Expr.variable(x).inline) now.", weight: 6) }
        return nil
    }
}

extension Expr {
    /// Both values of `\pm 2`, or the expression itself.
    var branches: [Expr] { hasPlusMinus ? [withSign(1), withSign(-1)] : [self] }

    /// A plain number with all its digits, for putting into another expression.
    static func decimalValue(_ value: Double) -> Expr {
        guard let exact = Rational(decimal: String(format: "%.15f", abs(value))) else { return .zero }
        return value < 0 ? .negative(.number(exact)) : .number(exact)
    }
}
