import Foundation

/// Quantities that are positive anyway, so that a negative solution may be left out: lengths, speeds, times.
extension Judge {
    /// Frequencies, radii, lengths, speeds and deviations; other letters if the page shows that they stand for a length or a speed, or has measured values.
    func isPositive(_ x: String, _ new: Claim? = nil) -> Bool {
        if ["\\omega", "\\sigma", "\\tau", "\\rho", "r", "R", "h", "H", "d", "D", "l", "L", "\\ell", "v", "s"].contains(where: { x == $0 || x.hasPrefix($0 + "_{") }) { return true }
        if state.sizes.contains(x) { return true }
        let lines = state.known + state.trail.claims.flatMap(\.written.chains)
        if lines.contains(where: { isTriangle($0, x) || isRightTriangle($0, x) }) { return true }
        if ["w", "b"].contains(x), lines.contains(where: { isArea($0, x) }) { return true }
        // The sides of a rectangle: lw = 40, 2l+2w = 26
        if x == "w", lines.contains(where: { $0.variables.contains("l") }) { return true }
        // A = x(x+2) = 48
        if lines.contains(where: { chain in chain.variables.contains(x) && chain.exprs.contains { ["A", "V"].contains($0.name) } }) { return true }
        let sources = lines + [state.slopes.source].compactMap { $0 }
        // x^{2}+y^{2} = 100 with \frac{dx}{dt}: a triangle that changes with time, such as a ladder
        let rate = Expr.apply(x, primes: 1, [.variable("t")]), chains = sources + [state.slopes.rates?.written].compactMap { $0 }
        if sources.contains(where: { isTriangleOfSquares($0, x) }), chains.contains(where: { $0.exprs.contains { $0.contains { $0 == rate } } }) { return true }
        guard !["x", "y", "z", "u", "w", "n", "k", "m"].contains(x) else { return false }
        // 4.9t^{2} = 60 \to t = 3.5
        if (lines + (new?.chains ?? [])).contains(where: { $0.variables == [x] && $0.exprs.contains(where: \.hasDecimals) }) { return true }
        return lines.contains { isMeasurement($0, x) }
    }

    /// `x^{2} = 3^{2}+4^{2}`: numbers that are written as squares are the sides of a triangle, or the distances from the mean as in `s^{2} = \frac{(2-4)^{2}+(6-4)^{2}}{2}`.
    private func isTriangle(_ chain: Chain, _ x: String) -> Bool {
        guard chain.isEquation, chain.variables == [x] else { return false }
        var terms = chain.exprs.flatMap(\.terms).map(\.unsigned.1)
        terms += terms.flatMap { term in if case .quotient(let top, _) = term { return top.terms } else { return term.factors.count > 1 ? term.factors.flatMap(\.terms) : [] } }
        func isSquare(_ e: Expr) -> Bool { if case .power(let base, .number(2)) = e { return base.variables.isEmpty } else { return false } }
        return terms.contains(.power(.variable(x), 2)) && terms.filter(isSquare).count > 1
    }

    /// `x^{2}+y^{2} = 100`
    private func isTriangleOfSquares(_ chain: Chain, _ x: String) -> Bool {
        guard chain.isEquation, chain.variables.count > 1, chain.variables.contains(x) else { return false }
        func isSquare(_ e: Expr) -> Bool { if case .power(.variable, .number(2)) = e { return true } else { return false } }
        return chain.exprs.flatMap(\.terms).allSatisfy { $0.variables.isEmpty || isSquare($0) }
    }

    /// `x^{2}+(x+2)^{2} = 10^{2}` or `(x+3)^{2} = x^{2}+(x+1)^{2}`: three squares and nothing else, for sides that differ by a number.
    private func isRightTriangle(_ chain: Chain, _ x: String) -> Bool {
        guard chain.isEquation, chain.exprs.count == 2, chain.variables == [x], Set(chain.exprs.map(\.terms.count)) == [1, 2] else { return false }
        return chain.exprs.flatMap(\.terms).allSatisfy { term in
            guard case .power(let side, .number(2)) = term else { return false }
            return side.variables.isEmpty ? side.rational != nil : tidy(side - .variable(x)).rational != nil
        }
    }

    /// `w(w+5) = 84` and `\frac{1}{2}b(b+4) = 30`: a width or a base times a length.
    private func isArea(_ chain: Chain, _ x: String) -> Bool {
        guard chain.isEquation, chain.variables == [x], let size = chain.exprs.compactMap(\.rational).first, !size.isNegative, !size.isZero else { return false }
        return chain.exprs.contains { side in
            let factors = side.factors.flatMap { if case .quotient(let top, let bottom) = $0, bottom.variables.isEmpty { return top.factors } else { return [$0] } }.filter { $0.depends(on: x) }
            return factors.count == 2 && factors.contains(.variable(x)) && factors.contains { $0.terms.count == 2 }
        }
    }

    /// Pythagoras, the cosine rule, `v^{2} = u^{2}+2as`, `E = \frac{1}{2}mv^{2}`: formulas for quantities with a unit.
    private func isMeasurement(_ chain: Chain, _ x: String) -> Bool {
        guard chain.isEquation, chain.variables.isDisjoint(with: ["x", "y", "z"]) else { return false }
        func isSquare(_ e: Expr) -> Bool { if case .power(let base, .number(2)) = e, base.name != nil || base.rational != nil { return true } else { return false } }
        let terms = chain.exprs.flatMap(\.terms).map(\.unsigned.1), own = Expr.power(.variable(x), 2)
        // \frac{120}{v} = \frac{120}{v+10}+1
        if ["v", "s", "t"].contains(x), terms.contains(where: { if case .quotient(let way, let e) = $0 { return way.rational != nil && e.depends(on: x) } else { return false } }) { return true }
        guard terms.contains(where: { $0.factors.contains(own) || $0.contains { $0 == own } }) else { return false }
        // \frac{1}{2}mv^{2} = 100, v^{2} = 2\cdot 9.81\cdot 5
        let isPhysical = ["v", "t", "s", "d", "h", "l", "c"].contains(x)
        if chain.variables.count > (isPhysical ? 1 : 2) || isPhysical && chain.exprs.contains(where: \.hasDecimals) { return true }
        guard terms.count > 2 else { return false }
        // c^{2} = 9+16
        func isPerfect(_ e: Expr) -> Bool { e.int.map { n in n > 0 && Double(n).squareRoot() == Double(n).squareRoot().rounded() } ?? false }
        return terms.filter { isSquare($0) }.count > 1 || terms.contains(own) && terms.filter { $0 != own }.allSatisfy(isPerfect)
    }

    /// `\sqrt{x^{2}} = x` holds if x is not negative.
    func rootOfSquare(_ old: Expr, _ new: Expr) -> Finding? {
        var inside: Expr?
        let plain = old.map { node -> Expr in
            guard case .root(.power(let u, .number(let n)), let index) = node, index == .number(n), n.int.map({ $0 > 0 && $0 % 2 == 0 }) == true, !u.variables.isEmpty else { return node }
            inside = inside ?? u
            return u
        }
        if inside == nil || !Compare.values(plain, new).isEqual {
            // \sqrt{4x^{2}} = 2x, \sqrt{(x-3)^{2}} = 3-x, \sqrt{x^{2}-6x+9} = x-3
            guard case .root(let u, let index) = old, let n = index.int, n > 0, n % 2 == 0, !new.contains(where: { if case .root = $0 { return true } else { return false } }), Compare.values(u, .raise(new, index)).isEqual else { return nil }
            inside = new
        }
        guard var inside else { return nil }
        // 2x\geq 0 is x\geq 0.
        if case .product(let all) = inside, let n = all[0].rational, !n.isNegative { inside = .times(Array(all.dropFirst())) }
        if inside.name.map({ isPositive($0) }) == true || !state.limits.isEmpty { return .correct() }
        return .correct(note: "This holds for $\(inside.latex)\\geq 0$. In general $\\sqrt{a^{2}}=|a|$.")
    }

    /// Why solutions may be missing: `c = 5` for `c^{2} = 25`, or `t = 4` for `-5t^{2}+20t = 0`.
    func positiveNote(_ x: String, _ lost: [Root], _ new: Claim) -> String? {
        guard !lost.isEmpty, let kept = region(x).stretches(new)?.compactMap(\.root), !kept.isEmpty else { return nil }
        let other = "\(text(x, lost, like: new)) \(lost.count == 1 ? "solves" : "solve") it as well."
        if let reason = senselessNote(x, lost, kept, new) { return other + reason }
        guard isSolved(new) || state.sizes.contains(x) else { return nil }
        if let start = lowerBound(below: x), lost.allSatisfy({ $0.value <= start.number() }), kept.allSatisfy({ $0.value > start.number() }) { return other + " Leaving it out is fine if the upper bound is greater than \(start.inline)." }
        if let name = nameOfNothing(x, lost, kept) { return other + " Leaving it out is fine, for $\(name)$ is not positive there." }
        guard lost.allSatisfy({ $0.value <= 0 }), kept.allSatisfy({ $0.value > 0 }) else { return nil }
        if let power = growth(x) { return "\(text(x, lost, like: new)) \(lost.count == 1 ? "is" : "are") left out, because the base of \(power.inline) has to be positive." }
        // h = -5t^{2}+20t
        let isTime = (x == "t" || x.hasPrefix("t_{")) && (state.known.contains { $0.isEquation && $0.variables.count > 1 && $0.variables.contains(x) } || isMotion)
        if isTime { return other + " Leaving it out is fine if only later times count." }
        // \frac{n(n+1)}{2} = 55, and \frac{n(n+1)}{2} > 200, where n = 19.5 is rounded up next
        if x == "n", state.bounds.question != nil || kept.allSatisfy({ abs($0.value - $0.value.rounded()) < 1e-9 }) { return other + " Leaving it out is fine if $n$ counts something." }
        return lost.allSatisfy({ $0.value < 0 }) && (isPositive(x, new) || isOptimum(x) || x == "I" && state.hasBounds) ? other + " Leaving it out is fine for a positive quantity." : nil
    }

    /// The solutions in place of `new`. For `c = 17` below `c^{2} = 169`, it is `c = 13` alone if `c` is a length.
    func worked(_ claim: Claim, _ x: String, _ new: Claim) -> String? {
        var claim = claim
        if let roots = region(x).stretches(claim)?.compactMap(\.root), roots.count > 1, roots.contains(where: { $0.value > 0 }), roots.contains(where: { $0.value < 0 }), case .values(_, let all) = target(new).asValues, all.allSatisfy({ !$0.hasPlusMinus && number($0) > 0 }), isPositive(x, new) {
            claim = .all([claim, .chain(Chain(.variable(x), .greater, .zero))])
        }
        return solutions(claim, x, like: new.hasDecimals ? new : nil)
    }

    /// Whether `P' = 0` is solved for a perimeter `P = 4x+\frac{100}{x}` that had another side `y = \frac{50}{x}` in it.
    private func isOptimum(_ x: String) -> Bool {
        guard let slope = state.slopes.entries.last, slope.path.first == x else { return false }
        // k(x) = \frac{K(x)}{x}: costs for each piece
        if slope.name == "k", state.scope.functions["K"] != nil { return true }
        guard slope.name.first?.isUppercase == true else { return false }
        return state.scope.values.contains { name, value in name != slope.name && name != x && value.variables == [x] }
    }

    /// `V` for `V = x(20-2x)^{2}` where `V' = 0` has the solutions 10 and `\frac{10}{3}`: a box without any volume is not what anybody looks for.
    private func nameOfNothing(_ x: String, _ lost: [Root], _ kept: [Root]) -> String? {
        guard let slope = state.slopes.entries.last, slope.path == [x], slope.name.first?.isUppercase == true, ["A", "V"].contains(slope.name) || state.scope.functions[slope.name] == nil, let size = slope.body, size.variables == [x] else { return nil }
        return lost.allSatisfy({ size.number([x: $0.value]) < 1e-9 }) && kept.allSatisfy({ size.number([x: $0.value]) > 1e-9 }) ? slope.name : nil
    }

    /// `v = 12t-3t^{2}` or `s(t) = 6t^{2}-t^{3}` stands on the page.
    private var isMotion: Bool {
        ["s", "v", "a", "h", "x", "y"].contains { name in state.scope.values[name]?.depends(on: "t") == true || state.scope.functions[name]?.parameters == ["t"] }
    }

    /// `b^{x}` in `y = ab^{x}`: the base of an exponential function is positive.
    private func growth(_ base: String) -> Expr? {
        let lines = (state.known + state.trail.claims.flatMap(\.written.chains)).flatMap(\.exprs)
        var found: Expr?
        for e in lines + state.scope.functions.values.map(\.body) + state.scope.values.values + state.slopes.curves.values where found == nil {
            e.visit { if case .power(.variable(base), let exponent) = $0, exponent.depends(on: "x") || exponent.depends(on: "t") { found = $0 } }
        }
        return found
    }

    /// 0 for k in `\int_{0}^{k}2x\,dx = 9`
    private func lowerBound(below x: String) -> Expr? {
        var start: Expr?
        for side in state.integration.equation?.written.exprs ?? [] {
            side.visit { node in
                switch node {
                case .integral(_, _, let from?, .variable(x)?), .evaluated(_, _, let from?, .variable(x)): start = from.variables.isEmpty && from.number().isFinite ? from : nil
                default: break
                }
            }
        }
        return start
    }

    /// Whether `\int_{1}^{a}\frac{1}{x}\,dx` on this page has no value for this a: -2 is beyond the pole.
    func isBeyondPole(_ value: Double, _ x: String) -> Bool {
        guard let last = state.integration.equation else { return false }
        let bound = Solver.written(value)
        func diverges(_ e: Expr) -> Bool {
            if case .integral(_, let t, let from?, let to?) = e, t != x, from.depends(on: x) || to.depends(on: x) { return e.replacing(x, with: bound).divergence != nil }
            return e.children.contains(where: diverges)
        }
        return (last.written.exprs + (problem(x)?.exprs ?? [])).contains(where: diverges)
    }

    // MARK: Bounds

    /// The values of an answer that do not fit a bound on the page, such as `x > 0`, with that bound.
    private func misfits(_ new: Claim, _ x: String) -> (roots: [Root], bound: Claim, isAll: Bool)? {
        let bounds = state.bounds.restrictions.filter { single($0) == x && !$0.isExclusion } + kinds(of: x)
        guard !bounds.isEmpty, isSolved(new), let stretches = region(x).stretches(new) else { return nil }
        let roots = stretches.compactMap(\.root), region = region(x)
        guard !roots.isEmpty, roots.count == stretches.count else { return nil }
        func fits(_ root: Root, _ bound: Claim) -> Bool { region.holds(bound, at: root.value) && !(bound == .member(Side(.variable(x)), .rationals, isNot: false) && root.expr.rational == nil) }
        let off = roots.filter { root in bounds.contains { !fits(root, $0) } }
        guard let first = off.first, let bound = bounds.first(where: { !fits(first, $0) }) else { return nil }
        return (off, bound, off.count == roots.count)
    }

    /// What was said about the kind of number, such as `x \in \mathbb{Z}`, or `G = \mathbb{Z}` for all of them.
    func kinds(of x: String) -> [Claim] {
        var all: [Claim] = []
        for claim in state.limits + state.bounds.restrictions {
            guard case .member(let side, let set, false) = claim, claim.isKindOfNumber, let name = side.expr.name, name == x || ["G", "\\mathbb{G}", "D", "\\mathbb{D}", "U"].contains(name) else { continue }
            let kind = Claim.member(Side(.variable(x)), set, isNot: false)
            if !all.contains(kind) { all.append(kind) }
        }
        return all
    }

    func hasKind(_ set: SetExpr, _ x: String) -> Bool { kinds(of: x).contains(.member(Side(.variable(x)), set, isNot: false)) }

    /// Whether `2x = 3` has a solution, but no whole one although `x \in \mathbb{Z}`.
    func hasNoneOfThisKind(_ claim: Claim, _ x: String) -> Bool { !kinds(of: x).isEmpty && values(claim, x).map { misfits($0, x)?.isAll == true } == true }

    private func values(_ claim: Claim, _ x: String) -> Claim? {
        guard let roots = region(x).stretches(claim)?.map(\.root), !roots.isEmpty, roots.allSatisfy({ $0 != nil }) else { return nil }
        return .any(roots.map { .chain(Chain(.variable(x), .equal, $0!.expr)) })
    }

    /// `x = -3` for `x^{2} = 9, x > 0`
    mutating func outOfBounds(_ new: Claim, _ current: Strand<Claim>, _ x: String) -> Finding? {
        // x = 1.5 for 2x = 3 is right, and the next line may say that it is no whole number.
        guard let (roots, bound, isAll) = misfits(new, x), isAll, !bound.isKindOfNumber || new.isSet || values(current.written, x).map({ misfits($0, x)?.isAll != true }) == true else { return nil }
        let right = solutions(.all([current.written] + state.bounds.restrictions.filter { single($0) == x && !$0.isKindOfNumber } + kinds(of: x)), x)
        advance(new, current)
        return .wrong(Mistake(.extraneousSolution, "\(text(x, roots)) \(roots.count == 1 ? "does" : "do") not fit \(written(bound))."), correction: right, follows: current.fault)
    }

    /// `x = \pm 3` for `x^{2} = 9, x > 0`: right for the equation.
    func boundNote(_ new: Claim, _ x: String) -> String? {
        misfits(new, x).map { "\(text(x, $0.roots)) \($0.roots.count == 1 ? "does" : "do") not fit \(written($0.bound)), so leave \($0.roots.count == 1 ? "it" : "them") out in the end." }
    }

    private func written(_ bound: Claim) -> String {
        if let chain = bound.chain { return "$\(chain.latex)$" }
        if case .member(let side, let set, _) = bound, bound.isKindOfNumber { return "$\(side.expr.latex)\\in\\mathbb{\(set == .naturals ? "N" : set == .integers ? "Z" : "Q")}$" }
        return "the condition for \(Expr.variable(single(bound) ?? "x").inline)"
    }
}
