import Foundation

/// Lines such as `\ln y = kt+C`, where nobody has written the differential equation: the constant may change its meaning from line to line.
extension Judge {
    /// `y = Ce^{kt}` after `\ln y = kt+C`, or a slip in solving for y. `nil` if the constant does not decide it.
    mutating func constant(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard let a = current.written.chain, var b = new.chain, a.isEquation, b.isEquation, let c = constant(of: a, b), b.variables.contains(c), !state.known.contains(where: { $0.solvedName == c }) else { return nil }
        // \frac{1}{C-x} = y
        if b.solvedName == nil, let y = b.right?.expr.name, y != c { b = Chain(b.sides.reversed(), b.relations) }
        let hasKept = hasSameCurves(a, b, c)
        if hasKept == true {
            advance(new, current)
            return .correct(note: "$\(c)$ is a new constant here, which is fine as long as it has no value yet.", follows: current.fault)
        }
        guard Expr.isConstantOfIntegration(c), let found = equations.constant(a, b), found.mistake.weight >= 5 || hasKept == false else { return nil }
        fail(new, current)
        return .wrong(found.mistake, correction: found.right?.latex, follows: current.fault)
    }

    /// The C at the end of `\ln y = kt+C` or in `|y| = e^{kt+C}`. A small c may be anything unless there is a logarithm or the like.
    private func constant(of chain: Chain, _ new: Chain) -> String? {
        for (side, other) in zip(chain.exprs, chain.exprs.reversed()) {
            var isExponent = false, last = side.terms.count > 1 ? side.terms.last?.name : nil
            if last == nil, case .power(.e, let n)? = side.factors.last { (last, isExponent) = (n.terms.last?.name, true) }
            guard let c = last, !other.depends(on: c) else { continue }
            let hasFunction = isExponent || other.contains { if case .function(let f, _) = $0 { return f != .abs } else { return false } }
            if Expr.isConstantOfIntegration(c) { if hasFunction || c.hasPrefix("C") || c.hasPrefix("K") { return c } else { continue } }
            // y = Ae^{kt} below \ln y = kt+A
            if hasFunction, ["A", "B", "D"].contains(c), new.solvedName != nil, new.exprs[1].terms.contains(where: { $0.unsigned.1.factors.contains(.variable(c)) }) { return c }
        }
        return nil
    }

    /// Whether both lines are about the same curves, whatever C is in each of them. `nil` if it cannot be told.
    private func hasSameCurves(_ a: Chain, _ b: Chain, _ c: String) -> Bool? {
        let letters = a.variables.subtracting([c])
        guard letters.count > 1, letters.count < 6, b.variables.subtracting([c]) == letters, !(a.exprs + b.exprs).contains(where: { $0.usesCalculus || $0.hasUnknownFunction }), let f = constantFormula(a, for: c) else { return nil }
        let g = constantFormula(b, for: c)
        /// Something else than a sum of the letters: a power, a function, a letter below a fraction bar
        func isCurved(_ e: Expr) -> Bool {
            e.contains { node in
                switch node {
                case .function(let name, let u): return name != .abs && !u.variables.isEmpty
                case .log, .root: return true
                case .power(let u, let n): return !u.variables.isEmpty || !n.variables.isEmpty
                case .quotient(_, let d): return !d.variables.isEmpty
                default: return false
                }
            }
        }
        // R = P+C and P = R+C are no curves, and with A and B next to it C is an angle.
        if !a.exprs.contains(where: isCurved) {
            guard letters.isDisjoint(with: ["A", "B"]), b.exprs.contains(where: { $0.terms.count > 1 && $0.terms.last?.name == c }), let g, let ratio = algebra.form(.quotient(g, f))?.constant else { return nil }
            return !ratio.isNegative && !ratio.isZero ? true : nil
        }
        guard let y = b.solvedName ?? a.exprs.first(where: { !$0.depends(on: c) })?.variables.sorted().first, letters.contains(y) else { return nil }
        let known = ["x", "t"].first { $0 != y && letters.contains($0) }, all = known.map { [$0] } ?? letters.subtracting([y]).sorted()
        for x in all {
            guard budget.check(), let p = slope(ofCurves: a, x, y, c, f) else { return nil }
            let isEqual: Bool?
            if b.solvedName == y { isEqual = isSame(b.exprs[1].withSign(1).differentiated(by: x), p.replacing(y, with: b.exprs[1].withSign(1))) } else { isEqual = slope(ofCurves: b, x, y, c, g).flatMap { isSame(p, $0) } }
            if isEqual != true { return isEqual }
        }
        return true
    }
}
