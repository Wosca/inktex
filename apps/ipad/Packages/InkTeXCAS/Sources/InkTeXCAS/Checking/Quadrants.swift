import Foundation

/// The sign of `\sin`, `\cos` and `\tan` for an angle whose quadrant is known.
extension Judge {
    /// `\cos\alpha = -\frac{4}{5}` after `\sin\alpha = \frac{3}{5}` with `90^{\circ} < \alpha < 180^{\circ}`. `nil` if the page does not decide the sign.
    private func hasRightSign(_ f: MathFunction, _ u: Expr, _ value: Expr, _ before: Derivation) -> Bool? {
        guard before.claim?.fault == nil, u.variables.count == 1, let x = u.variables.first, case let size = value.number(), abs(size) > 1e-6,
              let first = before.trail.claims.lazy.flatMap(\.written.chains).first(where: { chain in ratio(chain).map { $0.0 != f && $0.1 == u } == true }) else { return nil }
        var judge = self
        judge.state = before
        guard let cycle = judge.cycle(.chain(first), x), let angles = judge.inside(cycle, x)?.roots else { return nil }
        let values = angles.map { put(Expr.decimalValue($0), .function(f, u), x) }
        guard let sign = values.first, values.allSatisfy({ abs($0) > 1e-6 && $0 * sign > 0 }) else { return nil }
        return sign * size > 0
    }

    /// `\sin^{2}\alpha+\cos^{2}\alpha = 1` stands on the page, so that one ratio is worked out from the other.
    private func isFromSquares(_ u: Expr, _ before: Derivation) -> Bool {
        let squares = [MathFunction.sin, .cos].map { Expr.power(.function($0, u), .two) }
        return before.bounds.identity?.written.exprs.contains { e in squares.allSatisfy(e.terms.contains) } == true
    }

    /// Which sign `\cos\theta = \frac{4}{5}` has after `\cos^{2}\theta = \frac{16}{25}` depends on the angle, not on the equation.
    mutating func knowingTheAngle(_ finding: Finding, _ claim: Claim, _ before: Derivation) -> Finding {
        guard finding.rank < 3, let (f, u, value) = claim.chain.flatMap(ratio) else { return finding }
        let isRight = hasRightSign(f, u, value, before), name = Expr.function(f, u)
        if isRight == false {
            state.claim = Strand(written: claim, truth: .chain(Chain(name, .equal, value.negated)), fault: line, line: line)
            return .wrong(Mistake(.trigValue, "In the quadrant where this angle lies, \(name.inline) is \(value.number() < 0 ? "positive" : "negative").", weight: 7), correction: "\(name.latex)=\(value.negated.latex)")
        }
        guard case .incomplete(let mistake, _) = finding, [.lostSolution, .missingPlusMinus].contains(mistake.kind), before.trail.claims.flatMap(\.written.chains).contains(where: { chain in ratio(chain).map { $0.1 == u && $0.0 != f } == true }) || isFromSquares(u, before) else { return finding }
        return isRight == true ? .correct() : .correct(note: "The other sign is possible as well: $\(name.latex)=\(value.negated.latex)$. It depends on the quadrant of the angle.")
    }
}
