import Foundation

extension Judge {
    /// `x+1 = x+3` below `x(x+1) = x(x+3)`: both sides were divided by `x`, and `x = 0` was the only solution.
    mutating func dividedAway(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard current.fault == nil, let x = single(new), let factor = divisor(from: current.written, to: new, x) else { return nil }
        let lost = solver.solve(factor, .zero, for: x).roots.filter { includes(current.written, x, $0.value) && !includes(new, x, $0.value) }
        guard !lost.isEmpty else { return nil }
        advance(new, current)
        state.pending.append(.init(line: line, x: x, values: lost.map(\.value), parent: current.written, parts: [new]))
        return .incomplete(Mistake(.lostSolution, "\(text(x, lost)) also \(lost.count == 1 ? "works. It" : "work. They") got lost when you divided by \(factor.inline)."), correction: solutions(current.written, x))
    }

    /// `x-2` for `x+1 = 5` below `(x-2)(x+1) = 5(x-2)`
    func divisor(from old: Claim, to new: Claim, _ x: String) -> Expr? {
        guard single(old) == x, single(new) == x, let a = old.chain, let b = new.chain, a.isEquation, b.isEquation, a.exprs.count == 2, b.exprs.count == 2, !b.exprs.contains(where: \.isZero),
              let part = algebra.form(.quotient(a.exprs[0], b.exprs[0])), part.isPolynomial, part.constant == nil, algebra.form(.quotient(a.exprs[1], b.exprs[1])) == part else { return nil }
        return algebra.expr(part)
    }
}
