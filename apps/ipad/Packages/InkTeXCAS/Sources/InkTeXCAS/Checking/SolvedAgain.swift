import Foundation

extension Judge {
    /// `x = \pm a` below `x = \pm\sqrt{a}` and `x^{2} = a`: the solution was right and got wrong when it was written in another way.
    /// `I = \frac{U}{2R}` below `I = \frac{U}{R}` may be about another resistor, so a factor alone says nothing.
    mutating func solvedAgain(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard current.fault == nil, let a = current.written.chain, let b = new.chain, a.isEquation, b.isEquation, a.exprs.count == 2, b.exprs.count == 2, let x = a.solvedName, b.solvedName == x, case let (p, q) = (a.exprs[1], b.exprs[1]), !p.variables.isEmpty, p.variables == q.variables, p.hasPlusMinus == q.hasPlusMinus,
              let start = state.known.last(where: { $0.isEquation && $0.exprs.count == 2 && $0.solvedName != x && $0.variables == a.variables }), fit(.chain(start), new) == .different else { return nil }
        if !p.hasPlusMinus, algebra.form(.quotient(p, q)).map({ $0.constant != nil }) ?? true { return nil }
        // y = x+1 below y = 4-x may be the second equation of a system. One term for another is not.
        let least = p.terms.count == 1 && q.terms.count == 1 ? 1 : 3
        guard let found = [Claim.chain(start), current.written].compactMap({ explain($0, new) }).max(by: { $0.mistake.weight <= $1.mistake.weight }), found.mistake.weight >= least else { return nil }
        fail(new, current)
        return .wrong(found.mistake, correction: found.latex ?? a.latex)
    }
}
