import Foundation

/// Numbers that make expressions 0, whatever the value of a variable is.
enum Unknowns: Equatable {
    case values([String: Expr])
    case impossible
    /// Too few conditions, or something else than a linear one.
    case open
}

extension Algebra {
    /// `A = 0` and `B = 3` for `A\cos x+(B-3)\sin x`: the letters for which all expressions are 0 for every x.
    func unknowns(_ letters: [String], cancelling all: [Expr], by x: String?) -> Unknowns {
        let atoms = letters.map { atom(.variable($0)) }
        var rows: [[Fraction]] = []
        for e in all {
            guard let f = form(e) else { return .open }
            // What stands in front of 1, x, e^{x}, \sin x, ... has to be 0.
            var parts: [Monomial: Poly] = [:]
            for (monomial, value) in f.top.terms {
                var (own, rest) = (Monomial.one, Monomial.one)
                for (atom, power) in monomial.powers {
                    if let x, self.atoms[atom].depends(on: x) { own = own * Monomial(atom: atom, power: power) } else { rest = rest * Monomial(atom: atom, power: power) }
                }
                parts[own, default: .zero] = parts[own, default: .zero] + Poly(rest, value)
            }
            for part in parts.values {
                guard part.terms.keys.allSatisfy({ m in atoms.reduce(0) { $0 + m.power(of: $1) } < 2 }) else { return .open }
                let known = atoms.reduce(part) { $0.coefficients(in: $1)[0] }
                rows.append(atoms.map { atom in Fraction(part.degree(in: atom) == 1 ? part.coefficients(in: atom)[1] : .zero) } + [Fraction(-known)])
            }
        }
        let n = letters.count
        guard !rows.isEmpty, rows.count < 40, let (solved, pivots) = try? rowReduced(rows, columns: n) else { return .open }
        if solved.dropFirst(pivots.count).contains(where: { !$0[n].isZero }) { return .impossible }
        guard pivots.count == n else { return .open }
        return .values(Dictionary(uniqueKeysWithValues: zip(letters, solved).map { ($0, expr($1[n])) }))
    }
}
