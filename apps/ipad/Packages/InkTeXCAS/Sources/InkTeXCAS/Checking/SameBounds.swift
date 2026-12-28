import Foundation

/// Slips in a line where every integral and every bracket has the same bounds: they are explained as without the bounds.
extension Identity {
    /// `\int_{0}^{1}x^{2}e^{x}\,dx = [x^{2}e^{x}]_{0}^{1}-\int_{0}^{1}xe^{x}\,dx` for `\int x^{2}e^{x}\,dx = x^{2}e^{x}-\int xe^{x}\,dx`
    func sameBounds(_ old: Expr, _ new: Expr) -> Diagnosis? {
        guard new.contains(where: { if case .integral = $0 { return true } else { return false } }), !old.hasIndefiniteIntegral, !new.hasIndefiniteIntegral, let (x, from, to) = bounds(old + new) else { return nil }
        func open(_ e: Expr) -> Expr? {
            guard e.terms.allSatisfy({ term in term.contains(where: \.hasBounds) }) else { return nil }
            return e.map { node -> Expr in
                switch node {
                case .integral(let a, x, _?, _?): return .integral(a, by: x, from: nil, to: nil)
                case .evaluated(let f, x, _?, _): return f
                default: return node
                }
            }
        }
        guard let a = open(old), let b = open(new), a.hasIndefiniteIntegral, !a.hasInnerIntegral, !b.hasInnerIntegral, case .different(let found?) = integrals(a, b, true) else { return nil }
        let right = found.right.flatMap { right -> Expr? in
            let done = right.terms.filter { !$0.hasIndefiniteIntegral && $0.depends(on: x) }, left = right.terms.filter(\.hasIndefiniteIntegral)
            guard done.count + left.count == right.terms.count, !done.contains(where: { $0.variables.contains(where: Expr.isConstantOfIntegration) }) else { return nil }
            let rest = left.map { $0.map { node -> Expr in if case .integral(let a, x, nil, nil) = node { return .integral(a, by: x, from: from, to: to) } else { return node } } }
            return .total((done.isEmpty ? [] : [.evaluated(.total(done), by: x, from: from, to: to)]) + rest)
        }
        return Diagnosis(mistake: found.mistake, correction: right?.latex, right: right, isExplained: found.isExplained, isOpen: right == nil)
    }

    /// The letter and the bounds, if they are the same everywhere.
    private func bounds(_ e: Expr) -> (x: String, from: Expr, to: Expr)? {
        var first: (x: String, from: Expr, to: Expr)?, isSame = true
        e.visit { node in
            let own: (x: String, from: Expr, to: Expr)
            switch node {
            case .integral(_, let x, let from?, let to?): own = (x, from, to)
            case .evaluated(_, let x, let from?, let to): own = (x, from, to)
            default: return
            }
            if let first { isSame = isSame && first == own } else { first = own }
        }
        return isSame ? first : nil
    }
}
