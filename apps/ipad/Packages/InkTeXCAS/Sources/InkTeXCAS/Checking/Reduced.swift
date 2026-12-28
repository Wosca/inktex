import Foundation

/// A formula in which a condition leaves one letter less: `A(x) = x(20-x)` after `A = xy` and `x+y = 20`.
extension Judge {
    /// Judges a new formula for a quantity that has one already. `nil` if it is no such line.
    mutating func reduced(_ chain: Chain, _ step: Step) -> Finding? {
        guard chain.relations.first == .equal, let left = chain.left?.expr, let new = chain.sides[1]?.expr, let name = quantity(left), !new.variables.isEmpty, !new.usesCalculus, !new.hasUnknownFunction, !new.depends(on: name),
              let old = formula(of: name), case let gone = old.variables.subtracting(new.variables), gone.count == 1, let letter = gone.first, new.variables.isSubset(of: old.variables), let value = solved(letter, among: new.variables, without: name) else { return nil }
        let right = old.replacing(letter, with: value), result = self.chain(chain, step)
        // x(20+x) is not multiplied out yet, so the slip is in what was put in.
        guard result.rank < 2 || new.terms.count == 1 && new.unsigned.1.factors.contains(where: { $0.terms.count > 1 }), !right.hasUnknownFunction else { return result }
        let verdict = identity.compare(right, new)
        if verdict.isEqual { return result == .silent && chain.sides.count == 2 ? .correct() : result }
        guard case .different(let found?) = verdict, found.isExplained, found.mistake.weight >= 4 else { return result }
        let hint = "Put $\(letter)=\(value.latex)$ into \(old.inline) again."
        return .wrong(Mistake(.substitution, hint, weight: 5), correction: right.latex).naming(chain.sides[0]!.latex)
    }

    /// `A` or `A(x)`
    private func quantity(_ e: Expr) -> String? {
        if case .apply(let name, 0, let arguments) = e { return arguments.allSatisfy { $0.name != nil } ? name : nil }
        return e.name
    }

    private func formula(of name: String) -> Expr? {
        let result = state.scope.functions[name]?.body ?? state.known.last { $0.isEquation && $0.solvedName == name }?.right?.expr ?? state.scope.values[name]
        return result.flatMap { $0.variables.count > 1 && !$0.usesCalculus && !$0.hasMatrix ? $0 : nil }
    }

    /// `y = 20-x` from the condition `x+y = 20`
    private func solved(_ letter: String, among names: Set<String>, without name: String) -> Expr? {
        for fact in state.known.reversed() where fact.isEquation && fact.exprs.count == 2 {
            let letters = fact.exprs.variables
            guard letters.contains(letter), letters.count > 1, letters.subtracting([letter]).isSubset(of: names), !letters.contains(name) else { continue }
            if fact.solvedName == letter, let value = fact.right?.expr { return value }
            guard let f = algebra.form(fact.exprs[0] - fact.exprs[1]), case let c = f.top.coefficients(in: algebra.atom(.variable(letter))), c.count == 2, let value = try? algebra.divide(Fraction(-c[0]), Fraction(c[1])) else { return nil }
            return algebra.solved(algebra.expr(value))
        }
        return nil
    }
}
