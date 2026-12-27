import Foundation

/// Lines that use an equation for a letter to work something out instead of solving it: `P^{2} = P` gives `P^{3} = P`, and `x^{2} = x+1` gives `x^{-1} = x-1`.
extension Judge {
    /// `nil` leaves the line to the other rules. The equation above goes on to count.
    mutating func powerRelation(_ chain: Chain) -> Finding? {
        guard chain.relations.allSatisfy({ $0 == .equal }), chain.modulus == nil, chain.sides.count > 1, chain.sides[0] != nil,
              chain.variables.count < 4, let (ring, relation) = powerRing(chain) else { return nil }
        let unit = relation.variables.union(chain.variables).intersection(ring.units).first ?? ((relation.sides + chain.sides).contains { $0?.latex.contains("I") == true } ? "I" : nil)
        let isMatrix = MatrixLetters.isName(ring.name) && (state.letters.areMatrices || unit != nil)
        var isInverse = false, isPower = false
        if case .power(.variable(ring.name), let n) = chain.exprs[0], let n = n.int { (isInverse, isPower) = (n < 0, n < 0 || n > ring.degree) }
        // x^{3} = x^{2}+x is looked at link by link.
        guard isInverse || isMatrix || isPower && MatrixLetters.isName(ring.name) else { return nil }
        // A^{2} = E has many more solutions than A = E and A = -E.
        if isMatrix, chain.exprs[0].name == ring.name { return .silent }
        let values = chain.exprs.map(ring.value)
        guard !values.contains(nil) else { return nil }
        let last = chain.exprs[chain.exprs.count - 1]
        guard let i = values.indices.dropFirst().first(where: { values[$0] != values[$0 - 1] }) else {
            state.expression = Strand(written: last, line: line)
            return .correct()
        }
        // On its own it may be the next question.
        guard i > 1 || isInverse && isMatrix, !state.hasGap else { return nil }
        let right = ring.expr(values[0]!, unit: isMatrix ? unit ?? "E" : nil)
        let hint = i > 1 ? "This is not the same as the part before it, even with $\(relation.latex)$." : "Multiply this by \(Expr.variable(ring.name).inline) to check. With $\(relation.latex)$ the result is not the identity matrix."
        state.expression = Strand(written: last, truth: right, fault: line, line: line)
        return .wrong(Mistake(.substitution, hint, weight: 5), correction: Chain(chain.exprs[0], .equal, right).latex)
    }

    /// `A = E \text{ or } A = -E` is not all that `A^{2} = E` allows, and no slip that the rules for numbers know.
    func areMatrixSolutions(_ all: [Claim]) -> Bool {
        guard case .chain(let first)? = all.first, let name = first.exprs.first?.name, MatrixLetters.isName(name), let (ring, relation) = powerRing(first) else { return false }
        return state.letters.areMatrices || !relation.variables.isDisjoint(with: ring.units)
    }

    /// The equation above for the only letter of `chain`.
    private func powerRing(_ chain: Chain) -> (PowerRing, Chain)? {
        for relation in [state.claim?.written.chain, state.letters.relation].compactMap({ $0 }) {
            let names = relation.variables.subtracting(MatrixLetters.units)
            guard names.count == 1, let name = names.first, chain.variables.contains(name) else { continue }
            let units: Set<String> = MatrixLetters.isName(name) ? MatrixLetters.units : []
            guard chain.variables.subtracting(units) == [name], let ring = PowerRing(relation, name, units: units) else { continue }
            return (ring, relation)
        }
        return nil
    }
}
