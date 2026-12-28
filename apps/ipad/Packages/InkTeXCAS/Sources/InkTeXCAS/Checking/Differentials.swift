import Foundation

/// Values of differentials: `dy = 1.2` for `dy = 3x^{2}\,dx` with `x = 2` and `dx = 0.1`.
extension Judge {
    /// `nil` leaves the line to the rules for `du = 3`, where only the `dx` is missing.
    mutating func differentialValue(_ w: String, _ written: Expr) -> Finding? {
        let name = "d" + w, lines = [state.slopes.rates?.written, state.claim?.written.chain].compactMap { $0 } + state.known.reversed()
        let own = lines.first { $0.isEquation && $0.solvedName == name && $0.right?.expr.variables.contains(where: Expr.isDifferential) == true }?.right?.expr
        guard let formula = own ?? whole(w), !formula.variables.isEmpty else { return nil }
        let values = Dictionary(uniqueKeysWithValues: formula.variables.compactMap { letter in known(letter).map { (letter, $0) } })
        guard values.count == formula.variables.count else {
            // du = 2 for u = 3x+1 is wrong for every dx = 1, but dy = 1.2 for y = x^{3} may belong to any place.
            return formula.variables.allSatisfy(Expr.isDifferential) && values.isEmpty ? nil : .silent
        }
        let right = formula.replacing(values), fault = state.integration.slopes[w]?.fault
        guard !right.isUndefined else { return .silent }
        if Compare.values(right, written, rough: algebra.rough).isEqual || Compare.values(right, written, isApproximate: true).isEqual && written.hasDecimals { return .correct(follows: fault) }
        guard fault == nil else { return .silent }
        let letters = values.keys.sorted { (Expr.isDifferential($0) ? 1 : 0, $0) < (Expr.isDifferential($1) ? 1 : 0, $1) }
        let list = letters.compactMap { letter in values[letter].map { "$\(letter)=\($0.latex)$" } }
        let places = list.count > 1 ? list.dropLast().joined(separator: ", ") + " and " + list[list.count - 1] : list[0]
        return .wrong(Mistake(.substitution, "Put \(places) into \(formula.inline) again.", weight: 4), correction: "\(name)=\(tidy(right).latex)")
    }

    /// `3x^{2}\,dx` for w = y after `y = x^{3}`
    private func whole(_ w: String) -> Expr? {
        guard let body = curveValue(w), !body.hasMatrix, body.variables.count == 1, let z = body.variables.first, z != w else { return nil }
        let slope = body.differentiated(by: z)
        return slope.isUndefined ? nil : .multiply([DerivativeDiagnosis(algebra: algebra, budget: budget).shaped(slope), .variable("d" + z)])
    }
}
