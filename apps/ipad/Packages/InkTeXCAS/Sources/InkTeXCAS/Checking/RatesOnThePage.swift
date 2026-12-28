import Foundation

extension Derivation {
    /// Every letter in use, and the formulas of those that have one: the parser asks what `y` is in `\\frac{dy}{dx}4\\cos x`.
    var formulas: (Set<String>, [String: Expr]) {
        var letters = claim?.written.variables ?? [], formulas = scope.values.filter { !$0.value.variables.isEmpty && !$0.value.hasMatrix }
        for chain in known { letters.formUnion(chain.variables) }
        for e in claim?.written.exprs ?? [] { e.visit { if case .apply(let name, _, _) = $0 { letters.insert(name) } } }
        if let expression { letters.formUnion(expression.written.variables) }
        if let flow { letters.insert(flow.y) }
        for (name, f) in scope.functions { formulas[name] = f.body }
        if let chain = claim?.written.chain, let name = chain.solvedName, let body = chain.right?.expr { formulas[name] = body }
        return (letters, formulas)
    }
}

extension Judge {
    /// `\\frac{dy}{dx} = 4\\cos x = -4\\sin x`: the function and its derivative are joined by an equals sign, with the right derivative or with a slip in it.
    func derivedInside(_ line: Line, _ mistake: Mistake) -> (Mistake, String)? {
        guard [.trigIdentity, .notEqual, .coefficient, .arithmetic].contains(mistake.kind), let step = line.steps.last, let chain = step.claim.chain, chain.sides.count > 2, chain.relations.allSatisfy({ $0 == .equal }), let left = chain.left?.expr else { return nil }
        let x: String
        switch left {
        case .apply(_, 1, let places): guard places.count == 1, let name = places[0].name else { return nil }; x = name
        case .derivative(let a, let name, 1) where a.name != nil && a.name != name: x = name
        default: return nil
        }
        for (a, b) in zip(chain.sides.dropFirst(), chain.sides.dropFirst(2)) {
            guard let a, let b, a.expr.depends(on: x), b.expr.depends(on: x), !a.expr.usesCalculus, !b.expr.usesCalculus, !a.expr.hasMatrix, !b.expr.hasMatrix, !identity.compare(a.expr, b.expr, explains: false).isEqual else { continue }
            let rate = a.expr.differentiated(by: x), diagnosis = DerivativeDiagnosis(algebra: algebra, budget: budget), whole = "\\frac{d}{d\(x)}\\left(\(a.latex)\\right)"
            guard !rate.isUndefined else { return nil }
            if Compare.values(rate, b.expr).isEqual {
                return (Mistake(.derivative, "$\(b.latex)$ is the derivative of $\(a.latex)$, so there is no equals sign between them.", weight: 6), "\(whole)=\(b.latex)")
            }
            guard let slip = diagnosis.slip(a.expr, x, b.expr), slip.weight >= 5, slip.kind == .trigDerivative else { return nil }
            return (slip, "\(whole)=\(diagnosis.result(a.expr, by: [x]).latex)")
        }
        return nil
    }
}

extension Line {
    /// `\\frac{dy}{dx}x^{2} = \\ldots` with something that is not a line in front of the equals sign. `\\frac{dy}{dx}x = 3` may be about a `y`.
    var hasRateOfCurve: Bool {
        rateNote != nil && steps.contains { step in
            step.claim.exprs.contains { if case .derivative(let a, _, _) = $0 { return a.writtenDegree > 1 } else { return false } }
        }
    }
}
