import Foundation

/// `f(1) = 0` for `f(x) = \frac{x+1}{x-1}`: there is no value where a denominator is zero, or a negative number stands under a root.
extension Judge {
    func missingValue(_ chain: Chain, _ before: Derivation) -> Finding? {
        guard chain.sides.count == chain.exprs.count, case .apply(let name, 0, let places)? = chain.left?.expr, places.count == 1, places[0].variables.isEmpty, places[0].number().isFinite, let f = before.scope.functions[name], f.parameters.count == 1, case let x = f.parameters[0], f.body.variables == [x], !f.body.usesCalculus, !f.body.hasUnknownFunction else { return nil }
        // With x \neq 1 on the page the value at 1 may be a definition of its own.
        guard chain.exprs.dropFirst().allSatisfy({ $0.variables.isEmpty && $0.number().isFinite }), !before.latex.contains("\\ne") else { return nil }
        let place = places[0], whole = f.body.inOneFraction
        func value(_ e: Expr) -> Double { e.number([x: place.number()]) }
        var hint: String?, kind = MistakeKind.divisionByZero
        if abs(value(whole.bottom)) < 1e-9, abs(value(whole.top)) > 1e-6 { hint = "The denominator \(whole.bottom.inline) is $0$ for $\(x)=\(place.latex)$" }
        if hint == nil, case .function(.tan, let u)? = f.body.terms.lazy.flatMap(\.factors).first(where: { if case .function(.tan, _) = $0 { return true } else { return false } }), abs(cos(value(u))) < 1e-9 { hint = "The tangent is $\\frac{\\sin}{\\cos}$, and the cosine is $0$ here" }
        if hint == nil, !f.body.isComplex, chain.exprs.allSatisfy({ !$0.isComplex }) {
            var under: Expr?
            _ = f.body.contains { if under == nil, case .root(let a, let n) = $0, let n = n.int, n % 2 == 0, value(a) < -1e-9 { under = a }; return under != nil }
            if let a = under { (kind, hint) = (.domain, "$\(algebra.neat(a.replacing(x, with: place)).latex)$ stands under the root here, and the root of a negative number is not real") }
        }
        return hint.map { .wrong(Mistake(kind, "\($0), so $\(name)(\(place.latex))$ has no value.", weight: 7)) }
    }
}
