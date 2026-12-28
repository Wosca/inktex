import Foundation

/// Slips with the constant of integration on the way to `y = ...`.
extension EquationDiagnosis {
    /// `y = \tan x+C` for `\arctan y = x+C`, or `y = Ce^{2x}-3` for `\ln|y-3| = 2x+C`.
    func constant(_ old: Chain, _ new: Chain) -> Found? {
        guard old.isEquation, new.isEquation, let y = new.solvedName, y != old.solvedName, !Expr.isConstantOfIntegration(y), let value = new.right?.expr, let left = old.left?.expr, let right = old.right?.expr,
              let c = value.variables.sorted().first(where: { name in Expr.isConstantOfIntegration(name) && [left, right].contains { $0.terms.contains(.variable(name)) } }), let path = Isolation(left, right, for: y, algebra) else { return nil }
        return outside(path, y, value, c) ?? asFactor(path, y, value, c)
    }

    private func written(_ e: Expr) -> Expr { form(e).map(algebra.expr).map { $0.size(limit: 60) <= e.size(limit: 60) ? $0 : e } ?? e }

    /// The constant is added at the end, although it was there before.
    private func outside(_ path: Isolation, _ y: String, _ value: Expr, _ c: String) -> Found? {
        /// `\tan`, `e^{x}` or a root, which takes the constant in
        func isCurved(_ e: Expr) -> Bool {
            switch e {
            case .function(let f, _): return f != .abs
            case .power, .root, .log: return true
            case .quotient(_, let d): return d.depends(on: y)
            case .negative(let u): return isCurved(u)
            default: return false
            }
        }
        guard value.terms.contains(.variable(c)), path.steps.contains(where: { isCurved($0.before) }), let right = path.rights.last else { return nil }
        let rest = value - .variable(c)
        func open(_ e: Expr) -> Expr { e.map { if case .function(.abs, let u) = $0 { return u } else { return $0 } } }
        for sign in right.hasPlusMinus ? [1, -1] : [1] {
            let whole = right.withSign(sign)
            guard budget.check(), case let bare = whole.replacing(c, with: .zero), [bare, written(bare)].contains(where: { Compare.values(rest, open($0)).isEqual }), !Compare.values(value, whole).isEqual else { continue }
            let side = path.rights.first { $0.depends(on: c) } ?? whole
            return Found(mistake: Mistake(.differentialEquation, "The $\(c)$ was there before you solved for \(Expr.variable(y).inline). So work with the whole side \(side.inline), and do not add $\(c)$ at the end.", weight: 6), right: Chain(.variable(y), .equal, right.map { if case .root(let a, let n) = $0 { return .root(written(a), index: n) } else { return $0 } }.neat))
        }
        return nil
    }

    /// Without the logarithm the constant is a factor: `y-3 = Ce^{2x}`. The slip is in what comes next.
    private func asFactor(_ path: Isolation, _ y: String, _ value: Expr, _ c: String) -> Found? {
        guard let i = path.steps.lastIndex(where: { if case .function(.ln, _) = $0.before { return true } else { return false } }) else { return nil }
        let exponent = path.rights[i], start = written(exponent.replacing(c, with: .zero)), slope = written(exponent.replacing(c, with: .one) - start)
        // x\ln y = x^{2}+C has no such factor.
        guard slope.variables.isDisjoint(with: ["x", "t", "s", "\\theta"]), !slope.isZero, budget.check(), Compare.values(exponent, start + slope * .variable(c)).isEqual else { return nil }
        let bare = path.rights[i + 1].replacing(c, with: .zero)
        var side = path.steps[i].after
        if case .function(.abs, let u) = side { side = u }
        // The constant takes the sign.
        let right = written(.multiply([.variable(c), bare.map { if case .function(.abs, let u) = $0 { return u } else { return $0 } }]))
        guard side.name == nil, let rest = Isolation(side, right, for: y, algebra)?.rights.last, !rest.hasPlusMinus, !Compare.values(rest, value).isEqual else { return nil }
        func mistake() -> Mistake {
            // y = Ce^{x^{2}}-1 for \ln|y+1| = \frac{x^{2}}{2}+C: all but the exponent
            func moving(_ e: Expr) -> Expr { written(e - e.replacing(c, with: .zero)) }
            let own = moving(value), wanted = moving(rest)
            if Compare.values(value.replacing(c, with: .zero), rest.replacing(c, with: .zero)).isEqual, !own.isZero, Compare.values(own, wanted) == .different, own.contains(where: { if case .power(.constant(.e), _) = $0 { return true } else { return false } }) {
                return Mistake(.differentialEquation, i > 0 ? "Check the exponent of $e$. First get \(path.steps[i].before.inline) alone on one side." : "Check the exponent of $e$: it is the whole right side of $\(path.steps[i].before.latex)=\(exponent.latex)$, apart from $\(c)$.", weight: 6)
            }
            if let found = explain(Chain(side, .equal, right), .relation(Chain(.variable(y), .equal, value))), found.mistake.weight >= 5 { return found.mistake }
            return Mistake(.differentialEquation, "Solve $\(side.latex)=\(right.latex)$ for \(Expr.variable(y).inline) again.", weight: 3)
        }
        return Found(mistake: mistake(), right: Chain(.variable(y), .equal, .total(written(rest).terms.positiveFirst)))
    }
}
