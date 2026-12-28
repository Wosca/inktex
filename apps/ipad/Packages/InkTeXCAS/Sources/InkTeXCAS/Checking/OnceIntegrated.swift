import Foundation

/// `r^{2}\frac{dV}{dr} = -\frac{k}{3}r^{3}+C` below `\frac{1}{r^{2}}\frac{d}{dr}\left(r^{2}\frac{dV}{dr}\right) = -k`: both sides are integrated, and a derivative is still left.
extension Judge {
    mutating func integratedOnce(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard let old = current.written.chain, let chain = new.chain, old.isEquation, chain.isEquation, old.exprs.count == 2, chain.exprs.count == 2, chain.exprs[0].hasOpenPart, !chain.exprs[1].hasOpenPart, !chain.exprs[1].hasIndefiniteIntegral else { return nil }
        for (side, other) in [(old.exprs[0], old.exprs[1]), (old.exprs[1], old.exprs[0])] {
            guard !other.hasOpenPart, let (body, x, factor) = Self.outerDerivative(side), body.hasOpenPart, !factor.hasOpenPart else { continue }
            guard let scale = algebra.form(.quotient(chain.exprs[0].lettered, body.lettered))?.constant, !scale.isZero else { return nil }
            let wanted = tidy(.multiply([Expr(scale), .quotient(other, factor)])), found = chain.exprs[1].differentiated(by: x)
            // y in y'' = -y changes with x, too.
            guard !found.isUndefined, wanted.variables.union(found.variables).isDisjoint(with: body.openNames) else { return nil }
            let verdict = found == wanted ? .equal : Compare.values(found, wanted)
            if verdict.isEqual {
                advance(new, current)
                let hasConstant = chain.exprs[1].terms.contains { !$0.depends(on: x) && !$0.variables.isEmpty && !$0.variables.isSubset(of: current.written.variables) }
                return .correct(note: hasConstant ? nil : "The constant of integration is left out here. That is right only if it is $0$ in this question.", follows: current.fault)
            }
            guard verdict == .different else { return nil }
            fail(new, current)
            let right = wanted.antiderivative(by: x, algebra).map { algebra.written($0, by: x) }
            return .wrong(Mistake(.integral, "Differentiate to check: the right side gives \(tidy(found).inline), but above it is \(wanted.inline).", weight: 6), correction: right.map { "\(chain.exprs[0].latex)=\(Printer.join($0.latex, "+C"))" }, follows: current.fault)
        }
        return nil
    }

    /// `U`, `x` and `r^{2}` for `\frac{1}{r^{2}}\frac{d}{dr}U`, which is divided by `r^{2}`: the other side has to be multiplied with it.
    private static func outerDerivative(_ e: Expr) -> (body: Expr, x: String, factor: Expr)? {
        switch e {
        case .derivative(let body, let x, 1): return (body, x, .one)
        case .negative(let a): return outerDerivative(a).map { ($0.body, $0.x, $0.factor.negated) }
        case .quotient(let a, let b): return outerDerivative(a).map { ($0.body, $0.x, .divide($0.factor, b)) }
        case .product(let all):
            let found = all.enumerated().compactMap { i, a in outerDerivative(a).map { (i, $0) } }
            guard found.count == 1 else { return nil }
            let rest = all.enumerated().filter { $0.offset != found[0].0 }.map(\.element)
            return (found[0].1.body, found[0].1.x, .multiply(rest + [found[0].1.factor]))
        default: return nil
        }
    }
}

private extension Expr {
    /// `V` in `r^{2}\frac{dV}{dr}`, and `y` in `xy'`
    var openNames: Set<String> {
        var names: Set<String> = []
        _ = contains { node in
            switch node {
            case .derivative(.variable(let y), _, _), .apply(let y, _, _): names.insert(y)
            default: break
            }
            return false
        }
        return names
    }
}
