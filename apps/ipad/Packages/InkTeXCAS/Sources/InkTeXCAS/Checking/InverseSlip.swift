import Foundation

extension MathFunction {
    /// `\sin` for `\arcsin`, and the name for the reader
    private static let origins: [MathFunction: (MathFunction, name: String?)] = [
        .arcsin: (.sin, "sine"), .arccos: (.cos, "cosine"), .arctan: (.tan, "tangent"), .arcsec: (.sec, "secant"), .arccsc: (.csc, "cosecant"), .arccot: (.cot, "cotangent"), .arsinh: (.sinh, nil), .arcosh: (.cosh, nil), .artanh: (.tanh, nil)
    ]
    var origin: (function: MathFunction, name: String?)? { Self.origins[self].map { ($0.0, $0.name) } }
}

extension Judge {
    /// `\sin^{-1}x = \frac{1}{\sin x}`, on one line or on two: the inverse function was taken for one divided by the function. Who starts with `\frac{1}{\sin x}` and goes on with `\sin^{-1}x` only writes it badly.
    func inverseSlip(_ all: Line, below start: Derivation) -> Mistake? {
        for step in all.steps {
            guard let chain = step.claim.chain, chain.relations.allSatisfy(\.claimsEquality) else { continue }
            let isRule = chain.sides.count == 2 && chain.sides[0] != nil
            var pairs = zip(chain.sides, chain.sides.dropFirst()).compactMap { a, b in a.flatMap { a in b.map { (a.expr, $0.expr) } } }
            let new = chain.sides.count == 1 ? chain.sides[0] : chain.sides[1]
            if chain.sides.count == 1 || chain.sides[0] == nil {
                if let old = start.expression?.written, let new { pairs.append((old, new.expr)) }
            } else if let name = chain.sides[0]?.expr.name, let new, let old = start.claim?.written.chain, old.isEquation, old.sides.count == 2 {
                if old.solvedName == name { pairs.append((old.exprs[1], new.expr)) }
                // x = \frac{1}{\sin 0.5} below \sin x = 0.5
                for (a, b) in [(old.exprs[0], old.exprs[1]), (old.exprs[1], old.exprs[0])] {
                    if case .function(let f, .variable(name)) = a, let inverse = MathFunction.allCases.first(where: { $0.origin?.function == f }) { pairs.append((.function(inverse, b), new.expr)) }
                }
            }
            let latex = all.steps.map(\.latex).joined() + start.latex
            for (i, (a, b)) in pairs.enumerated() { if let mistake = inverseSlip(a, b, latex) ?? (isRule && i == 0 ? inverseSlip(b, a, latex) : nil) { return mistake } }
        }
        return nil
    }

    /// `2\sin^{-1}x+1` and `\frac{2}{\sin x}+1`. In `\sin^{-1}x\cos x` the reciprocal may well be meant.
    private func inverseSlip(_ old: Expr, _ other: Expr, _ latex: String) -> Mistake? {
        func isInverse(_ e: Expr) -> Bool { if case .function(let f, _) = e { return f.origin != nil } else { return false } }
        guard old.contains(where: isInverse), !other.contains(where: isInverse) else { return nil }
        var slip: (inverse: MathFunction, function: MathFunction, name: String?, angle: Expr)?
        var terms: [Expr] = []
        for term in old.terms {
            let (isNegative, plain) = term.unsigned
            var parts = plain.factors
            guard let i = parts.firstIndex(where: isInverse), case .function(let f, let u) = parts[i], let (function, name) = f.origin else {
                guard !term.contains(where: isInverse) else { return nil }
                terms.append(term)
                continue
            }
            slip = slip ?? (f, function, name, u)
            parts[i] = .quotient(.one, .function(function, u))
            // \sin^{-1}30^{\circ} can only mean the reciprocal.
            guard parts.indices.allSatisfy({ $0 == i || parts[$0].rational != nil }), !u.contains(where: { e in if case .degrees = e { return true } else { return e == .pi || isInverse(e) } }) else { return nil }
            terms.append(isNegative ? .negative(.multiply(parts)) : .multiply(parts))
        }
        guard let (inverse, function, name, u) = slip, Compare.values(.add(terms), other).isEqual else { return nil }
        let below = Expr.function(function, u), own = latex.contains("^{-1}") ? "\\\(function.rawValue)^{-1}" + below.latex.dropFirst(function.rawValue.count + 1) : Expr.function(inverse, u).latex
        return Mistake(.wrongInverse, name.map { "$\(own)$ is the angle whose \($0) is \(u.inline), not one divided by \(below.inline)." } ?? "$\(own)$ belongs to the inverse function of $\\\(function.rawValue)$. It is not one divided by \(below.inline).", weight: 9)
    }
}
