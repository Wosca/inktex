import Foundation

extension [Expr] {
    /// `\frac{1}{x-1}-\frac{1}{x+1}`, where a sum would begin with a minus.
    var positiveFirst: [Expr] {
        guard first?.unsigned.isNegative == true, let i = firstIndex(where: { !$0.unsigned.isNegative && $0.name != "C" }) else { return self }
        return [self[i]] + self[..<i] + self[(i + 1)...]
    }
}

extension Algebra {
    /// An antiderivative the way it is written by hand: every term on its own, powers of a sum left as they are, no plain numbers at the end.
    /// `\frac{(2x+1)^{4}}{8}` rather than `2x^{4}+4x^{3}+3x^{2}+x+\frac{1}{8}`.
    func written(_ antiderivative: Expr, by x: String) -> Expr {
        let terms = opened(antiderivative).compactMap { term -> Expr? in term.depends(on: x) || !term.variables.isEmpty ? polished(term) : nil }
        // Like terms belong together: 2x^{2}-x^{2}
        var kept: [(shape: Expr, factor: Rational, term: Expr)] = []
        for term in terms {
            let (factor, shape) = scaled(term)
            if let i = kept.firstIndex(where: { $0.shape == shape }) {
                kept[i].factor = kept[i].factor + factor
                kept[i].term = polished(.multiply([Expr(kept[i].factor), shape]))
            } else { kept.append((shape, factor, term)) }
        }
        return .total(kept.filter { !$0.factor.isZero }.map(\.term))
    }

    /// The terms with the brackets around them opened: `-(a-b)` and `\frac{a+b}{2}` become two each.
    private func opened(_ e: Expr) -> [Expr] {
        switch e {
        case .sum(let all): return all.flatMap(opened)
        case .negative(let a): return opened(a).map(\.negated)
        case .quotient(let a, let b) where a.terms.count > 1 && b.variables.isEmpty: return opened(a).map { .quotient($0, b) }
        case .product(let all):
            guard let i = all.firstIndex(where: { $0.unsigned.1.terms.count > 1 }), all.indices.allSatisfy({ $0 == i || all[$0].variables.isEmpty }) else { return [e] }
            return opened(all[i]).map { .multiply(all.indices.filter { $0 != i }.map { all[$0] } + [$0]) }
        default: return [e]
        }
    }

    private func scaled(_ term: Expr) -> (Rational, Expr) {
        var parts = Pieces()
        parts.collect(term, .one)
        let factor = parts.factor
        parts.factor = .one
        return (factor, parts.expr)
    }

    private func polished(_ term: Expr) -> Expr {
        var parts = Pieces()
        parts.collect(term, .one)
        parts.bases = parts.bases.map { base, power in (tidied(base), power) }
        return parts.expr
    }

    /// Arguments of functions in their short form, but no power of a sum multiplied out.
    private func tidied(_ e: Expr) -> Expr {
        switch e {
        case .function(.abs, let u):
            let inside = tidied(u)
            return isAlwaysPositive(inside) ? inside : .function(.abs, inside)
        case .function(let name, let u): return .function(name, tidied(u))
        case .power(let a, let n): return .power(tidied(a), tidied(n))
        case .variable, .number, .constant: return e
        default:
            guard let f = form(e) else { return e }
            let plain = expr(f)
            return plain.size(limit: 60) <= e.size(limit: 60) ? plain : e
        }
    }

    /// `x^{2}+1`, `x^{2}+2x+5` or `e^{x}+2`: nobody needs the bars of `|u|` there.
    private func isAlwaysPositive(_ e: Expr) -> Bool {
        func isNeverNegative(_ e: Expr) -> Bool {
            if let value = e.rational { return !value.isNegative }
            switch e {
            case .power(let a, let n): return a == .e || n.int.map { $0 % 2 == 0 } == true
            case .product(let all): return all.allSatisfy(isNeverNegative)
            default: return false
            }
        }
        guard case .sum(let all) = e else { return false }
        if all.allSatisfy(isNeverNegative) { return all.contains { $0.rational?.isZero == false || $0.factors.contains { if case .power(.constant(.e), _) = $0 { return true } else { return false } } } }
        guard e.variables.count == 1, let x = e.variables.first, let f = form(e), f.isPolynomial, case let parts = f.top.coefficients(in: atom(.variable(x))), parts.count == 3,
              let c = parts[0].constant, let b = parts[1].constant, let a = parts[2].constant else { return false }
        return !a.isNegative && (b * b - Rational(4) * a * c).isNegative
    }

    /// One term as a number and powers of its factors.
    private struct Pieces {
        var factor = Rational.one
        var bases: [(base: Expr, power: Rational)] = []

        mutating func collect(_ e: Expr, _ power: Rational) {
            switch e {
            case .negative(let a) where power.isInteger:
                if power.int.map({ $0 % 2 != 0 }) == true { factor = -factor }
                collect(a, power)
            case .product(let all): for part in all { collect(part, power) }
            case .quotient(let a, let b):
                collect(a, power)
                collect(b, -power)
            case .number(let value):
                if let n = power.int, let result = value.raised(to: n) { factor = factor * result } else { note(e, power) }
            case .power(let a, let n):
                if let n = n.rational, a.rational == nil { collect(a, n * power) } else { note(e, power) }
            case .root(let a, let index):
                if let n = index.rational?.inverse, a.rational == nil { collect(a, n * power) } else { note(e, power) }
            default: note(e, power)
            }
        }

        private mutating func note(_ base: Expr, _ power: Rational) {
            if let i = bases.firstIndex(where: { $0.base == base }) { bases[i].power = bases[i].power + power } else { bases.append((base, power)) }
        }

        var expr: Expr {
            func raised(_ base: Expr, _ power: Rational) -> Expr { power == Rational(1, 2)! ? .sqrt(base) : .raise(base, Expr(power)) }
            // e^{-x} stays above.
            let above = bases.filter { !$0.power.isNegative && !$0.power.isZero }.map { raised($0.base, $0.power) }, below = bases.filter { $0.power.isNegative }.map { raised($0.base, -$0.power) }
            let size = factor.magnitude
            let top = Expr.multiply([Expr(Rational(size.top))] + above), bottom = Expr.multiply([Expr(Rational(size.bottom))] + below)
            let result = Expr.divide(top, bottom)
            return factor.isNegative ? .negative(result) : result
        }
    }

    /// `\frac{2}{x-1}+\frac{3}{x+2}` for one quotient.
    func partialFractions(_ e: Expr, by x: String) -> Expr? {
        guard let split = Integrator(by: x, self).partialFractions(e) else { return nil }
        let variable = Expr.variable(x)
        let whole = split.whole.enumerated().reversed().filter { !$0.element.isZero }.map { Expr.multiply([Expr($0.element), .raise(variable, Expr($0.offset))]) }
        let parts = split.parts.compactMap { part -> Expr? in
            let top = Expr.add([.multiply([Expr(part.c1), variable]), Expr(part.c0)])
            guard !top.isZero else { return nil }
            let bottom = Expr.raise(expr(part.factor), Expr(part.power)), (isNegative, size) = top.unsigned
            // \frac{1}{2(x-1)} rather than a half above
            if case .quotient(let above, let number) = size, number.rational != nil { return isNegative ? .negative(.quotient(above, .multiply([number, bottom]))) : .quotient(above, .multiply([number, bottom])) }
            return isNegative ? .negative(.quotient(size, bottom)) : .quotient(top, bottom)
        }
        return .add((whole + parts).positiveFirst)
    }
}
