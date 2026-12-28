import Foundation

/// What may stand below the same `\int_{a}^{b}` in the next line: the same function, a mirrored one, or one without the parts that cancel out.
/// `\int_{0}^{1}1\,dx` for `\int_{0}^{1}2x\,dx` is none of them, although both are 1.
struct IntegralReplacement {
    let algebra: Algebra
    let budget: Budget
    let x: String
    let from: Expr
    let to: Expr

    func isUsual(_ old: Expr, _ new: Expr) -> Bool {
        // With \frac{n-1}{n}\sin^{n-2}x for \sin^{n}x the values agree for every n. That is no chance.
        if !old.variables.union(new.variables).subtracting([x]).isEmpty, !old.isRationalFunction || !new.isRationalFunction { return true }
        if isSame(old, new) || isByParts(old, new) { return true }
        guard let other = mirrored(old) else { return false }
        if isSame(other, new) || isShifted(old, new) || !hasWaves(new) && isWave(old - new) { return true }
        // \int_{0}^{\frac{\pi}{2}}\frac{\sin x}{\sin x+\cos x}\,dx is half the integral of 1. For 2x that would be a strange way to write it.
        if !old.isRationalFunction, isSame(.quotient(old + other, .two), new) { return true }
        var sums = [old.terms]
        if let f = algebra.form(old), case let plain = algebra.expr(f).terms, plain.count != old.terms.count { sums.append(plain) }
        return sums.contains { terms in
            terms.count > 1 && terms.count < 7 && (1..<(1 << terms.count)).contains { choice in
                func part(_ bit: Int) -> Expr { .total(terms.indices.filter { choice >> $0 & 1 == bit }.map { terms[$0] }) }
                return budget.check() && isSame(part(0), new) && (mirrored(part(1)).map { isSame($0, part(1).negated) } == true || isWave(part(1)))
            }
        }
    }

    private func isSame(_ a: Expr, _ b: Expr) -> Bool { a == b || Compare.values(a, b) != .different }
    private func hasWaves(_ e: Expr) -> Bool { e.contains { if case .function(let f, _) = $0 { return f.isTrigonometric } else { return false } } }
    private func moved(_ e: Expr, _ part: Int) -> Expr { e.replacing(x, with: .variable(x) + .quotient(to - from, Expr(part))) }

    /// The function from the other end, with the same integral
    private func mirrored(_ e: Expr) -> Expr? {
        if from.isInfinite || to.isInfinite { return from == to.negated ? e.replacing(x, with: .negative(.variable(x))) : nil }
        return e.replacing(x, with: from + to - .variable(x))
    }

    /// `\cos 2x` from 0 to `2\pi`: it changes its sign from one half of a period to the next.
    private func isWave(_ e: Expr) -> Bool {
        guard !from.isInfinite, !to.isInfinite, hasWaves(e), let e = algebra.form(e).map(algebra.expr) else { return false }
        return (1...4).contains { isSame(moved(e, 2 * $0), e.negated) }
    }

    /// `\sin^{2}x` for `\cos^{2}x` from 0 to `2\pi`. With `\frac{1+\cos 2x}{2}` for `\sin^{2}x` nobody means that.
    private func isShifted(_ old: Expr, _ new: Expr) -> Bool {
        guard !from.isInfinite, !to.isInfinite, hasWaves(old), isSame(moved(old, 1), old), [2, 4, 8].contains(where: { isSame(moved(old, $0), new) }) else { return false }
        let other = old.map { node -> Expr in
            guard case .function(let f, let u) = node, f == .sin || f == .cos else { return node }
            return .function(f == .sin ? .cos : .sin, u)
        }
        return algebra.form(other - new)?.isZero == true
    }

    /// `e^{-x}` for `xe^{-x}` from 0 to `\infty`: integrated by parts, where the brackets are zero at both ends.
    private func isByParts(_ old: Expr, _ new: Expr, isAgain: Bool = false) -> Bool {
        let (isNegative, plain) = old.unsigned, factors = plain.factors
        guard factors.count > 1, factors.count < 5 else { return false }
        return factors.indices.contains { i in
            let rest = Expr.multiply(factors.enumerated().filter { $0.offset != i }.map(\.element) + [Expr(isNegative ? -1 : 1)])
            var choices = [(factors[i], rest)]
            if case .power(let a, let n) = factors[i], a == .variable(x), let k = n.int, k > 1 { choices.append((.raise(a, Expr(k - 1)), .multiply([a, rest]))) }
            return choices.contains { u, v in
                guard budget.check(), u.depends(on: x), let whole = v.antiderivative(by: x, algebra) else { return false }
                let next = Expr.multiply([u.differentiated(by: x), whole]).negated
                return isSame(next, new) || !isAgain && algebra.form(next).map { isByParts(algebra.expr($0), new, isAgain: true) } == true
            }
        }
    }
}

extension Expr {
    /// `3f(x)+g(x)` for `3\int_{a}^{b}f(x)\,dx+\int_{a}^{b}g(x)\,dx`. `nil` if there is something else, or another pair of bounds.
    var insideIntegrals: (body: Expr, x: String, from: Expr, to: Expr)? {
        var place: (x: String, from: Expr, to: Expr)?
        var bodies: [Expr] = []
        for term in terms {
            let (isNegative, plain) = term.unsigned
            var (above, below) = (plain.factors, [Expr]())
            if case .quotient(let p, let q) = plain { (above, below) = (p.factors, [q]) }
            guard let i = above.firstIndex(where: \.hasBounds), case .integral(let a, let x, let from?, let to?) = above[i] else { return nil }
            if let place { guard place.x == x, place.from == from, place.to == to else { return nil } } else { place = (x, from, to) }
            above[i] = a
            guard above.indices.allSatisfy({ $0 == i || !above[$0].usesCalculus && !above[$0].depends(on: x) }) else { return nil }
            let body = Expr.multiply(above), whole = below.first.map { .quotient(body, $0) } ?? body
            bodies.append(isNegative ? .negative(whole) : whole)
        }
        guard let place else { return nil }
        return (.total(bodies), place.x, place.from, place.to)
    }
}
