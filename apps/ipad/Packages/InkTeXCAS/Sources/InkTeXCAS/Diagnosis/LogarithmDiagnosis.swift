import Foundation

/// Checks for logarithms that need the student's result: `\log_{2}8 = 4` means `2^{4} = 8`.
struct LogarithmDiagnosis {
    let algebra: Algebra

    func explain(_ old: Expr, _ new: Expr) -> Mistake? { exponent(old, new) ?? product(old, new) ?? together(old, new) ?? inside(old, new) ?? apart(old, new) }

    /// `\log_{2}8 = 4`: the power shows what is wrong.
    private func exponent(_ old: Expr, _ new: Expr) -> Mistake? {
        guard let (u, base) = Self.parts(old), let b = base.rational ?? algebra.form(base)?.constant, !b.isZero, !b.isNegative, !b.isOne, let value = algebra.form(u)?.constant, let n = new.int, abs(n) < 40, let power = b.raised(to: n), power.top < 10_000_000, power.bottom < 10_000_000, power != value else { return nil }
        return Mistake(.logBase, "\(old.inline) asks for the exponent. But \(Expr.power(base, Expr(n)).inline) is \(Expr(power).inline), not \(u.inline).", weight: 7)
    }

    /// `\lg 2000 = 3\lg 2`
    private func product(_ old: Expr, _ new: Expr) -> Mistake? {
        guard let (u, base) = Self.parts(old), let b = base.int, b > 1, let value = u.rational, case .product(let all) = new, all.count == 2, let n = all[0].int, n > 0, n < 20, let (v, other) = Self.parts(all[1]), other == base, let rest = v.rational, let power = Rational(b).raised(to: n), power * rest == value else { return nil }
        let name = Self.log(.variable("a"), base).latex.dropLast()
        return Mistake(.logOfProduct, "\(u.inline) is $\(Expr.power(base, Expr(n)).latex)\\cdot \(v.latex)$, and the logarithm of a product is a sum: $\(name)(ab)=\(name)a+\(name)b$.", weight: 6)
    }

    /// `\log_{2}6 = \log_{2}2+\log_{2}4`: put together, the right side is another logarithm.
    private func together(_ old: Expr, _ new: Expr) -> Mistake? {
        guard new.terms.count > 1, let (u, base) = joined(old), let (v, other) = joined(new), base == other, u.variables == v.variables, let shown = algebra.form(v).map(algebra.expr), shown.isShort else { return nil }
        guard let f = algebra.form(u), f != algebra.form(v) else { return nil }
        return Mistake(.logOfProduct, "Put the logarithms back together to check: this gives \(Self.log(shown, base).inline), not \(Self.log(algebra.expr(f), base).inline).", weight: u.variables.isEmpty ? 6 : 3)
    }

    /// `2\ln x-\frac{1}{2}\ln y+\ln 3 = \ln\frac{x^{2}}{3\sqrt{y}}`: one of the logarithms went to the wrong place, or its factor became another exponent.
    private func inside(_ old: Expr, _ new: Expr) -> Mistake? {
        guard old.terms.count < 6, let (v, base) = single(new), let target = algebra.form(v), let all = split(old), all.base == base else { return nil }
        func matches(_ i: Int, _ n: Rational, times k: Rational = .one) -> Bool { algebra.form(.times([Expr(k)] + all.parts.enumerated().map { .raise($1.u, Expr($0 == i ? n : $1.n)) })) == target }
        for (i, part) in all.parts.enumerated() {
            let size = old.terms[i].unsigned.1
            if !part.n.isInteger, let turned = Rational.one.divided(by: part.n), matches(i, turned) || matches(i, -turned) || matches(i, .one, times: part.n) || matches(i, .one, times: turned) {
                let power = part.n.magnitude == Rational(1, 2) ? Expr.sqrt(part.u) : .power(part.u, Expr(part.n.magnitude))
                return Mistake(.logOfPower, "The factor in front becomes the exponent: \(size.inline) is \(Self.log(power, base).inline).", weight: 7)
            }
            if all.parts.count > 2 || part.n.magnitude != .one, i > 0, matches(i, -part.n) { return Mistake(.logOfProduct, "\(size.inline) is \(part.n.isNegative ? "subtracted, so it belongs below" : "added, so it belongs above") the fraction line.", weight: 7) }
        }
        return factors(all.parts, old, target, base)
    }

    /// `4\ln x+2\ln y = \ln(8xy)` or `= \ln(xy)^{6}`: what became of the factors in front.
    private func factors(_ parts: [(u: Expr, n: Rational)], _ old: Expr, _ target: Fraction, _ base: Expr) -> Mistake? {
        guard parts.count > 1, let i = parts.firstIndex(where: { $0.n.magnitude != .one }) else { return nil }
        func isTarget(_ e: Expr) -> Bool { algebra.form(e) == target }
        func side(_ n: Rational) -> Expr { n.isNegative ? -1 : 1 }
        let first = old.terms[i].unsigned.1
        let sizes = parts.map(\.n.magnitude), counts = (1...12).map { Rational($0) } + sizes
        // \ln(4x\cdot 2y)
        if isTarget(.times(parts.map { .raise($0.u * Expr($0.n.magnitude), side($0.n)) })) {
            return Mistake(.logOfPower, "A factor in front becomes an exponent, not a factor inside: \(first.inline) is \(Self.log(.raise(parts[i].u, Expr(sizes[i])), base).inline).", weight: 7)
        }
        // 2\ln x+3\ln x = 6\ln x
        if parts.allSatisfy({ $0.u == parts[0].u }) {
            guard counts.contains(where: { isTarget(.raise(parts[0].u, Expr($0))) }) else { return nil }
            let numbers = Expr.sum(parts.map { Expr($0.n) })
            return Mistake(.logOfPower, "Here are like terms: \(old.inline) is $\(numbers.latex)$ times \(Self.log(parts[0].u, base).inline).", weight: 7)
        }
        let joined = Expr.times(parts.map { .raise($0.u, side($0.n)) })
        guard counts.contains(where: { isTarget(.raise(joined, Expr($0))) }) else { return nil }
        if parts.count == 2, sizes[1 - i] == .one {
            return Mistake(.logOfPower, "The factor \(Expr(sizes[i]).inline) only stands in front of \(Self.log(parts[i].u, base).inline), not in front of \(Self.log(parts[1 - i].u, base).inline).", weight: 7)
        }
        let own = parts.indices.filter { sizes[$0] != .one }.map { "\(old.terms[$0].unsigned.1.inline) is \(Self.log(.raise(parts[$0].u, Expr(sizes[$0])), base).inline)" }
        return Mistake(.logOfPower, "Each factor belongs to its own logarithm: \(own.prefix(2).joined(separator: " and ")).", weight: 7)
    }

    /// `3\ln a-2\ln b = \frac{3\ln a}{2\ln b}`
    private func apart(_ old: Expr, _ new: Expr) -> Mistake? {
        guard old.terms.count == 2, old.terms[0] != old.terms[1], !old.terms[0].unsigned.isNegative, split(old) != nil, let target = algebra.form(new) else { return nil }
        let (isMinus, b) = old.terms[1].unsigned, a = old.terms[0]
        guard algebra.form(isMinus ? .quotient(a, b) : .product([a, b])) == target else { return nil }
        return Mistake(.logQuotient, isMinus ? "Subtracting logarithms divides what is inside: $\\ln a-\\ln b=\\ln\\frac{a}{b}$." : "Adding logarithms multiplies what is inside: $\\ln a+\\ln b=\\ln(ab)$.", weight: 6)
    }

    /// `v` of `\ln v`, `6\ln(xy)` as `(xy)^{6}`, and so `\ln(xy)^{6}`, whatever the exponent belongs to.
    private func single(_ e: Expr) -> (u: Expr, base: Expr)? {
        if let parts = Self.parts(e) { return parts }
        if case .power(let log, let n) = e, n.rational != nil, let (u, base) = Self.parts(log) { return (.raise(u, n), base) }
        return e.terms.count == 1 ? joined(e) : nil
    }

    static func parts(_ e: Expr) -> (u: Expr, base: Expr)? {
        switch e {
        case .function(.ln, let u): return (u, .e)
        case .function(.log, let u): return (u, .number(10))
        case .log(let base, let u): return (u, base)
        default: return nil
        }
    }

    static func log(_ u: Expr, _ base: Expr) -> Expr { base == .e ? .function(.ln, u) : base == .number(10) ? .function(.log, u) : .log(base: base, u) }

    /// One logarithm for `2\ln x-\ln 5`.
    func joined(_ e: Expr) -> (u: Expr, base: Expr)? {
        split(e).map { all in
            let roots = all.parts.filter { $0.n == Rational(1, 2) }.map(\.u), rest = all.parts.filter { $0.n != Rational(1, 2) }.map { Expr.raise($0.u, Expr($0.n)) }
            return (.times(rest + (roots.isEmpty ? [] : [.sqrt(.times(roots))])), all.base)
        }
    }

    /// The `u` and `n` of every `n\ln u`, if all have the same base.
    private func split(_ e: Expr) -> (parts: [(u: Expr, n: Rational)], base: Expr)? {
        var base: Expr?, parts: [(u: Expr, n: Rational)] = []
        for term in e.terms {
            let (isNegative, size) = term.unsigned
            // \frac{\ln x}{2}
            let factors = { if case .quotient(let a, let b) = size, let d = b.rational?.inverse { return a.factors + [Expr(d)] } else { return size.factors } }()
            guard let i = factors.firstIndex(where: { Self.parts($0) != nil }), let (u, b) = Self.parts(factors[i]), base == nil || base == b else { return nil }
            base = b
            let rest = factors.enumerated().filter { $0.offset != i }.compactMap { $0.element.rational }
            guard rest.count == factors.count - 1, case let n = rest.reduce(isNegative ? -.one : .one, *), n.magnitude < 20, !n.isZero else { return nil }
            parts.append((u, n))
        }
        return base.map { (parts, $0) }
    }
}

extension Expr {
    /// `\log_{2}8x` as `\log_{2}8+\log_{2}x`, with exponents in front.
    var withLogarithmsSpread: Expr {
        map { node in
            func spread(_ u: Expr, _ make: (Expr) -> Expr) -> Expr {
                switch u {
                case .product(let all): return .add(all.map { spread($0, make) })
                case .quotient(let a, let b): return .add([spread(a, make), spread(b, make).negated])
                case .power(let a, let n): return .multiply([n, make(a)])
                default: return make(u)
                }
            }
            switch node {
            case .function(let name, let u) where name == .ln || name == .log: return spread(u) { .function(name, $0) }
            case .log(let base, let u): return spread(u) { .log(base: base, $0) }
            default: return node
            }
        }
    }

    var hasLogarithm: Bool { contains { if case .log = $0 { return true } else if case .function(let name, _) = $0 { return name == .ln || name == .log } else { return false } } }

    /// The value, if it is the same for all letters: 1 for `\sin^{2}x+\cos^{2}x`.
    var sameValue: Rational? {
        guard !variables.isEmpty, !usesCalculus, !hasMatrix, !isComplex, contains(where: { if case .function = $0 { return true } else { return false } }) else { return nil }
        var env = Env.sample(variables, integers: [], in: .near)
        let values = lanes(&env)
        guard (0..<8).allSatisfy({ values.v[$0].isFinite && abs(values.v[$0] - values.v[0]) < 1e-9 }) else { return nil }
        return Rational(near: values.v[0], largestDivisor: 12, tolerance: 1e-9)
    }
}
