import Foundation

extension Expr: ExpressibleByIntegerLiteral {
    public init(integerLiteral value: Int) { self.init(value) }
}

/// Which way an integral was found, for the words of a hint.
enum IntegrationRule { case standard, substitution, parts }

/// Finds antiderivatives by the methods taught at school. Every result is checked by differentiating it, so a gap here only
/// costs a hint, never a wrong verdict.
struct Integrator {
    let x: String
    let algebra: Algebra
    private var steps = 60
    private(set) var rule = IntegrationRule.standard

    init(by x: String, _ algebra: Algebra) { (self.x, self.algebra) = (x, algebra) }

    private var variable: Expr { .variable(x) }

    mutating func integrate(_ e: Expr) -> Expr? {
        steps -= 1
        guard steps > 0 else { return nil }
        if !e.depends(on: x) { return e == .zero ? .zero : .multiply([e, variable]) }
        switch e {
        case .sum(let all):
            var parts: [Expr] = []
            for term in all {
                guard let part = integrate(term) else { return expanded(e) }
                parts.append(part)
            }
            return .add(parts)
        case .negative(let a): return integrate(a).map { $0.negated }
        case .product(let all):
            let constant = all.filter { !$0.depends(on: x) }
            if !constant.isEmpty { return integrate(.times(all.filter { $0.depends(on: x) })).map { .multiply(constant + [$0]) } }
            // x(x+1), but not x(x^{2}+1)^{3}
            if all.contains(where: { $0.terms.count > 1 }), !e.contains(where: { if case .power(let u, _) = $0 { return u.terms.count > 1 } else { return false } }), let f = algebra.form(e), f.isPolynomial, f.top.terms.count < 5, case let sum = algebra.expr(f), sum.terms.count > 1 { return integrate(sum) }
        case .quotient(let a, let b):
            if !b.depends(on: x) { return integrate(a).map { .divide($0, b) } }
            let outside = a.factors.filter { !$0.depends(on: x) && !$0.isOne }
            if !outside.isEmpty, a.depends(on: x) { return integrate(.quotient(.times(a.factors.filter { $0.depends(on: x) }), b)).map { .multiply(outside + [$0]) } }
            // \frac{3x+5}{(x+1)^{2}}
            if case .sum = a, b.factors.contains(where: { factor in if case .power(let base, _) = factor { return base.terms.count > 1 } else { return factor.terms.count > 1 } }), let result = rational(e) { return result }
            if case .sum(let all) = a, !(b.terms.count > 1) {
                var parts: [Expr] = []
                for term in all {
                    guard let part = integrate(.quotient(term, b)) else { return nil }
                    parts.append(part)
                }
                return .add(parts)
            }
            let constant = b.factors.filter { !$0.depends(on: x) }
            if !constant.isEmpty { return integrate(.divide(a, .times(b.factors.filter { $0.depends(on: x) }))).map { .divide($0, .times(constant)) } }
        default: break
        }
        if let n = exponent(of: e), n != -1 { return .divide(.power(variable, Expr(n + .one)), Expr(n + .one)) }
        return standard(e) ?? substitution(e) ?? rational(e) ?? parts(e) ?? trigonometric(e) ?? expanded(e)
    }

    /// The `n` of a product of powers and roots that comes to `x^{n}`.
    private func exponent(of e: Expr) -> Rational? {
        switch e {
        case variable: return .one
        case .power(let a, let n): return exponent(of: a).flatMap { a in n.rational.map { a * $0 } }
        case .root(let a, let n): return exponent(of: a).flatMap { a in n.rational.flatMap { a.divided(by: $0) } }
        case .product(let all):
            var sum = Rational.zero
            for part in all {
                guard let n = exponent(of: part) else { return nil }
                sum = sum + n
            }
            return sum
        case .quotient(let a, let b): return exponent(of: b).flatMap { b in a.isOne ? -b : exponent(of: a).map { $0 - b } }
        default: return nil
        }
    }

    /// `ax+b`, and its `a`.
    private func slope(_ u: Expr) -> Expr? {
        guard let f = algebra.form(u.differentiated(by: x)), !f.isZero else { return nil }
        let a = algebra.expr(f)
        return a.depends(on: x) ? nil : a
    }

    private func standard(_ e: Expr) -> Expr? {
        func over(_ u: Expr, _ make: (Expr) -> Expr?) -> Expr? {
            guard let a = slope(u), let result = make(u) else { return nil }
            return .divide(result, a)
        }
        switch e {
        case .variable: return .quotient(.power(e, .two), .two)
        // f'(2x)
        case .apply(let name, let primes, let arguments) where primes > 0 && arguments.count == 1: return over(arguments[0]) { .apply(name, primes: primes - 1, [$0]) }
        case .power(let u, let n) where !n.depends(on: x):
            if n.int == -1 { return over(u) { .function(.ln, .function(.abs, $0)) } }
            if case .function(.sec, let v) = u, n.int == 2 { return over(v) { .function(.tan, $0) } }
            if case .function(.csc, let v) = u, n.int == 2 { return over(v) { .negative(.function(.cot, $0)) } }
            guard slope(u) != nil else { return nil }
            let m = n.rational.map { Expr($0 + .one) } ?? .add([n, .one])
            return over(u) { .divide(.power($0, m), m) }
        case .power(let a, let u) where !a.depends(on: x): return over(u) { _ in a == .e ? e : .divide(e, .function(.ln, a)) }
        case .root(let u, let index) where !index.depends(on: x): return standard(.power(u, .quotient(.one, index)))
        case .quotient(let a, let b) where !a.depends(on: x):
            if case .power(let u, let n) = b { return standard(.power(u, .negative(n))).map { .multiply([a, $0]) } }
            if case .root(let u, let index) = b {
                if let result = standard(.power(u, .negative(.quotient(.one, index)))) { return .multiply([a, result]) }
                return inverseTrigonometric(a, u, isRoot: true)
            }
            if slope(b) != nil { return over(b) { .multiply([a, .function(.ln, .function(.abs, $0))]) } }
            if case .function(let name, let u) = b, let other: MathFunction = [.cos: .sec, .sin: .csc][name] { return standard(.function(other, u)).map { .multiply([a, $0]) } }
            return inverseTrigonometric(a, b, isRoot: false)
        case .function(let name, let u):
            return over(u) { u in
                switch name {
                case .sin: return .negative(.function(.cos, u))
                case .cos: return .function(.sin, u)
                case .tan: return .negative(.function(.ln, .function(.abs, .function(.cos, u))))
                case .cot: return .function(.ln, .function(.abs, .function(.sin, u)))
                case .sec: return .function(.ln, .function(.abs, .function(.sec, u) + .function(.tan, u)))
                case .csc: return .negative(.function(.ln, .function(.abs, .function(.csc, u) + .function(.cot, u))))
                case .sinh: return .function(.cosh, u)
                case .cosh: return .function(.sinh, u)
                case .tanh: return .function(.ln, .function(.cosh, u))
                case .exp: return .function(.exp, u)
                case .ln: return .product([u, .function(.ln, u)]) - u
                default: return nil
                }
            }
        case .product(let all) where all.count == 2:
            for (a, b) in [(all[0], all[1]), (all[1], all[0])] {
                if case .function(.sec, let u) = a, b == .function(.tan, u) { return over(u) { .function(.sec, $0) } }
                if case .function(.csc, let u) = a, b == .function(.cot, u) { return over(u) { .negative(.function(.csc, $0)) } }
            }
            return nil
        default: return nil
        }
    }

    /// `1/(a^{2}+x^{2})` and `1/\sqrt{a^{2}-x^{2}}`
    private func inverseTrigonometric(_ a: Expr, _ b: Expr, isRoot: Bool) -> Expr? {
        guard let f = algebra.form(b), f.isPolynomial else { return nil }
        let c = f.top.coefficients(in: algebra.atom(variable))
        guard c.count == 3, let c0 = c[0].constant, let c1 = c[1].constant, let c2 = c[2].constant else { return nil }
        // Completes the square: c2 (x + h)^2 + k
        let h = c1.divided(by: c2 * 2)!, k = c0 - c2 * h * h, shifted = Expr.add([variable, Expr(h)])
        if isRoot {
            guard c2.isNegative, !k.isNegative, !k.isZero else { return nil }
            let size = Expr.sqrt(Expr(-c2)), radius = Expr.sqrt(Expr(k.divided(by: -c2)!))
            return .multiply([a, .divide(.function(.arcsin, .divide(shifted, tidy(radius))), tidy(size))])
        }
        guard !c2.isNegative, !k.isNegative, !k.isZero else { return nil }
        let r = tidy(.sqrt(Expr(k.divided(by: c2)!)))
        return .multiply([a, .divide(.function(.arctan, .divide(shifted, r)), tidy(.multiply([Expr(c2), r])))])
    }

    private func tidy(_ e: Expr) -> Expr { algebra.form(e).map(algebra.expr) ?? e }

    /// `f(g(x))g'(x)`
    private mutating func substitution(_ e: Expr) -> Expr? {
        guard e.size(limit: 60) < 60 else { return nil }
        var candidates: [Expr] = []
        func collect(_ e: Expr) {
            for child in e.children where child.depends(on: x) && child != variable {
                if !candidates.contains(child), child.size(limit: 40) < 40 { candidates.append(child) }
                collect(child)
            }
        }
        collect(e)
        let u = "\\upsilon"
        for g in candidates.prefix(14) {
            let slope = g.differentiated(by: x)
            guard !slope.isUndefined, let ratio = algebra.form(.quotient(e, slope)) else { continue }
            var rest = algebra.expr(ratio)
            guard let written = algebra.form(g).map(algebra.expr) else { continue }
            rest = rest.replacing(part: g, with: .variable(u)).replacing(part: written, with: .variable(u))
            // x^{2} in terms of u = x^{2}+1
            if rest.depends(on: x), let f = algebra.form(g), f.isPolynomial {
                let atom = algebra.atom(variable), c = f.top.coefficients(in: atom)
                if c.count == 2, let a = c[1].constant, let b = c[0].constant {
                    rest = rest.replacing(x, with: .quotient(.variable(u) - Expr(b), Expr(a)))
                } else if c.count == 3, c[1].isZero, let a = c[2].constant, let b = c[0].constant {
                    rest = rest.map { if case .power(self.variable, let n) = $0, let n = n.int, n % 2 == 0 { return .power(.quotient(.variable(u) - Expr(b), Expr(a)), Expr(n / 2)) } else { return $0 } }
                }
            }
            guard !rest.depends(on: x) else { continue }
            var inner = Integrator(by: u, algebra)
            inner.steps = min(steps / 2, 12)
            guard inner.steps > 2 else { return nil }
            if let result = inner.integrate(tidy(rest)) {
                rule = .substitution
                return result.replacing(u, with: g)
            }
        }
        return nil
    }

    /// `P(x)+\sum\frac{c_{1}x+c_{0}}{q(x)^{k}}` for a quotient of polynomials.
    struct PartialFractions {
        /// The coefficients of `P`, constant first.
        var whole: [Rational]
        var parts: [(c0: Rational, c1: Rational, factor: Poly, power: Int)]
    }

    func partialFractions(_ e: Expr) -> PartialFractions? {
        guard let f = algebra.form(e), !f.isPolynomial else { return nil }
        let atom = algebra.atom(variable)
        guard f.atoms == [atom] else { return nil }
        let (content, factors) = algebra.factors(of: f.bottom)
        guard factors.contains(where: { $0.poly != f.bottom }) || f.top.degree(in: atom) >= f.bottom.degree(in: atom) else { return nil }
        guard factors.allSatisfy({ $0.poly.degree(in: atom) == 1 || $0.power == 1 && $0.poly.degree(in: atom) == 2 }) else { return nil }
        // Divide first, then solve for the numerators.
        let top = f.top.coefficients(in: atom).map { $0.constant! }, bottom = f.bottom.coefficients(in: atom).map { $0.constant! }
        var rest = top, whole: [Rational] = Array(repeating: .zero, count: max(0, top.count - bottom.count + 1))
        for i in whole.indices.reversed() {
            let c = rest[i + bottom.count - 1].divided(by: bottom[bottom.count - 1])!
            whole[i] = c
            for (j, b) in bottom.enumerated() { rest[i + j] = rest[i + j] - c * b }
        }
        let n = bottom.count - 1
        var pieces: [(top: Poly, bottom: Poly)] = []
        for (factor, power) in factors {
            for k in 1...power {
                let divisor = (0..<k).reduce(Poly.one) { result, _ in (try? Poly.times(result, factor)) ?? result }
                for d in 0..<factor.degree(in: atom) { pieces.append((Poly(atom: atom, power: d), divisor)) }
            }
        }
        guard pieces.count == n else { return nil }
        let full = f.bottom.scaled(by: content.inverse!)
        var columns: [[Rational]] = []
        for piece in pieces {
            guard let other = full.divided(by: piece.bottom), let numerator = try? Poly.times(other, piece.top) else { return nil }
            let c = numerator.coefficients(in: atom).map { $0.constant ?? .zero }
            columns.append((0..<n).map { $0 < c.count ? c[$0] : .zero })
        }
        let rows = (0..<n).map { i in columns.map { Fraction($0[i]) } + [Fraction((i < rest.count ? rest[i] : .zero).divided(by: content)!)] }
        guard let (solved, pivots) = try? algebra.rowReduced(rows, columns: n), pivots.count == n else { return nil }
        var result = PartialFractions(whole: whole, parts: []), i = 0
        for (factor, power) in factors {
            for k in 1...power {
                let isLinear = factor.degree(in: atom) == 1
                result.parts.append((solved[i][n].constant!, isLinear ? .zero : solved[i + 1][n].constant!, factor, k))
                i += isLinear ? 1 : 2
            }
        }
        return result
    }

    private mutating func rational(_ e: Expr) -> Expr? {
        guard let split = partialFractions(e) else { return nil }
        let atom = algebra.atom(variable)
        var parts: [Expr] = split.whole.enumerated().filter { !$0.element.isZero }.map { .multiply([Expr($0.element), .divide(.raise(variable, Expr($0.offset + 1)), Expr($0.offset + 1))]) }
        for (c0, c1, factor, power) in split.parts {
            let u = algebra.expr(factor)
            if factor.degree(in: atom) == 1 {
                guard !c0.isZero else { continue }
                guard let part = standard(power == 1 ? .quotient(.one, u) : .power(u, Expr(-power))) else { return nil }
                parts.append(.multiply([Expr(c0), part]))
                continue
            }
            // (c1 x + c0)/q = (c1/2a) q'/q + rest/q
            let q = factor.coefficients(in: atom).map { $0.constant! }, half = c1.divided(by: q[2] * 2)!, left = c0 - half * q[1]
            if !half.isZero { parts.append(.multiply([Expr(half), .function(.ln, u)])) }
            if !left.isZero {
                guard let part = inverseTrigonometric(Expr(left), u, isRoot: false) else { return nil }
                parts.append(part)
            }
        }
        return .add(parts)
    }

    private mutating func parts(_ e: Expr) -> Expr? {
        guard steps > 8 else { return nil }
        var factors = e.factors
        if case .quotient(let a, let b) = e, b.depends(on: x) { factors = a.factors + [.power(b, .minusOne)] }
        // What gets simpler by differentiating comes first: logarithms and inverse functions, then powers.
        func rank(_ e: Expr) -> Int {
            switch e {
            case .function(.ln, _), .log, .function(.log, _): return 0
            case .function(let name, _) where name.isInverseTrigonometric: return 0
            case .power(let a, let n) where n.int ?? 0 > 0: return rank(a) == 0 ? 0 : 1
            case .variable, .sum: return 1
            default: return 3
            }
        }
        guard let u = factors.min(by: { rank($0) < rank($1) }), rank(u) < 2 else { return cyclic(e) }
        var rest = factors
        rest.remove(at: factors.firstIndex(of: u)!)
        if rank(u) == 1, rest.isEmpty { return nil }
        steps -= 6
        guard let v = rest.isEmpty ? variable : integrate(.times(rest)) else { return nil }
        let inner = tidy(.multiply([v, u.differentiated(by: x)]))
        guard let other = integrate(inner) else { return nil }
        rule = .parts
        return .product([u, v]) - other
    }

    /// `e^{ax}\sin bx` and `e^{ax}\cos bx`
    private func cyclic(_ e: Expr) -> Expr? {
        guard e.factors.count == 2 else { return nil }
        for (p, t) in [(e.factors[0], e.factors[1]), (e.factors[1], e.factors[0])] {
            guard case .power(.constant(.e), let n) = p, case .function(let name, let u) = t, name == .sin || name == .cos, let a = slope(n), let b = slope(u) else { continue }
            let (s, c) = (Expr.function(.sin, u), Expr.function(.cos, u)), size = tidy(.power(a, .two) + .power(b, .two))
            let inner = name == .sin ? Expr.add([.multiply([a, s]), .negative(.multiply([b, c]))]) : Expr.add([.multiply([a, c]), .multiply([b, s])])
            return .divide(.multiply([p, inner]), size)
        }
        return nil
    }

    /// Powers and products of sine and cosine.
    private mutating func trigonometric(_ e: Expr) -> Expr? {
        let new = e.map { e -> Expr in
            switch e {
            case .power(.function(.sin, let u), let n) where n.int == 2: return .quotient(.one - .function(.cos, tidy(.multiply([2, u]))), 2)
            case .power(.function(.cos, let u), let n) where n.int == 2: return .quotient(.one + .function(.cos, tidy(.multiply([2, u]))), 2)
            case .power(.function(.tan, let u), let n) where n.int == 2: return .power(.function(.sec, u), .two) - .one
            case .power(.function(.cot, let u), let n) where n.int == 2: return .power(.function(.csc, u), .two) - .one
            case .power(.function(.sin, let u), let n) where n.int == 3: return .function(.sin, u) - .product([.function(.sin, u), .power(.function(.cos, u), .two)])
            case .power(.function(.cos, let u), let n) where n.int == 3: return .function(.cos, u) - .product([.function(.cos, u), .power(.function(.sin, u), .two)])
            case .product(let all):
                guard all.count == 2, case .function(let f, let a) = all[0], case .function(let g, let b) = all[1], a != b, slope(a) != nil, slope(b) != nil else { return e }
                let (plus, minus) = (tidy(a + b), tidy(a - b))
                switch (f, g) {
                case (.sin, .cos): return .quotient(.function(.sin, plus) + .function(.sin, minus), 2)
                case (.cos, .sin): return .quotient(.function(.sin, plus) - .function(.sin, minus), 2)
                case (.sin, .sin): return .quotient(.function(.cos, minus) - .function(.cos, plus), 2)
                case (.cos, .cos): return .quotient(.function(.cos, minus) + .function(.cos, plus), 2)
                default: return e
                }
            default: return e
            }
        }
        return new == e ? nil : integrate(new)
    }

    private mutating func expanded(_ e: Expr) -> Expr? {
        guard steps > 4, let f = algebra.form(e), f.top.terms.count > 1 || f.isPolynomial else { return nil }
        let new = algebra.expr(f)
        guard new != e, new.size(limit: 200) < 200 else { return nil }
        steps /= 2
        if case .quotient(.sum(let all), let b) = new {
            var parts: [Expr] = []
            for term in all {
                guard let part = integrate(tidy(.quotient(term, b))) else { return nil }
                parts.append(part)
            }
            return .add(parts)
        }
        return integrate(new)
    }
}

extension Expr {
    /// An antiderivative without a constant, or `nil`.
    func antiderivative(by x: String, _ algebra: Algebra) -> Expr? {
        if let known = algebra.antiderivatives[x]?[self] { return known }
        let result = integrated(by: x, algebra)
        algebra.antiderivatives[x, default: [:]][self] = result
        return result
    }

    private func integrated(by x: String, _ algebra: Algebra) -> Expr? {
        guard size(limit: 150) < 150, !hasMatrix, !isComplex else { return nil }
        var integrator = Integrator(by: x, algebra)
        guard let result = integrator.integrate(self) else { return nil }
        // Its derivative has to give back the integrand.
        let back = result.differentiated(by: x)
        for region in [Env.Region.near, .small, .both] {
            var env = Env.sample(variables.union([x]), in: region)
            let a = lanes(&env), b = back.lanes(&env)
            var seen = 0
            for i in 0..<8 where a.v[i].isFinite && b.v[i].isFinite {
                guard Swift.abs(a.v[i] - b.v[i]) <= 1e-7 * Swift.max(1, Swift.abs(a.v[i])) + 10 * (a.e[i] + b.e[i]) else { return nil }
                seen += 1
            }
            if seen >= 3 { return result }
        }
        return nil
    }
}
