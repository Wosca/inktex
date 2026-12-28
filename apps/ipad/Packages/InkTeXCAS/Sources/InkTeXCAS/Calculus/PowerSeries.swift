import Foundation

/// The first coefficients of a function as a power series in `t = x-a`, by numbers.
struct PowerSeries {
    /// The coefficients of `1, t, t^{2}, ...` as far as they are known.
    var c: [Complex]

    init(_ c: [Complex]) { self.c = c }
    init(constant: Complex, count: Int) { c = [constant] + Array(repeating: Complex(0), count: count - 1) }

    var isFinite: Bool { c.allSatisfy(\.isFinite) }

    static func isSmall(_ z: Complex) -> Bool { z.size < 1e-13 }

    static func + (a: PowerSeries, b: PowerSeries) -> PowerSeries { PowerSeries(zip(a.c, b.c).map { $0 + $1 }) }
    static prefix func - (a: PowerSeries) -> PowerSeries { PowerSeries(a.c.map { -$0 }) }

    static func * (a: PowerSeries, b: PowerSeries) -> PowerSeries {
        PowerSeries((0..<min(a.c.count, b.c.count)).map { k in (0...k).reduce(Complex(0)) { $0 + a.c[$1] * b.c[k - $1] } })
    }

    /// `\frac{\sin t}{t}` is fine, `\frac{1}{t}` is not.
    static func / (a: PowerSeries, b: PowerSeries) -> PowerSeries? {
        guard let shift = b.c.firstIndex(where: { !isSmall($0) }), a.c.count > shift, a.c[..<shift].allSatisfy(isSmall) else { return nil }
        let p = Array(a.c[shift...]), q = Array(b.c[shift...])
        var result: [Complex] = []
        for k in 0..<min(p.count, q.count) { result.append((p[k] - (0..<k).reduce(Complex(0)) { $0 + result[$1] * q[k - $1] }) / q[0]) }
        return PowerSeries(result)
    }

    var derivative: PowerSeries { PowerSeries(c.indices.dropFirst().map { c[$0] * Complex(Double($0)) }) }

    /// The antiderivative with the value `start` at 0.
    func integral(_ start: Complex) -> PowerSeries { PowerSeries([start] + c.enumerated().map { $1 / Complex(Double($0 + 1)) }) }

    /// `e^{u}`, from `e' = u'e`
    var exponential: PowerSeries {
        var e = [Complex.exp(c[0])]
        for k in c.indices.dropFirst() { e.append((1...k).reduce(Complex(0)) { $0 + Complex(Double($1)) * c[$1] * e[k - $1] } / Complex(Double(k))) }
        return PowerSeries(e)
    }

    /// `\sin u` and `\cos u`
    var waves: (sin: PowerSeries, cos: PowerSeries) {
        let i = Complex(re: 0, im: 1), turn = PowerSeries(c.map { $0 * i }), (p, q) = (turn.exponential, (-turn).exponential)
        return (PowerSeries((p + -q).c.map { $0 / Complex(re: 0, im: 2) }), PowerSeries((p + q).c.map { $0 / Complex(2) }))
    }

    /// `u^{\alpha}` where u is not 0 at the start.
    func power(_ alpha: Complex) -> PowerSeries? {
        guard !Self.isSmall(c[0]) else { return nil }
        var result = [Complex.power(c[0], alpha)]
        for k in c.indices.dropFirst() {
            var sum = Complex(0)
            for i in 1...k {
                let weight = Complex(Double(i)) * alpha - Complex(Double(k - i))
                sum = sum + weight * c[i] * result[k - i]
            }
            result.append(sum / (Complex(Double(k)) * c[0]))
        }
        return PowerSeries(result)
    }

    /// The antiderivative of `u'\cdot (1\pm u^{2})^{\alpha}`, for the inverse functions.
    func inverse(_ sign: Double, _ alpha: Double, _ start: Complex) -> PowerSeries? {
        let one = PowerSeries(constant: Complex(1), count: c.count), square = self * self
        guard let factor = (one + PowerSeries(square.c.map { $0 * Complex(sign) })).power(Complex(alpha)) else { return nil }
        return (derivative * factor).integral(start)
    }
}

extension Expr {
    /// The power series around `x = center`, or `nil` where there is none or this does not know it. `values` are for the other letters.
    func powerSeries(in x: String, around center: Complex = Complex(0), count: Int, _ values: [String: Complex] = [:]) -> PowerSeries? {
        func of(_ e: Expr) -> PowerSeries? { e.powerSeries(in: x, around: center, count: count, values) }
        func number(_ e: Expr) -> Complex? { let z = e.complex(values); return z.isFinite ? z : nil }
        if !depends(on: x) {
            if case .series(let a, let k, let from, .constant(.infinity), false) = self, let start = from.int { return Self.powerSeries(a, k, start, x, center, count, values) }
            return number(self).map { PowerSeries(constant: $0, count: count) }
        }
        let result: PowerSeries?
        switch self {
        case .variable: result = PowerSeries([center, Complex(1)] + Array(repeating: Complex(0), count: max(0, count - 2)))
        case .sum(let all):
            var sum = PowerSeries(constant: Complex(0), count: count)
            for e in all { guard let next = of(e) else { return nil }; sum = sum + next }
            result = sum
        case .product(let all):
            var product = PowerSeries(constant: Complex(1), count: count)
            for e in all { guard let next = of(e) else { return nil }; product = product * next }
            result = product
        case .negative(let a): result = of(a).map { -$0 }
        case .quotient(let a, let b): result = of(a).flatMap { p in of(b).flatMap { p / $0 } }
        case .power(let a, let n):
            if a.depends(on: x) {
                guard !n.depends(on: x), let u = of(a), let exponent = number(n) else { return nil }
                if abs(exponent.im) < 1e-14, exponent.re == exponent.re.rounded(), exponent.re >= 0, exponent.re < 200, case let n = Int(exponent.re) { result = (0..<min(n, u.c.first.map(PowerSeries.isSmall) == true ? count : n)).reduce(PowerSeries(constant: Complex(1), count: count)) { p, _ in p * u } } else { result = u.power(exponent) }
            } else {
                guard let base = number(a), let u = of(n) else { return nil }
                result = PowerSeries(u.c.map { $0 * Complex.ln(base) }).exponential
            }
        case .root(let a, let n):
            guard let u = of(a), let n = number(n) else { return nil }
            result = u.power(Complex(1) / n)
        case .function(let name, let a):
            guard let u = of(a) else { return nil }
            result = Self.apply(name, u)
        case .series(let a, let k, let from, .constant(.infinity), false):
            guard let start = from.int else { return nil }
            return Self.powerSeries(a, k, start, x, center, count, values)
        case .derivative(let a, x, let order) where order < 4: result = a.powerSeries(in: x, around: center, count: count + order, values).map { u in (0..<order).reduce(u) { e, _ in e.derivative } }
        default: result = nil
        }
        return result?.isFinite == true ? result : nil
    }

    private static func apply(_ name: MathFunction, _ u: PowerSeries) -> PowerSeries? {
        switch name {
        case .exp: return u.exponential
        case .ln, .log:
            guard !PowerSeries.isSmall(u.c[0]), let slope = u.derivative / u else { return nil }
            let result = slope.integral(Complex.ln(u.c[0]))
            return name == .ln ? result : PowerSeries(result.c.map { $0 / Complex(Foundation.log(10)) })
        case .sin: return u.waves.sin
        case .cos: return u.waves.cos
        case .tan: return u.waves.sin / u.waves.cos
        case .cot: return u.waves.cos / u.waves.sin
        case .sec: return PowerSeries(constant: Complex(1), count: u.c.count) / u.waves.cos
        case .csc: return PowerSeries(constant: Complex(1), count: u.c.count) / u.waves.sin
        case .sinh, .cosh, .tanh:
            let (p, q) = (u.exponential, (-u).exponential), (s, c) = (p + -q, p + q)
            return name == .tanh ? s / c : PowerSeries((name == .sinh ? s : c).c.map { $0 / Complex(2) })
        case .arctan: return u.inverse(1, -1, Complex(atan(u.c[0].re)))
        case .arcsin: return u.inverse(-1, -0.5, Complex(asin(u.c[0].re)))
        case .arccos: return u.inverse(-1, -0.5, Complex(asin(u.c[0].re))).map { -$0 + PowerSeries(constant: Complex(.pi / 2), count: u.c.count) }
        case .artanh: return u.inverse(-1, -1, Complex(atanh(u.c[0].re)))
        case .arsinh: return u.inverse(1, -0.5, Complex(asinh(u.c[0].re)))
        default: return nil
        }
    }

    /// `\sum_{k=0}^{\infty}\frac{x^{k}}{k!}`: as many terms as it takes, if their powers go up.
    private static func powerSeries(_ a: Expr, _ k: String, _ start: Int, _ x: String, _ center: Complex, _ count: Int, _ values: [String: Complex]) -> PowerSeries? {
        guard a.depends(on: x) else { return nil }
        var sum = PowerSeries(constant: Complex(0), count: count)
        for i in start...(start + count + 3) {
            guard let term = a.replacing(k, with: Expr(i)).powerSeries(in: x, around: center, count: count, values) else { return nil }
            // (-1)^{i} and i! are worked out by numbers.
            sum = sum + term
            if i > start + count, !term.c.allSatisfy(PowerSeries.isSmall) { return nil }
        }
        return sum
    }
}
