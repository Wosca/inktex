import Foundation

extension Expr {
    /// The limit, `infinity` or `-infinity`, or `nil` if it is not found or does not exist.
    func exactLimit(by x: String, to target: Expr, side: Int, _ algebra: Algebra) -> Expr? {
        guard size(limit: 120) < 120, !hasPlusMinus else { return nil }
        if contains(where: \.hasBounds) {
            // \int_{-1}^{b}\frac{1}{x^{2}}\,dx crosses a pole.
            guard replacing(x, with: target).divergence?.pole.isEndless != false else { return nil }
            if let open = workedOut(algebra) { return open.exactLimit(by: x, to: target, side: side, algebra) }
        }
        guard variables.isSubset(of: [x]), target.variables.isEmpty else { return cancelledLimit(by: x, to: target, side: side, algebra) }
        func value(_ e: Expr, _ side: Int) -> Expr? { Limits(x: x, target: target, side: side, algebra: algebra).value(of: e, depth: 0) }
        guard contains(where: \.isAbsolute) else { return value(self, side) }
        // |x-2| is -(x-2) below 2.
        let below = withoutBars(by: x, to: target, side: -1, algebra), above = withoutBars(by: x, to: target, side: 1, algebra)
        if side != 0 || target.isInfinite || below == above { return value(side < 0 ? below : above, side) }
        guard let p = value(below, -1), let q = value(above, 1), p == q || algebra.form(p) == algebra.form(q) && !p.isInfinite && !q.isInfinite else { return nil }
        return p
    }

    /// `\int_{1}^{b}\frac{1}{x^{2}}\,dx` and `[-\frac{1}{x}]_{1}^{b}` as `-\frac{1}{b}+1`. `nil` if that does not work.
    private func workedOut(_ algebra: Algebra) -> Expr? {
        let result = map { node -> Expr in
            switch node {
            case .evaluated(let f, let x, let from?, let to): return f.evaluated(x, at: to) - f.evaluated(x, at: from)
            case .integral(let a, let x, let from?, let to?):
                return a.antiderivative(by: x, algebra).map { f in f.replacing(x, with: to) - f.replacing(x, with: from) } ?? node
            default: return node
            }
        }
        return result.contains(where: \.hasBounds) ? nil : result
    }

    /// `\frac{x^{2}-a^{2}}{x-a}` with other letters: what is left after cancelling, with the value put in.
    private func cancelledLimit(by x: String, to target: Expr, side: Int, _ algebra: Algebra) -> Expr? {
        guard !target.depends(on: x), variables.union(target.variables).count < 6, !hasOpenPart, !usesCalculus else { return nil }
        func checked(_ result: Expr?) -> Expr? {
            guard let result, !result.usesCalculus, Compare.values(.limit(self, by: x, to: target, side: side), result).isEqual else { return nil }
            return result
        }
        if target.isInfinite { return checked(leadingRatio(by: x, algebra)) }
        func value(_ e: Expr?) -> Expr? { checked(e.flatMap { algebra.form($0.replacing(x, with: target)) }.map(algebra.expr)) }
        return value(algebra.form(self).map(algebra.expr)) ?? value(withoutCommonFactors) ?? value(quotientOfDerivatives(by: x, to: target, algebra))
    }

    /// `\frac{a}{2}` for `\frac{ax^{2}+3}{2x^{2}-1}`, and `e^{a}` for `\left(1+\frac{a}{x}\right)^{x}`
    private func leadingRatio(by x: String, _ algebra: Algebra) -> Expr? {
        let atom = algebra.atom(.variable(x))
        if case .power(let u, let n) = self, n.depends(on: x) { return (.multiply([n, u - .one]) as Expr).leadingRatio(by: x, algebra).map { .power(.e, $0) } }
        guard let f = algebra.form(self), f.atoms.allSatisfy({ $0 == atom || !algebra.atoms[$0].depends(on: x) }) else { return nil }
        let (n, m) = (f.top.degree(in: atom), f.bottom.degree(in: atom))
        if n < m { return .zero }
        return n == m ? (try? Fraction(f.top.coefficients(in: atom)[n], f.bottom.coefficients(in: atom)[m])).map(algebra.expr) : nil
    }

    /// `\frac{h}{h(\sqrt{x+h}+\sqrt{x})}` without the `h`
    private var withoutCommonFactors: Expr? {
        guard case .quotient(let p, let q) = self else { return nil }
        var (above, below) = (p.factors, q.factors)
        for part in above {
            guard let k = below.firstIndex(of: part) else { continue }
            below.remove(at: k)
            above.remove(at: above.firstIndex(of: part)!)
        }
        return below.count == q.factors.count ? nil : .quotient(.multiply(above), .multiply(below))
    }

    /// `\frac{1}{2\sqrt{x+h}}` for `\frac{\sqrt{x+h}-\sqrt{x}}{h}`
    private func quotientOfDerivatives(by x: String, to target: Expr, _ algebra: Algebra) -> Expr? {
        guard case .quotient(let p, let q) = self, [p, q].allSatisfy({ algebra.form($0.replacing(x, with: target))?.isZero == true }) else { return nil }
        let (above, below) = (p.differentiated(by: x), q.differentiated(by: x))
        return above.isUndefined || below.isUndefined ? nil : .quotient(above, below)
    }

    /// With the bars opened the way they are close to a point on one side.
    func withoutBars(by x: String, to target: Expr, side: Int, _ algebra: Algebra) -> Expr {
        var env = Env()
        let at = target.lanes(&env).v[0], steps = Eight(1e-3, 1e-4, 1e-5, 1e-6, 2e-3, 2e-4, 2e-5, 2e-6)
        env.push(x, at.isFinite ? Lanes(v: Eight(repeating: at) + steps * Double(side), e: .zero) : Lanes(v: Eight.one / steps * (at < 0 ? -1 : 1), e: .zero))
        return map { node in
            guard case .function(.abs, let u) = node, u.depends(on: x) else { return node }
            var copy = env
            let values = u.lanes(&copy).v
            return all(values .> 0) ? u : all(values .< 0) ? u.negated : node
        }
    }

    /// `\tan x` as `\sin x` over `\cos x`, and the like
    fileprivate static func ratio(_ name: MathFunction, _ u: Expr) -> (top: Expr, bottom: Expr)? {
        let (sin, cos) = (Expr.function(.sin, u), Expr.function(.cos, u))
        switch name {
        case .tan: return (sin, cos)
        case .cot: return (cos, sin)
        case .sec: return (.one, cos)
        case .csc: return (.one, sin)
        default: return nil
        }
    }

    var isAbsolute: Bool { if case .function(.abs, _) = self { return true } else { return false } }

    /// What this does close to a point.
    func approach(by x: String, to target: Expr, side: Int, _ algebra: Algebra) -> Approach {
        guard !hasUnknownFunction else { return .unknown }
        if let value = exactLimit(by: x, to: target, side: side, algebra) { return .value(value) }
        guard size(limit: 120) < 120, variables == [x], target.variables.isEmpty else { return .unknown }
        if side == 0, !target.isInfinite {
            guard let below = exactLimit(by: x, to: target, side: -1, algebra), let above = exactLimit(by: x, to: target, side: 1, algebra) else { return .unknown }
            return algebra.isSameValue(below, above) ? .value(below) : .split(below: below, above: above)
        }
        return Limits(x: x, target: target, side: side, algebra: algebra).swing(in: self).map(Approach.swings) ?? .unknown
    }
}

/// How a function behaves close to a point.
enum Approach: Equatable {
    case value(Expr)
    /// Different values from below and from above.
    case split(below: Expr, above: Expr)
    /// This part goes up and down for ever.
    case swings(Expr)
    case unknown
}

extension Algebra {
    /// Whether two limits are the same number, or infinite in the same direction.
    func isSameValue(_ a: Expr, _ b: Expr) -> Bool {
        if a == b { return true }
        guard !a.isInfinite, !b.isInfinite else { return false }
        return Compare.values(a, b).isEqual
    }

    /// The value of numbers among which `\infty` stands, such as `\frac{1}{\infty}`. It may be infinite.
    func extended(_ e: Expr) -> Expr? {
        guard e.variables.isEmpty, !e.usesCalculus, !e.hasMatrix else { return nil }
        let e = e.map { $0.isLogOfZero ? .negative(.infinity) : $0 }
        if e.isInfinite { return e }
        guard e.hasInfinity else { return form(e).map(expr) }
        return e.map { $0 == .infinity ? .variable("t") : $0 }.exactLimit(by: "t", to: .infinity, side: 0, self)
    }
}

struct Limits {
    let x: String
    let target: Expr
    let side: Int
    let algebra: Algebra

    private var isAtInfinity: Bool { target.unsigned.1 == .infinity }

    func number(_ e: Expr) -> Double? {
        var env = Env()
        let value = e.lanes(&env).v[0]
        return value.isNaN ? nil : value
    }

    func value(of e: Expr, depth: Int) -> Expr? {
        guard depth < 6 else { return nil }
        if !e.depends(on: x) { return e }
        if let result = growth(e, depth: depth) { return result }
        // Put the value in first.
        if !isAtInfinity {
            let direct = e.replacing(x, with: target)
            if let value = number(direct), value.isFinite, isContinuous(e, near: value), let f = algebra.form(direct) { return algebra.expr(f) }
        }
        // Cancel what is common.
        if let f = algebra.form(e) {
            let shorter = algebra.expr(f)
            if !isAtInfinity, shorter != e {
                let direct = shorter.replacing(x, with: target)
                if let value = number(direct), value.isFinite, isContinuous(e, near: value), let g = algebra.form(direct) { return algebra.expr(g) }
            }
            if isAtInfinity, let result = dominant(f) { return result }
            if !isAtInfinity, let result = pole(shorter) { return result }
        }
        if isAtInfinity, let result = Growth(target == .infinity ? e : e.replacing(x, with: .negative(.variable(x))), by: x, algebra)?.limit(algebra) { return result }
        switch e {
        case .sum(let all):
            let parts = all.map { value(of: $0, depth: depth + 1) }
            if parts.allSatisfy({ $0 != nil && !$0!.isInfinite }), let f = algebra.form(.add(parts.map { $0! })) { return algebra.expr(f) }
            // One infinity, or several of the same sign.
            let infinite = Set(parts.compactMap { $0 }.filter(\.isInfinite))
            if parts.allSatisfy({ $0 != nil }), infinite.count == 1 { return infinite.first }
            // \sqrt{x+2}-\sqrt{x}: over the sum of the two
            if infinite.count == 2, all.count == 2, e.contains(where: { if case .root = $0 { return true } else { return false } }), depth < 3 {
                let (a, b) = (all[0], all[1].negated)
                if let top = algebra.form(.power(a, 2) - .power(b, 2)).map(algebra.expr), top.size(limit: 60) < 60, let p = value(of: top, depth: depth + 1) {
                    if !p.isInfinite { return .zero }
                    // Both over x
                    let over = Expr.variable(x)
                    func divided(_ e: Expr) -> Expr {
                        if case .root(let u, 2) = e.unsigned.1, let f = algebra.form(.quotient(u, .power(over, 2))) { return e.unsigned.isNegative ? .negative(.root(algebra.expr(f), index: 2)) : .root(algebra.expr(f), index: 2) }
                        return algebra.form(.quotient(e, over)).map(algebra.expr) ?? .quotient(e, over)
                    }
                    if target == .infinity, let f = algebra.form(.quotient(top, over)), let p = value(of: algebra.expr(f), depth: depth + 1), !p.isInfinite, let q = value(of: divided(a) + divided(b), depth: depth + 1), !q.isInfinite, !q.isZero { return algebra.form(.quotient(p, q)).map(algebra.expr) }
                }
            }
        case .negative(let a): return value(of: a, depth: depth + 1).map { $0.isInfinite ? $0.negated : algebra.form($0.negated).map(algebra.expr) ?? $0.negated }
        case .product(let all):
            // \infty\cdot 0 is written as a fraction.
            if all.count == 2 {
                for (a, b) in [(all[0], all[1]), (all[1], all[0])] {
                    if let p = value(of: a, depth: depth + 1), let q = value(of: b, depth: depth + 1) {
                        if p.isInfinite, q.isZero { return hospital(b, .quotient(.one, a), depth) ?? hospital(a, .quotient(.one, b), depth) }
                    }
                }
            }
            let parts = all.map { value(of: $0, depth: depth + 1) }
            // x\sin\frac{1}{x} is squeezed to zero.
            if zip(all, parts).contains(where: { $1?.isZero == true }), zip(all, parts).allSatisfy({ $1.map { !$0.isInfinite } ?? isBounded($0) }) { return .zero }
            guard parts.allSatisfy({ $0 != nil }) else { break }
            let values = parts.map { $0! }
            if values.contains(where: \.isInfinite) {
                let signs = values.compactMap { $0.isInfinite ? ($0 == .infinity ? 1.0 : -1) : number($0) }
                guard !signs.contains(0), signs.count == values.count else { break }
                return signs.reduce(1, *) > 0 ? .infinity : .negative(.infinity)
            }
            return algebra.form(.multiply(values)).map(algebra.expr)
        case .quotient(let a, let b):
            if isBounded(a), value(of: b, depth: depth + 1)?.isInfinite == true { return .zero }
            guard let p = value(of: a, depth: depth + 1), let q = value(of: b, depth: depth + 1) else { break }
            if q.isInfinite, !p.isInfinite { return .zero }
            if p.isInfinite, !q.isInfinite, let q = number(q), q != 0 { return (q > 0) == (p == .infinity) ? .infinity : .negative(.infinity) }
            if p.isZero && q.isZero || p.isInfinite && q.isInfinite { return hospital(a, b, depth) }
            if !p.isInfinite, !q.isInfinite, !q.isZero { return algebra.form(.quotient(p, q)).map(algebra.expr) }
            // \frac{1}{\cos x} close to \frac{\pi}{2}
            if !isAtInfinity, q.isZero, !p.isZero, let result = direction(of: e) { return result }
        case .power(let a, let n):
            guard let p = value(of: a, depth: depth + 1), let q = value(of: n, depth: depth + 1) else { break }
            if p.isOne && q.isInfinite || p.isZero && q.isZero || p.isInfinite && q.isZero {
                // 1^\infty: the exponent of e
                guard let k = value(of: .product([n, .function(.ln, a)]), depth: depth + 1) else { break }
                return k.isInfinite ? (k == .infinity ? .infinity : .zero) : algebra.form(.power(.e, k)).map(algebra.expr)
            }
            if q.isInfinite, let base = number(p), base > 0, base != 1 { return (base > 1) == (q == .infinity) ? .infinity : .zero }
            if p.isInfinite, let n = number(q), n != 0 { return n < 0 ? .zero : p == .infinity || n.truncatingRemainder(dividingBy: 2) == 0 ? .infinity : n == n.rounded() ? .negative(.infinity) : nil }
        case .root(let a, let index):
            if index.depends(on: x) { return value(of: .power(a, .quotient(.one, index)), depth: depth + 1) }
            guard let p = value(of: a, depth: depth + 1) else { break }
            if p == .infinity { return .infinity }
            if !p.isInfinite { return algebra.form(.root(p, index: index)).map(algebra.expr) }
        case .function(let name, let a):
            guard let p = value(of: a, depth: depth + 1) else { break }
            // \tan x close to \frac{\pi}{2}
            if !p.isInfinite, let (top, bottom) = Expr.ratio(name, a), let below = Expr.ratio(name, p)?.bottom, algebra.form(below)?.isZero == true { return value(of: .quotient(top, bottom), depth: depth + 1) }
            if p.isInfinite {
                let isUp = p == .infinity
                switch name {
                case .exp: return isUp ? .infinity : .zero
                case .ln, .log: return isUp ? .infinity : nil
                case .arctan: return isUp ? .quotient(.pi, 2) : .negative(.quotient(.pi, 2))
                case .tanh: return isUp ? .one : .minusOne
                case .sinh: return p
                case .cosh, .abs: return .infinity
                default: return nil
                }
            }
            if name == .ln || name == .log, p.isZero { return .negative(.infinity) }
            return algebra.form(.function(name, p)).map(algebra.expr)
        default: break
        }
        return squeeze(e)
    }

    /// `\sin x` stays between -1 and 1, whatever x does.
    private func isBounded(_ e: Expr) -> Bool {
        switch e {
        case .function(let name, _): return [.sin, .cos, .arctan, .tanh].contains(name)
        case .negative(let a): return isBounded(a)
        // (-1)^{n}
        case .power(let a, let n): return isBounded(a) && n.rational.map { !$0.isNegative } == true || a.rational == -.one
        case .sum(let all), .product(let all): return all.allSatisfy(isBounded)
        default: return !e.depends(on: x) && !e.isInfinite
        }
    }

    /// Whether values close to the point come close to `value`.
    private func isContinuous(_ e: Expr, near value: Double) -> Bool {
        guard let target = number(target) else { return false }
        for direction in side == 0 ? [1.0, -1] : [Double(side)] {
            var env = Env()
            env.push(x, Lanes(v: Eight(repeating: target) + Eight(1e-3, 1e-4, 1e-5, 1e-6, 1e-3, 1e-4, 1e-5, 1e-6) * direction, e: .zero))
            let y = e.lanes(&env).v
            guard y[3].isFinite, abs(y[3] - value) <= 1e-3 * max(1, abs(value)), abs(y[3] - value) <= abs(y[0] - value) + 1e-6 * max(1, abs(value)) else { return false }
        }
        return true
    }

    /// The highest powers decide at infinity.
    private func dominant(_ f: Fraction) -> Expr? {
        let atom = algebra.atom(.variable(x))
        guard f.atoms.allSatisfy({ $0 == atom || algebra.isConstant($0) }) else { return nil }
        let (n, m) = (f.top.degree(in: atom), f.bottom.degree(in: atom))
        if f.isZero || n < m { return .zero }
        guard let top = number(algebra.expr(Fraction(f.top.coefficients(in: atom)[n]))), let bottom = number(algebra.expr(Fraction(f.bottom.coefficients(in: atom)[m]))) else { return nil }
        if n == m { return (try? Fraction(f.top.coefficients(in: atom)[n], f.bottom.coefficients(in: atom)[m])).map(algebra.expr) }
        let sign = top * bottom * (target != .infinity && (n - m) % 2 == 1 ? -1 : 1)
        return sign > 0 ? .infinity : .negative(.infinity)
    }

    /// A number over something that goes to zero.
    private func pole(_ e: Expr) -> Expr? {
        guard case .quotient(let a, let b) = e.unsigned.1, let p = number(a.replacing(x, with: target)), let q = number(b.replacing(x, with: target)), p != 0, q == 0 else { return nil }
        return direction(of: e)
    }

    /// Whether a pole goes up or down; `nil` if it does one on the left and the other on the right.
    private func direction(of e: Expr) -> Expr? {
        guard let at = number(target) else { return nil }
        var signs: Set<Bool> = []
        for direction in side == 0 ? [1.0, -1] : [Double(side)] {
            var env = Env()
            env.push(x, Lanes(at + direction * 1e-5))
            let y = e.lanes(&env).v[0]
            guard abs(y) > 1e2 else { return nil }
            signs.insert(y > 0)
        }
        return signs.count == 1 ? (signs.first! ? .infinity : .negative(.infinity)) : nil
    }

    private func hospital(_ a: Expr, _ b: Expr, _ depth: Int) -> Expr? {
        let (p, q) = (a.differentiated(by: x), b.differentiated(by: x))
        guard !p.isUndefined, !q.isUndefined, !q.isZero, let f = algebra.form(.quotient(p, q)) else { return nil }
        let new = algebra.expr(f)
        return new.size(limit: 200) < 200 ? value(of: new, depth: depth + 1) : nil
    }

    /// The part of an expression that goes up and down between two numbers, if nothing else hides it.
    func swing(in e: Expr) -> Expr? {
        guard e.depends(on: x) else { return nil }
        /// The one part that swings, while the others settle on numbers.
        func only(_ all: [Expr], mayBeZero: Bool) -> Expr? {
            var found: Expr?
            for part in all {
                if let part = swing(in: part) {
                    if found != nil { return nil }
                    found = part
                } else { guard let value = value(of: part, depth: 1), !value.isInfinite, mayBeZero || !value.isZero else { return nil } }
            }
            return found
        }
        switch e {
        case .function(.sin, let u), .function(.cos, let u):
            // \sin n\pi = 0 for whole numbers
            guard !["n", "m", "k", "N"].contains(x) else { return nil }
            return value(of: u, depth: 1)?.isInfinite == true ? e : nil
        case .negative(let a): return swing(in: a)
        case .power(let a, let n):
            if let base = a.rational, base == -.one, n.depends(on: x), value(of: n, depth: 1)?.isInfinite == true { return e }
            return n.int.map { $0 > 0 } == true ? swing(in: a).map { _ in e } : nil
        case .product(let all): return only(all, mayBeZero: false)
        case .quotient(let a, let b): return b.depends(on: x) && swing(in: b) != nil ? nil : only([a, b], mayBeZero: false)
        case .sum(let all): return only(all, mayBeZero: true)
        default: return nil
        }
    }

    /// The value of the numbers, if they settle on something simple.
    private func squeeze(_ e: Expr) -> Expr? {
        var env = Env()
        let y = Expr.limit(e, by: x, to: target, side: side).lanes(&env)
        guard y.v[0].isFinite, y.e[0] < 1e-6, let value = Rational(near: y.v[0], largestDivisor: 12, tolerance: 1e-7) else { return nil }
        return Expr(value)
    }
}

extension Expr {
    /// `\ln 0`, which stands for `-\infty`
    var isLogOfZero: Bool { if case .function(.ln, .zero) = self { return true } else if case .function(.log, .zero) = self { return true } else { return false } }
    var isInfinite: Bool { self == .infinity || self == .negative(.infinity) }
    var hasInfinity: Bool { contains { $0 == .infinity } }
    var hasLimit: Bool { contains { if case .limit = $0 { return true } else { return false } } }

    /// `\lim_{n\to\infty}R_{n}` and `\lim_{n\to\infty}\frac{n_{c}}{n}`: a letter that changes with n, and nothing on the page says how.
    var hasOpenLimit: Bool {
        contains { node in
            guard case .limit(let a, let x, let to, _) = node else { return false }
            return a.variables.subtracting(to.variables).contains { Self.isTerm($0, of: x) }
        }
    }

    /// `\lim_{x\to 0}y = 1` and `\lim_{t\to\infty}N`: about a quantity that is not known as a function.
    var isLimitOfName: Bool {
        guard let (a, x, _, _) = asLimit else { return false }
        return a.name.map { $0 != x } == true || x == "x" && a.depends(on: "y")
    }

    /// `R_{n}`, `x_{k+1}` and `n_{c}`, but not `a_{1}` and `v_{max}`
    private static func isTerm(_ name: String, of x: String) -> Bool {
        guard name != x, let i = name.firstIndex(of: "_") else { return false }
        let index = name[name.index(after: i)...].filter { !"{} ".contains($0) }
        if name[..<i] == x { return !index.allSatisfy(\.isNumber) }
        let isWord = index.count > 2 && index.allSatisfy(\.isLetter)
        return !isWord && index.contains(x) && (x.count > 1 || !index.contains("\\"))
    }
}
