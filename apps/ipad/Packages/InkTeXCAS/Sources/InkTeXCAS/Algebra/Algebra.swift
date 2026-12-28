import Foundation

/// Exact arithmetic on expressions. Everything that is not a sum, product or whole power becomes an atom, with rules for the
/// atoms that have one: `\sqrt{2}^{2} = 2`, `i^{2} = -1`.
final class Algebra {
    private(set) var atoms: [Expr] = []
    private var index: [Expr: Int] = [:]
    /// `atom^power = value`
    private(set) var rules: [Int: (power: Int, value: Poly)] = [:]
    /// Steps left; every conversion costs some.
    private var work = 4000
    private var cache: [Expr: Fraction] = [:]
    /// By the letter of the integral, for `Expr.antiderivative`.
    var antiderivatives: [String: [Expr: Expr?]] = [:]
    /// How numbers and angles are written.
    let style: Style
    /// Quotients of the student that are no fractions but divisions, such as `12\div 3`.
    private(set) lazy var divisions = style.divisions
    /// The order of the letters in the student's lines.
    private(set) lazy var letters = style.letters
    /// Bases of the student that are taken apart into primes here, such as 10 and 1.2.
    private(set) lazy var bases = style.bases.compactMap { base -> (base: Expr, primes: [(prime: Int, count: Int)])? in
        guard let value = base.rational, let primes = try? Self.primes(value), primes.count > 1 else { return nil }
        return (base, primes)
    }
    /// Numbers that were rounded further up on the page, so that results from them are not exact.
    var rough: Set<Rational> = []

    init(style: Style = Style()) { self.style = style }

    func atom(_ e: Expr) -> Int {
        if let known = index[e] { return known }
        atoms.append(e)
        index[e] = atoms.count - 1
        return atoms.count - 1
    }

    /// Whether an atom contains a variable of the student.
    func isConstant(_ atom: Int) -> Bool { atoms[atom].variables.isEmpty }

    // MARK: Arithmetic

    func reduced(_ p: Poly) throws -> Poly {
        var p = p
        for atom in p.atoms.sorted() {
            guard let rule = rules[atom], p.degree(in: atom) >= rule.power else { continue }
            var result = Poly()
            for (n, c) in p.coefficients(in: atom).enumerated() where !c.isZero {
                var part = c.multiplied(by: Monomial(atom: atom, power: n % rule.power))
                for _ in 0..<(n / rule.power) { part = try Poly.times(part, rule.value) }
                result = result + part
            }
            p = result
            guard p.atoms.isDisjoint(with: rules.keys) || p.terms.count < 80 else { throw AlgebraFailure.tooLarge }
        }
        return p
    }

    private func fraction(_ top: Poly, _ bottom: Poly) throws -> Fraction {
        var top = try reduced(top), bottom = try reduced(bottom)
        if bottom.constant == nil { (top, bottom) = try rationalised(top, bottom) }
        return try Fraction(top, bottom)
    }

    /// Clears roots from the denominator: `1/\sqrt{2} = \sqrt{2}/2`, `1/(1+\sqrt{2}) = \sqrt{2}-1`.
    private func rationalised(_ top: Poly, _ bottom: Poly) throws -> (Poly, Poly) {
        var (top, bottom) = (top, bottom)
        for _ in 0..<3 {
            guard let atom = bottom.atoms.sorted().first(where: { rules[$0] != nil }), let rule = rules[atom] else { break }
            if bottom.terms.count == 1 {
                let factor = Poly(atom: atom, power: rule.power - bottom.degree(in: atom))
                (top, bottom) = (try reduced(try Poly.times(top, factor)), try reduced(try Poly.times(bottom, factor)))
            } else if rule.power == 2, bottom.terms.count <= 4 {
                let parts = bottom.coefficients(in: atom)
                let other = parts[0] - parts[1].multiplied(by: Monomial(atom: atom))
                let product = try reduced(try Poly.times(bottom, other))
                guard !product.isZero else { throw AlgebraFailure.undefined }
                (top, bottom) = (try reduced(try Poly.times(top, other)), product)
            } else {
                break
            }
        }
        return (top, bottom)
    }

    func add(_ a: Fraction, _ b: Fraction) throws -> Fraction {
        if a.bottom == b.bottom { return a.isPolynomial ? Fraction(a.top + b.top) : try Fraction(a.top + b.top, a.bottom) }
        return try fraction(try Poly.times(a.top, b.bottom) + (try Poly.times(b.top, a.bottom)), try Poly.times(a.bottom, b.bottom))
    }

    func subtract(_ a: Fraction, _ b: Fraction) throws -> Fraction { try add(a, -b) }

    func multiply(_ a: Fraction, _ b: Fraction) throws -> Fraction {
        if a.isPolynomial, b.isPolynomial { return Fraction(try reduced(try Poly.times(a.top, b.top))) }
        return try fraction(try Poly.times(a.top, b.top), try Poly.times(a.bottom, b.bottom))
    }

    func divide(_ a: Fraction, _ b: Fraction) throws -> Fraction {
        guard !b.isZero else { throw AlgebraFailure.undefined }
        return try fraction(try Poly.times(a.top, b.bottom), try Poly.times(a.bottom, b.top))
    }

    func power(_ a: Fraction, _ n: Int) throws -> Fraction {
        if let value = a.constant {
            guard let result = value.raised(to: n) else { throw value.isZero ? AlgebraFailure.undefined : .tooLarge }
            return Fraction(result)
        }
        // i^{2023} = i^{3}
        if n > 60, a == Fraction(imaginary()) { return try power(a, n % 4) }
        if abs(n) > 8, [a.top, a.bottom].contains(where: { ($0.terms.keys.map(\.degree).max() ?? 0) * abs(n) > 20_000 }) { throw AlgebraFailure.tooLarge }
        // x^{1000}
        if n > 60, n <= 2000, a.isPolynomial, a.top.terms.count == 1, let (m, c) = a.top.terms.first, c.isOne, m.powers.count == 1, rules[m.powers[0].atom] == nil { return Fraction(Poly(atom: m.powers[0].atom, power: m.powers[0].power * n)) }
        guard abs(n) <= 60 else { throw AlgebraFailure.tooLarge }
        if n < 0 { return try divide(.one, try power(a, -n)) }
        var result = Fraction.one, base = a, left = n
        while left > 0 {
            if left & 1 == 1 { result = try multiply(result, base) }
            left >>= 1
            if left > 0 { base = try multiply(base, base) }
        }
        return result
    }

    // MARK: Conversion

    /// The exact form, or `nil` where there is none within reason.
    func form(_ e: Expr) -> Fraction? { try? fraction(e) }

    func fraction(_ e: Expr) throws -> Fraction {
        work -= 1
        guard work > 0 else { throw AlgebraFailure.tooLarge }
        switch e {
        case .number(let value), .decimal(let value, _): return Fraction(value)
        case .constant(.infinity): throw AlgebraFailure.unsupported
        case .constant(.i): return Fraction(imaginary())
        case .constant, .variable: return Fraction(Poly(atom: atom(e)))
        case .plusMinus:
            let sign = atom(.plusMinus)
            rules[sign] = (2, .one)
            return Fraction(Poly(atom: sign))
        case .negative(let a): return -(try fraction(a))
        default: break
        }
        if let known = cache[e] { return known }
        guard !Deadline.isOver else { throw AlgebraFailure.tooLarge }
        let result = try converted(e)
        cache[e] = result
        return result
    }

    /// `F(b)-F(a)`. A bound may be infinite, or a place where F has only a limit, as `x\ln x` at 0.
    private func difference(_ a: Expr, _ x: String, _ from: Expr, _ to: Expr) throws -> Fraction {
        func end(_ point: Expr, _ other: Expr) throws -> Fraction {
            if !point.isInfinite {
                do { return try fraction(a.evaluated(x, at: point)) } catch AlgebraFailure.undefined {}
            }
            let side = point.isInfinite ? 0 : other.number() > point.number() ? 1 : -1
            guard let value = a.exactLimit(by: x, to: point, side: side, self), !value.isInfinite else { throw AlgebraFailure.unsupported }
            return try fraction(value)
        }
        return try subtract(try end(to, from), try end(from, to))
    }

    private func imaginary() -> Poly {
        let i = atom(.i)
        rules[i] = (2, Poly(-1))
        return Poly(atom: i)
    }

    private func converted(_ e: Expr) throws -> Fraction {
        switch e {
        case .sum(let all): return try all.reduce(.zero) { try add($0, try fraction($1)) }
        case .product(let all): return try all.reduce(.one) { try multiply($0, try fraction($1)) }
        case .quotient(let a, let b): return try divide(try fraction(a), try fraction(b))
        case .power(let a, let n): return try power(a, n)
        case .root(let a, let index):
            guard let n = index.int, n > 0, n < 20 else { throw AlgebraFailure.unsupported }
            return try root(try fraction(a), n)
        case .function(let name, let a): return try function(name, a)
        case .log(let base, let a): return try logarithm(a, base: base)
        case .degrees(let a): return try multiply(try fraction(a), try divide(Fraction(Poly(atom: atom(.pi))), Fraction(180)))
        case .apply(let name, let primes, let arguments):
            return Fraction(Poly(atom: atom(.apply(name, primes: primes, try arguments.map { expr(try fraction($0)) }))))
        case .derivative(let a, let name, let order):
            guard order < 6 else { throw AlgebraFailure.tooLarge }
            let result = (0..<order).reduce(a) { value, _ in value.differentiated(by: name) }
            guard !result.isUndefined else { throw AlgebraFailure.unsupported }
            return try fraction(result)
        case .integral(let a, let name, let from, let to):
            guard let inner = a.antiderivative(by: name, self) else { throw AlgebraFailure.unsupported }
            guard let from, let to else { return try fraction(inner) }
            return try difference(inner, name, from, to)
        case .evaluated(let a, let name, let from, let to):
            return try from.map { try difference(a, name, $0, to) } ?? (try fraction(a.evaluated(name, at: to)))
        case .limit(let a, let name, let to, let side):
            guard let value = a.exactLimit(by: name, to: to, side: side, self), value != .infinity, value.negated != .infinity else { throw AlgebraFailure.unsupported }
            return try fraction(value)
        case .series(let a, let name, let from, let to, let isProduct):
            if !isProduct { return try sum(a, name, from: from, to: to) }
            guard let start = try fraction(from).constant?.int, let end = try fraction(to).constant?.int, end - start < 60 else { throw AlgebraFailure.unsupported }
            return try stride(from: start, through: end, by: 1).reduce(.one) { try multiply($0, try fraction(a.replacing(name, with: Expr($1)))) }
        case .binomial(let n, let k):
            guard let k = try fraction(k).constant?.int, k >= 0, k <= 60 else { throw AlgebraFailure.unsupported }
            var result = Fraction.one, n = try fraction(n)
            for i in 0..<k {
                result = try divide(try multiply(result, n), Fraction(Rational(i + 1)))
                n = try subtract(n, .one)
            }
            return result
        case .list(.mixed, let all): return try add(try fraction(all[0]), try fraction(all[1]))
        case .list(.ratio, _): return try fraction(e.divided)
        case .list(let name, let all): return try list(name, try all.map { try fraction($0) })
        case .determinant(let a):
            guard case .matrix(let rows) = try matrix(a), rows.count == rows[0].count else { throw AlgebraFailure.unsupported }
            return try determinant(try rows.map { try $0.map { try fraction($0) } })
        case .piecewise, .matrix, .transpose, .cross: throw AlgebraFailure.unsupported
        case .number, .decimal, .constant, .variable, .plusMinus, .negative: throw AlgebraFailure.unsupported
        }
    }

    private func list(_ name: ListFunction, _ all: [Fraction]) throws -> Fraction {
        let values = all.compactMap(\.constant)
        guard values.count == all.count, var result = values.first else { throw AlgebraFailure.unsupported }
        for next in values.dropFirst() {
            switch name {
            case .max: result = Swift.max(result, next)
            case .min: result = Swift.min(result, next)
            case .gcd, .lcm, .mod:
                guard result.isInteger, next.isInteger, !next.isZero || name == .gcd && !result.isZero else { throw AlgebraFailure.undefined }
                let shared = BigInt.gcd(result.top, next.top)
                if name == .gcd { result = Rational(shared) } else if name == .lcm { result = Rational((result.top * next.top).magnitude / shared) } else {
                    result = result - next * Rational(result.divided(by: next)!.floor)
                }
            case .mixed, .ratio: throw AlgebraFailure.unsupported
            }
        }
        return Fraction(result)
    }

    // MARK: Powers and roots

    private func power(_ a: Expr, _ n: Expr) throws -> Fraction {
        let exponent = try fraction(n)
        if let value = exponent.constant {
            if let whole = value.int { return try power(try fraction(a), whole) }
            guard let q = value.bottom.int, q < 20, let p = value.top.int, abs(p) < 60 else { throw AlgebraFailure.tooLarge }
            // e^{1/2} stays together with e^{x/2}.
            if a != .e { return try power(try root(try fraction(a), q), p) }
        }
        let base = try fraction(a)
        if a == .e || base == Fraction(Poly(atom: atom(.e))) { return try exponential(.e, exponent) }
        // 4^{x} = (2^{x})^{2}, 6^{x} = 2^{x}3^{x}
        if let value = base.constant, !value.isNegative, !value.isZero {
            var result = Fraction.one, exponent = exponent
            // 10^{2\log 3} = 3^{2}
            for (monomial, factor) in exponent.isPolynomial && exponent.top.terms.count <= 8 ? exponent.top.terms : [:] {
                guard let (log, u) = monomial.powers.lazyCompactMap({ part in part.power == 1 ? self.insideLogarithm(part.atom, base: value).map { (part.atom, $0) } : nil }).first else { continue }
                result = try multiply(result, try fraction(.power(u, expr(Fraction(Poly(monomial.without(log), factor))))))
                exponent = Fraction(exponent.top - Poly(monomial, factor))
            }
            if exponent.isZero { return result }
            for (prime, count) in try Self.primes(value) { result = try multiply(result, try exponential(Expr(prime), try multiply(exponent, Fraction(Rational(count))))) }
            return result
        }
        return try exponential(expr(base), exponent)
    }

    /// The `u` of `\log_{b}u`
    private func insideLogarithm(_ atom: Int, base: Rational) -> Expr? {
        switch atoms[atom] {
        case .function(.log, let u): return base == 10 ? u : nil
        case .log(let b, let u): return b.rational == base ? u : nil
        default: return nil
        }
    }

    /// `base^exponent` as one atom for every term of the exponent, so that `e^{x+1} = e\cdot e^{x}`.
    private func exponential(_ base: Expr, _ exponent: Fraction) throws -> Fraction {
        guard exponent.isPolynomial, exponent.top.terms.count <= 8 else {
            return Fraction(Poly(atom: atom(.power(base, expr(exponent)))))
        }
        var result = Fraction.one
        for (monomial, value) in exponent.top.terms {
            guard let p = value.top.int, let q = value.bottom.int, abs(p) < 60 else { throw AlgebraFailure.tooLarge }
            // e^{k\ln u} = u^{k}
            if base == .e, let log = monomial.powers.first(where: { if case .function(.ln, _) = atoms[$0.atom] { return $0.power == 1 } else { return false } }), case .function(.ln, let u) = atoms[log.atom] {
                let rest = monomial.without(log.atom)
                result = try multiply(result, try fraction(.power(u, expr(Fraction(Poly(rest, value))))))
                continue
            }
            if monomial.isOne {
                if q == 1 { result = try multiply(result, try power(try fraction(base), p)) } else {
                    let root = atom(.power(base, .quotient(.one, Expr(q))))
                    rules[root] = (q, try fraction(base).top)
                    result = try multiply(result, try power(Fraction(Poly(atom: root)), p))
                }
                continue
            }
            // e^{i\pi}
            if base == .e, let value = try unitCircle(monomial, value) {
                result = try multiply(result, value)
                continue
            }
            let inner = expr(Fraction(Poly(monomial)))
            result = try multiply(result, try power(Fraction(Poly(atom: atom(.power(base, q == 1 ? inner : .quotient(inner, Expr(q)))))), p))
        }
        return result
    }

    private func unitCircle(_ monomial: Monomial, _ value: Rational) throws -> Fraction? {
        let powers = monomial.powers
        guard powers.count == 2, Set(powers.map { atoms[$0.atom] }) == [.i, .pi], powers.allSatisfy({ $0.power == 1 }), let sine = try Self.sine(value), let cosine = try Self.sine(value + Rational(1, 2)!) else { return nil }
        return try add(try fraction(cosine), try multiply(try fraction(sine), Fraction(imaginary())))
    }

    /// Prime factors with their exponents; those of a denominator are negative.
    static func primes(_ value: Rational) throws -> [(prime: Int, count: Int)] {
        var result: [(Int, Int)] = []
        for (part, sign) in [(value.top.magnitude, 1), (value.bottom, -1)] {
            var part = part
            // 10^{22} has many factors, but only small ones.
            if part.word == nil {
                for p in [2, 5] {
                    var count = 0
                    while (part % BigInt(p)).isZero {
                        part = part / BigInt(p)
                        count += 1
                    }
                    if count > 0 { result.append((p, count * sign)) }
                }
            }
            guard var n = part.word else { throw AlgebraFailure.tooLarge }
            var p = 2
            while p * p <= n {
                var count = 0
                while n % p == 0 {
                    n /= p
                    count += 1
                }
                if count > 0 { result.append((p, count * sign)) }
                p += p == 2 ? 1 : 2
                if p > 40_000 { throw AlgebraFailure.tooLarge }
            }
            if n > 1 { result.append((n, sign)) }
        }
        return result.map { (prime: $0.0, count: $0.1) }
    }

    func root(_ a: Fraction, _ n: Int) throws -> Fraction {
        if n == 1 || a.isZero { return a }
        if let value = a.constant { return try root(value, n) }
        guard a.isPolynomial else {
            // \sqrt{x/4} = \sqrt{x}/2, and otherwise the whole fraction stays under the root.
            if let bottom = a.bottom.constant, !bottom.isNegative { return try divide(try root(Fraction(a.top), n), try root(bottom, n)) }
            // Whole powers of letters come out: \sqrt{1/x^{2}} = 1/|x|
            let content = try Fraction(Poly(a.top.monomialContent, a.top.content.magnitude), Poly(a.bottom.monomialContent, a.bottom.content.magnitude))
            let rest = try divide(a, content)
            if rest.constant?.isOne == true { return try divide(try root(Fraction(content.top), n), try root(Fraction(content.bottom), n)) }
            let atom = atom(.root(expr(a), index: Expr(n)))
            return Fraction(Poly(atom: atom))
        }
        let content = a.top.content.magnitude, monomial = a.top.monomialContent
        // Pull out what is a whole power; the rest stays.
        var outside = Fraction.one, inside = Poly(monomial)
        for (atom, power) in monomial.powers where power >= n {
            // x \geq 0 is given if the exponent is odd, as in \sqrt{x^{3}}.
            let whole = power / n, isKnownSign = n % 2 == 1 || power % 2 == 1 || whole % 2 == 0 || isPositive(atom)
            let factor = isKnownSign ? Poly(atom: atom, power: whole) : Poly(atom: self.atom(.function(.abs, atoms[atom])), power: whole)
            outside = Fraction(try Poly.times(outside.top, factor))
            inside = inside.divided(by: Poly(atom: atom, power: whole * n))!
        }
        let rest = a.top.divided(by: Poly(monomial, content))!
        let number = try split(content, n)
        outside = try multiply(outside, Fraction(number.outside))
        // (x+1)^{2} under a square root
        if inside.isOne, number.inside.isOne, rest.terms.count > 1, n == 2, let square = try perfectRoot(rest) {
            return try multiply(outside, Fraction(Poly(atom: atom(.function(.abs, expr(Fraction(square)))))))
        }
        let left = try Poly.times(try Poly.times(inside, rest), Poly(number.inside))
        if let value = left.constant { return try multiply(outside, try root(value, n)) }
        let radical = atom(.root(expr(Fraction(left)), index: Expr(n)))
        rules[radical] = (n, left)
        return try multiply(outside, Fraction(Poly(atom: radical)))
    }

    private func isPositive(_ atom: Int) -> Bool {
        switch atoms[atom] {
        case .constant(.pi), .constant(.e), .root(_, index: .two), .function(.abs, _), .power(.constant(.e), _), .power(.number, _): return true
        default: return false
        }
    }

    /// Splits a positive number into a whole `n`-th power and the rest: 12 = 2^{2} \cdot 3.
    private func split(_ value: Rational, _ n: Int) throws -> (outside: Rational, inside: Rational) {
        if let exact = value.root(n) { return (exact, .one) }
        var outside = Rational(1), inside = Rational(1)
        for (prime, count) in try Self.primes(value) {
            // What stays inside is whole: \sqrt{2/3} = \sqrt{6}/3.
            let rest = (count % n + n) % n
            guard let out = Rational(prime).raised(to: (count - rest) / n), let left = Rational(prime).raised(to: rest) else { throw AlgebraFailure.tooLarge }
            (outside, inside) = (outside * out, inside * left)
        }
        return (outside, inside)
    }

    private func root(_ value: Rational, _ n: Int) throws -> Fraction {
        if value.isZero { return .zero }
        guard value.bitWidth < 700 else { throw AlgebraFailure.tooLarge }
        if value.isNegative {
            if n % 2 == 1 { return -(try root(-value, n)) }
            guard n == 2 else { throw AlgebraFailure.undefined }
            return try multiply(try root(-value, n), Fraction(imaginary()))
        }
        let (outside, inside) = try split(value, n)
        var result = Fraction(outside)
        for (prime, count) in try Self.primes(inside) {
            let shared = Int(BigInt.gcd(BigInt(count), BigInt(n)).int ?? 1)
            let (index, power) = (n / shared, count / shared)
            let radical = atom(.root(Expr(prime), index: Expr(index)))
            rules[radical] = (index, Poly(Rational(prime)))
            result = try multiply(result, Fraction(try reduced(Poly(atom: radical, power: power))))
        }
        return result
    }

    /// The root of a polynomial that is a square.
    func perfectRoot(_ p: Poly) throws -> Poly? {
        if p.isZero { return p }
        let lead = p.leading
        guard lead.key.powers.allSatisfy({ $0.power % 2 == 0 }), let c = lead.value.root(2) else { return nil }
        var root = Poly(lead.key.powers.reduce(Monomial.one) { $0 * Monomial(atom: $1.atom, power: $1.power / 2) }, c)
        for _ in 0..<12 {
            let rest = p - (try Poly.times(root, root))
            if rest.isZero { return root }
            let first = root.leading, next = rest.leading
            guard let m = next.key.divided(by: first.key) else { return nil }
            root.add(m, next.value.divided(by: first.value * 2)!)
        }
        return nil
    }

    // MARK: Functions

    private func function(_ name: MathFunction, _ a: Expr) throws -> Fraction {
        if name == .exp { return try power(.e, a) }
        let u = try fraction(a)
        func atomic(_ u: Fraction) -> Fraction { Fraction(Poly(atom: atom(.function(name, expr(u))))) }
        switch name {
        case .ln: return try logarithm(a, base: .e)
        case .log: return try logarithm(a, base: .number(10))
        case .abs:
            if let value = u.constant { return Fraction(value.magnitude) }
            if u.atoms.allSatisfy(isConstant), !u.atoms.contains(where: { atoms[$0] == .i }) {
                var env = Env()
                return expr(u).lanes(&env).v[0] < 0 ? -u : u
            }
            if let (re, im) = complexParts(u) { return try root(add(multiply(Fraction(re), Fraction(re)), multiply(Fraction(im), Fraction(im))), 2) }
            let content = try Fraction(Poly(u.top.content.magnitude), Poly(u.bottom.content.magnitude))
            var rest = try divide(u, content)
            if rest.top.content.isNegative { rest = -rest }
            return try multiply(content, atomic(rest))
        case .floor, .ceil:
            guard let value = u.constant else { return atomic(u) }
            return Fraction(name == .floor ? Rational(value.floor) : -Rational((-value).floor))
        case .factorial:
            guard let value = u.constant else { return atomic(u) }
            guard let n = value.int, n >= 0 else { throw AlgebraFailure.undefined }
            guard n <= 200 else { throw AlgebraFailure.tooLarge }
            return Fraction(Rational((0..<n).reduce(BigInt.one) { $0 * BigInt($1 + 1) }))
        case .re, .im, .conjugate:
            guard u.isPolynomial, u.atoms.allSatisfy({ atoms[$0] == .i || atoms[$0].variables.isEmpty }) else { return atomic(u) }
            let parts = u.top.coefficients(in: atom(.i)), real = parts[0], imaginary = parts.count > 1 ? parts[1] : .zero
            return Fraction(name == .re ? real : name == .im ? imaginary : real - imaginary.multiplied(by: Monomial(atom: atom(.i))))
        default: break
        }
        if name == .arg, let (re, im) = complexParts(u) {
            var env = Env()
            let (x, y) = (expr(re).lanes(&env).v[0], expr(im).lanes(&env).v[0])
            if let turns = Rational(near: atan2(y, x) / .pi, largestDivisor: 12, tolerance: 1e-12), x != 0 || y != 0 { return try fraction(.multiply([Expr(turns), .pi])) }
        }
        // Values at multiples of \pi/12, and those of the inverse functions.
        if name.isTrigonometric, let turns = turns(u), let value = try Self.exactValue(name, turns) { return try fraction(value) }
        if name.isInverseTrigonometric, u.atoms.allSatisfy(isConstant), let value = Self.exactAngle(name, expr(u)) { return try fraction(value) }
        if [.sinh, .tanh, .arsinh, .artanh].contains(name), u.isZero { return .zero }
        if name == .cosh || name == .sech, u.isZero { return .one }
        // \sin(-x) = -\sin x
        if !u.isZero, u.top.content.isNegative {
            switch name {
            case .sin, .tan, .csc, .cot, .arcsin, .arctan, .sinh, .tanh, .csch, .coth, .arsinh, .artanh: return -atomic(-u)
            case .cos, .sec, .cosh, .sech: return atomic(-u)
            default: break
            }
        }
        return atomic(u)
    }

    /// The angle as a multiple of \pi.
    private func turns(_ u: Fraction) -> Rational? {
        if u.isZero { return .zero }
        guard u.isPolynomial, u.top.terms.count == 1, let (m, c) = u.top.terms.first, m.powers.count == 1, m.powers[0].power == 1, atoms[m.powers[0].atom] == .pi else { return nil }
        return c
    }

    /// \sin of a multiple of \pi, where it has a simple form.
    static func sine(_ turns: Rational) throws -> Expr? {
        let steps = turns * 12
        guard steps.isInteger else { return nil }
        guard let n = (steps.top % 24).int else { return nil }
        let at = (n + 24) % 24
        let quarter: [Int: Expr] = [
            0: .zero, 1: .quotient(.sqrt(6) - .sqrt(2), 4), 2: .quotient(1, 2), 3: .quotient(.sqrt(2), 2), 4: .quotient(.sqrt(3), 2), 5: .quotient(.sqrt(6) + .sqrt(2), 4), 6: .one,
        ]
        let value = quarter[at % 12 <= 6 ? at % 12 : 12 - at % 12]!
        return at < 12 ? value : value.isZero ? value : .negative(value)
    }

    static func exactValue(_ name: MathFunction, _ turns: Rational) throws -> Expr? {
        guard let s = try sine(turns), let c = try sine(turns + Rational(1, 2)!) else { return nil }
        switch name {
        case .sin: return s
        case .cos: return c
        case .tan, .sec: if c.isZero { throw AlgebraFailure.undefined }
        case .cot, .csc: if s.isZero { throw AlgebraFailure.undefined }
        default: return nil
        }
        return name == .tan ? .quotient(s, c) : name == .cot ? .quotient(c, s) : .quotient(.one, name == .sec ? c : s)
    }

    /// `a` and `b` of a number `a+bi`
    private func complexParts(_ u: Fraction) -> (re: Poly, im: Poly)? {
        guard u.isPolynomial, u.atoms.allSatisfy({ isConstant($0) && (atoms[$0] == .i || !atoms[$0].isComplex) }) else { return nil }
        let parts = u.top.coefficients(in: atom(.i))
        return parts.count > 2 ? nil : (parts.first ?? .zero, parts.count > 1 ? parts[1] : .zero)
    }

    private static func exactAngle(_ name: MathFunction, _ u: Expr) -> Expr? {
        var env = Env()
        let angle = Expr.call(name, u.lanes(&env)).v[0] / .pi
        guard let turns = Rational(near: angle, largestDivisor: 12, tolerance: 1e-12), (turns * 12).isInteger else { return nil }
        return .multiply([Expr(turns), .pi])
    }

    private func logarithm(_ a: Expr, base: Expr) throws -> Fraction {
        let u = try fraction(a), b = try fraction(base), isNatural = b == Fraction(Poly(atom: atom(.e)))
        func atomic(_ e: Expr) -> Fraction { Fraction(Poly(atom: atom(isNatural ? .function(.ln, e) : base == .number(10) ? .function(.log, e) : .log(base: expr(b), e)))) }
        // \log_{a}a
        if u == b, u.constant == nil { return .one }
        if let value = u.constant {
            guard !value.isZero, !value.isNegative else { throw AlgebraFailure.undefined }
            if value.isOne { return .zero }
            if let c = b.constant, !isNatural {
                // \log_{4}8 = 3/2: all prime factors have the same ratio.
                let top = Dictionary(uniqueKeysWithValues: try Self.primes(value).map { ($0.prime, $0.count) }), bottom = Dictionary(uniqueKeysWithValues: try Self.primes(c).map { ($0.prime, $0.count) })
                if Set(top.keys) == Set(bottom.keys) {
                    let ratios = Set(top.map { Rational($0.value, bottom[$0.key]!)! })
                    if ratios.count == 1 { return Fraction(ratios.first!) }
                }
            }
            return try Self.primes(value).reduce(.zero) { try add($0, try multiply(Fraction(Rational($1.count)), atomic(Expr($1.prime)))) }
        }
        // \ln e^{3x} = 3x, and the logarithm of a product of powers of positive things
        if u.top.terms.count == 1, u.bottom.terms.count == 1, let (m, c) = u.top.terms.first, let (n, d) = u.bottom.terms.first, let factor = c.divided(by: d), !factor.isNegative {
            let powers = m.powers.map { ($0.atom, $0.power) } + n.powers.map { ($0.atom, -$0.power) }
            if powers.allSatisfy({ isPositive($0.0) }) {
                var result = factor.isOne ? .zero : try logarithm(Expr(factor), base: base)
                for (atom, count) in powers {
                    let part: Fraction
                    switch atoms[atom] {
                    case .constant(.e) where isNatural: part = .one
                    case .power(let inner, let n) where try fraction(inner) == b: part = try fraction(n)
                    case .power(let inner, let n): part = try multiply(try fraction(n), try logarithm(inner, base: base))
                    case .root(let inner, let index): part = try divide(try logarithm(inner, base: base), try fraction(index))
                    default: part = b == Fraction(Poly(atom: atom)) ? .one : atomic(atoms[atom])
                    }
                    result = try add(result, try multiply(part, Fraction(Rational(count))))
                }
                return result
            }
        }
        return atomic(expr(u))
    }
}
