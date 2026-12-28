import Foundation

extension Expr {
    /// `2^{5000}` and `10^{-400}`
    var isBeyondNumbers: Bool {
        guard variables.isEmpty, !isComplex, !usesCalculus, !hasMatrix else { return false }
        var env = Env()
        let value = lanes(&env).v[0]
        return (!value.isFinite || value == 0) && PrimePowers(self) != nil
    }

    /// `\frac{365!}{342!\cdot 365^{23}}` and `\frac{e^{1000}}{e^{998}}`: the parts are beyond numbers, but not the whole.
    func beyond(_ env: inout Env) -> Lanes? {
        func size(_ e: Expr) -> Double? { PrimePowers(e).map { $0.size * M_LN10 } ?? e.logarithm(&env) }
        let result: Double
        if let exact = PrimePowers(self) { result = exact.double } else {
            guard case .quotient(let a, let b) = self, let p = size(a), let q = size(b), abs(p - q) < 700 else { return nil }
            result = exp(p - q)
        }
        return result.isFinite && result != 0 ? Lanes(v: Eight(repeating: result), e: Eight(repeating: abs(result) * 1e-11)) : nil
    }

    /// How far a product may be off because of the last digits of its decimals: 0.0043 for `1.15\cdot 10^{602}`.
    var decimalBlur: Double {
        factors.reduce(0) { sum, factor in
            guard case .decimal(let value, let places) = factor, !value.isZero else { return sum }
            return sum + 0.501 * pow(10, -Double(places)) / abs(value.double)
        }
    }
}

/// A number by its prime factors, for those that no computer number can hold: `2^{100}\cdot 2^{50}`, `170!`, `10^{-400}`.
struct PrimePowers: Equatable {
    private(set) var powers: [Int: Rational] = [:]
    private(set) var isNegative = false

    /// `nil` for zero and for anything that has no such form.
    init?(_ e: Expr) {
        guard e.variables.isEmpty else { return nil }
        self.init(e, depth: 0)
    }

    private init() {}

    private init?(_ e: Expr, depth: Int) {
        guard depth < 12, !Deadline.isOver else { return nil }
        switch e {
        case .number(let value), .decimal(let value, _): self.init(value)
        case .negative(let a):
            guard let p = PrimePowers(a, depth: depth + 1) else { return nil }
            self = p
            isNegative.toggle()
        case .product(let all):
            self.init()
            for factor in all {
                guard let p = PrimePowers(factor, depth: depth + 1) else { return nil }
                add(p, times: .one)
            }
        case .quotient(let a, let b):
            guard let p = PrimePowers(a, depth: depth + 1), let q = PrimePowers(b, depth: depth + 1) else { return nil }
            self = p
            add(q, times: -.one)
        case .power(let a, let n):
            guard let n = n.fractionValue, let p = PrimePowers(a, depth: depth + 1), !p.isNegative || n.isInteger else { return nil }
            self.init()
            add(p, times: n)
            isNegative = p.isNegative && !(n * Rational(1, 2)!).isInteger
        case .root(let a, let index):
            guard let n = index.int, n > 1, let p = PrimePowers(a, depth: depth + 1), !p.isNegative, let part = Rational(1, n) else { return nil }
            self.init()
            add(p, times: part)
        case .function(.factorial, let a):
            guard let n = a.int, n >= 0, n <= 5000 else { return nil }
            self.init(factorial: n)
        case .binomial(let a, let b):
            guard let n = a.int, let k = b.int, k >= 0, k <= n, n <= 5000 else { return nil }
            self.init(factorial: n)
            add(PrimePowers(factorial: k), times: -.one)
            add(PrimePowers(factorial: n - k), times: -.one)
        case .sum(let all):
            // 2^{1000}+2^{1000}: what they share goes in front, and the rest is small.
            let parts = all.compactMap { PrimePowers($0, depth: depth + 1) }
            guard parts.count == all.count, let first = parts.first else { return nil }
            var shared = PrimePowers()
            for (prime, n) in first.powers {
                let least = parts.reduce(n) { min($0, $1.powers[prime] ?? .zero) }
                if !least.isZero { shared.powers[prime] = least }
            }
            for part in parts.dropFirst() { for (prime, n) in part.powers where first.powers[prime] == nil && n.isNegative { shared.powers[prime] = min(shared.powers[prime] ?? .zero, n) } }
            var rest = Rational.zero
            for part in parts {
                var small = part
                small.add(PrimePowers(powers: shared.powers), times: -.one)
                guard let value = small.value else { return nil }
                rest = rest + value
            }
            guard let sum = PrimePowers(rest) else { return nil }
            self = shared
            add(sum, times: .one)
        default: return nil
        }
    }

    private init(powers: [Int: Rational]) { self.powers = powers }

    private init?(_ value: Rational) {
        guard !value.isZero else { return nil }
        for (number, sign) in [(value.top.magnitude, 1), (value.bottom, -1)] {
            var number = number, p = 2
            // 10^{400}, written out
            while number.word == nil {
                guard p < 100 else { return nil }
                var count = 0
                while case let (rest, over) = number.quotientAndRemainder(dividingBy: BigInt(p)), over.isZero { (number, count) = (rest, count + 1) }
                if count > 0 { powers[p] = Rational(count * sign) }
                p += p == 2 ? 1 : 2
            }
            guard var n = number.word else { return nil }
            p = 2
            while n > 1 {
                if p * p > n || p > 100_000 {
                    guard p <= 100_000 else { return nil }
                    p = n
                }
                var count = 0
                while n % p == 0 { (n, count) = (n / p, count + 1) }
                if count > 0 { powers[p] = (powers[p] ?? .zero) + Rational(count * sign) }
                p += p == 2 ? 1 : 2
            }
        }
        isNegative = value.isNegative
    }

    private init(factorial n: Int) {
        var isPrime = [Bool](repeating: true, count: n + 1)
        for p in stride(from: 2, through: n, by: 1) where isPrime[p] {
            for k in stride(from: p * p, through: n, by: p) { isPrime[k] = false }
            var rest = n, count = 0
            while rest > 0 { (rest, count) = (rest / p, count + rest / p) }
            powers[p] = Rational(count)
        }
    }

    /// `k` if this is `base^{k}`
    func exponent(of base: PrimePowers) -> Rational? {
        guard let (prime, n) = base.powers.first, let k = powers[prime]?.divided(by: n), powers.count == base.powers.count, base.powers.allSatisfy({ powers[$0.key] == $0.value * k }) else { return nil }
        return k
    }

    /// `10^{300}` for a student who has a power of 10, and else the power of the smallest base.
    func expr(like new: Expr?) -> Expr? {
        var bases = [Expr]()
        new?.visit { if case .power(let base, _) = $0, base.int.map({ $0 > 1 }) == true { bases.append(base) } }
        for base in bases { if let p = PrimePowers(base), let k = exponent(of: p) { return k.isOne ? base : .power(base, Expr(k)) } }
        guard !isNegative, let shared = powers.values.first, powers.values.allSatisfy({ $0 == shared }) else { return nil }
        let base = Expr(powers.keys.reduce(1, *))
        return shared.isOne ? base : .power(base, Expr(shared))
    }

    /// The logarithm to base 10 without the sign
    fileprivate var size: Double { powers.reduce(0) { $0 + $1.value.double * log10(Double($1.key)) } }

    /// Whether two numbers are the same but for a share of their size.
    func isRounded(_ other: PrimePowers, blur: Double) -> Bool { isNegative == other.isNegative && blur > 0 && abs(size - other.size) <= log10(1 + blur) }

    var double: Double { value?.double ?? (isNegative ? -1 : 1) * pow(10, size) }

    /// `7.3\cdot 10^{306}`, and `1026` in full
    var approximation: String {
        if let value, abs(size) < 9 { return Difference.text(value.double, significant: value.isInteger ? 10 : 5) }
        let size = size, n = size.rounded(.down)
        return (isNegative ? "-" : "") + String(format: "%.1f", pow(10, size - n)) + "\\cdot 10^{\(Int(clamped: n))}"
    }

    private mutating func add(_ other: PrimePowers, times n: Rational) {
        for (prime, power) in other.powers {
            let sum = (powers[prime] ?? .zero) + power * n
            powers[prime] = sum.isZero ? nil : sum
        }
        if other.isNegative { isNegative.toggle() }
    }

    /// The number itself if it is of an ordinary size.
    private var value: Rational? {
        var result = Rational.one, size = 0.0
        for (prime, power) in powers {
            size += abs(power.double) * log2(Double(prime))
            guard size < 200, let n = power.int, let factor = Rational(prime).raised(to: n) else { return nil }
            result = result * factor
        }
        return isNegative ? -result : result
    }
}

extension Int {
    /// The whole part of a number of any size: nothing for `nan`, and an end far out for the infinite ones.
    init(clamped value: Double) { self = value.isNaN ? 0 : Int(Swift.max(-1e15, Swift.min(1e15, value))) }
}
