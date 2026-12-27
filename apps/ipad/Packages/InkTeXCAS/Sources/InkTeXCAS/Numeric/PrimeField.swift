import Foundation

/// Calculations with remainders of a large prime. Equal expressions are equal there as well, others hardly ever, and no number is too large or too small beside another.
enum PrimeField {
    private static let prime: UInt64 = (1 << 61) - 1

    /// Whether two expressions with letters, whole numbers and fractions are the same, or `nil` if there is anything else in them.
    static func areEqual(_ a: Expr, _ b: Expr) -> Bool? {
        guard a.isRationalFunction, b.isRationalFunction, let p = value(a), let q = value(b) else { return nil }
        return p == q
    }

    private static func value(_ e: Expr) -> UInt64? {
        switch e {
        case .number(let number): return inverse(remainder(number.bottom)).map { product(remainder(number.top), $0) }
        case .variable(let name): return Env.hash(name) % prime
        case .negative(let a): return value(a).map { ($0 == 0 ? 0 : prime - $0) }
        case .sum(let all):
            var result: UInt64 = 0
            for term in all {
                guard let next = value(term) else { return nil }
                result = (result + next) % prime
            }
            return result
        case .product(let all):
            var result: UInt64 = 1
            for factor in all {
                guard let next = value(factor) else { return nil }
                result = product(result, next)
            }
            return result
        case .quotient(let a, let b):
            guard let p = value(a), let q = value(b).flatMap(inverse) else { return nil }
            return product(p, q)
        case .power(let a, let n):
            guard let n = n.int, let base = value(a) else { return nil }
            return n < 0 ? inverse(power(base, n.magnitude)) : power(base, n.magnitude)
        default: return nil
        }
    }

    private static func remainder(_ value: BigInt) -> UInt64 {
        if let small = value.int { return small < 0 ? (prime - UInt64(small.magnitude) % prime) % prime : UInt64(small) % prime }
        let m = BigInt(Int(prime))
        return UInt64(((value % m + m) % m).int ?? 0)
    }

    private static func product(_ a: UInt64, _ b: UInt64) -> UInt64 { prime.dividingFullWidth(a.multipliedFullWidth(by: b)).remainder }

    private static func power(_ a: UInt64, _ n: UInt) -> UInt64 {
        var result: UInt64 = 1, base = a, left = n
        while left > 0 {
            if left & 1 == 1 { result = product(result, base) }
            base = product(base, base)
            left >>= 1
        }
        return result
    }

    private static func inverse(_ a: UInt64) -> UInt64? { a == 0 ? nil : a == 1 ? 1 : power(a, UInt(prime - 2)) }
}
