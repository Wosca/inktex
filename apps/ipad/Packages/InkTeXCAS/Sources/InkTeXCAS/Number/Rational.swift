import Foundation

/// An exact fraction in lowest terms with a positive denominator.
public struct Rational: Hashable, Comparable, Sendable, ExpressibleByIntegerLiteral, CustomStringConvertible {
    public let top: BigInt
    public let bottom: BigInt

    public static let zero = Rational(0)
    public static let one = Rational(1)

    public init(_ value: Int) { (top, bottom) = (BigInt(value), .one) }
    public init(_ value: BigInt) { (top, bottom) = (value, .one) }
    public init(integerLiteral value: Int) { self.init(value) }

    /// `nil` on a zero divisor.
    public init?(_ top: BigInt, _ bottom: BigInt) {
        guard !bottom.isZero else { return nil }
        if bottom.isOne {
            (self.top, self.bottom) = (top, bottom)
            return
        }
        let shared = BigInt.gcd(top, bottom)
        let (t, b) = shared.isOne ? (top, bottom) : (top / shared, bottom / shared)
        (self.top, self.bottom) = b.isNegative ? (-t, -b) : (t, b)
    }

    public init?(_ top: Int, _ bottom: Int) { self.init(BigInt(top), BigInt(bottom)) }

    /// A decimal such as `12.050`.
    public init?(decimal text: String) {
        let parts = text.split(separator: ".", maxSplits: 1, omittingEmptySubsequences: false)
        guard let whole = BigInt(digits: parts[0].isEmpty ? "0" : parts[0]) else { return nil }
        guard parts.count == 2, !parts[1].isEmpty else {
            self.init(whole)
            return
        }
        guard parts[1].count < 400, let digits = BigInt(digits: parts[1]), let scale = BigInt(10).raised(to: parts[1].count) else { return nil }
        self.init(whole * scale + digits, scale)
    }

    /// A value rounded to some decimal places.
    public init?(_ value: Double, places: Int) {
        guard value.isFinite, places >= 0, places < 16, let digits = BigInt(rounding: value * pow(10, Double(places))), let scale = BigInt(10).raised(to: places) else { return nil }
        self.init(digits, scale)
    }

    /// The simplest fraction within `tolerance` of a value.
    public init?(near value: Double, largestDivisor: Int = 1000, tolerance: Double = 1e-9) {
        guard value.isFinite, abs(value) < 1e12 else { return nil }
        // Continued fraction: each step gives the best approximation for its size of divisor.
        let allowed = tolerance * max(1, abs(value))
        var (p0, q0, p1, q1) = (0, 1, 1, 0), x = value
        for _ in 0..<40 {
            let whole = x.rounded(.down)
            guard abs(whole) < 1e13 else { return nil }
            let (p, o1) = p1.multipliedReportingOverflow(by: Int(whole)), (q, o2) = q1.multipliedReportingOverflow(by: Int(whole))
            guard !o1, !o2 else { return nil }
            (p0, q0, p1, q1) = (p1, q1, p + p0, q + q0)
            guard q1 <= largestDivisor else { return nil }
            if abs(Double(p1) / Double(q1) - value) <= allowed {
                self.init(p1, q1)
                return
            }
            guard x != whole else { return nil }
            x = 1 / (x - whole)
        }
        return nil
    }

    // MARK: Properties

    public var isZero: Bool { top.isZero }
    public var isOne: Bool { top.isOne && bottom.isOne }
    public var isInteger: Bool { bottom.isOne }
    public var isNegative: Bool { top.isNegative }
    public var magnitude: Rational { isNegative ? -self : self }
    public var double: Double {
        let value = top.double / bottom.double
        if value.isFinite { return value }
        // Both parts are beyond `Double`: compare their sizes instead.
        let shift = max(0, min(top.bitWidth, bottom.bitWidth) - 60), scale = BigInt.one << shift
        return (top / scale).double / (bottom / scale).double
    }
    /// The value if it is a small whole number.
    public var int: Int? { isInteger ? top.int : nil }
    public var inverse: Rational? { Rational(bottom, top) }
    public var bitWidth: Int { max(top.bitWidth, bottom.bitWidth) }
    public var description: String { isInteger ? top.description : "\(top)/\(bottom)" }

    // MARK: Arithmetic

    public static func < (a: Rational, b: Rational) -> Bool { a.top * b.bottom < b.top * a.bottom }

    private init(reducedTop: BigInt, bottom: BigInt) { (top, self.bottom) = (reducedTop, bottom) }

    public static prefix func - (a: Rational) -> Rational { Rational(reducedTop: -a.top, bottom: a.bottom) }

    public static func + (a: Rational, b: Rational) -> Rational {
        if a.bottom.isOne, b.bottom.isOne { return Rational(a.top + b.top) }
        return Rational(a.top * b.bottom + b.top * a.bottom, a.bottom * b.bottom)!
    }

    public static func - (a: Rational, b: Rational) -> Rational { a + -b }

    public static func * (a: Rational, b: Rational) -> Rational {
        if a.bottom.isOne, b.bottom.isOne { return Rational(a.top * b.top) }
        return Rational(a.top * b.top, a.bottom * b.bottom)!
    }

    /// `nil` on a zero divisor.
    public func divided(by b: Rational) -> Rational? { Rational(top * b.bottom, bottom * b.top) }

    /// `nil` for 0 to a negative power, or if the result is too large.
    public func raised(to exponent: Int) -> Rational? {
        if exponent >= 0 {
            guard let t = top.raised(to: exponent), let b = bottom.raised(to: exponent) else { return nil }
            return Rational(reducedTop: t, bottom: b)
        }
        guard exponent > -100_000 else { return nil }
        return inverse?.raised(to: -exponent)
    }

    /// The exact `n`-th root, or `nil` if it is irrational, not real, or of a number with a thousand digits.
    public func root(_ n: Int) -> Rational? {
        guard n > 0, n < 64, bitWidth < 4000 else { return nil }
        if isNegative { return n % 2 == 1 ? (-self).root(n).map { -$0 } : nil }
        let t = top.root(n), b = bottom.root(n)
        guard t.raised(to: n, limit: .max) == top, b.raised(to: n, limit: .max) == bottom else { return nil }
        return Rational(reducedTop: t, bottom: b)
    }

    public var floor: BigInt {
        let (quotient, remainder) = top.quotientAndRemainder(dividingBy: bottom)
        return remainder.isNegative ? quotient - 1 : quotient
    }
}

/// The same numbers on every run, so a verdict never flickers.
struct SeededRandom: RandomNumberGenerator {
    private var state: UInt64

    init(_ seed: UInt64 = 0x1234_5678_9abc_def1) { state = seed }

    mutating func next() -> UInt64 {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        var x = state
        x = (x ^ (x >> 30)) &* 0xbf58_476d_1ce4_e5b9
        x = (x ^ (x >> 27)) &* 0x94d0_49bb_1331_11eb
        return x ^ (x >> 31)
    }
}
