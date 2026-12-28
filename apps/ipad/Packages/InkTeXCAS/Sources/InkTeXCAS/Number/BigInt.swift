import Foundation

extension Int {
    /// The largest number that rules calculate with. Products of two of them still fit into a machine word, and so do sums of some products.
    static let small = 1_000_000_000

    /// Digits on the page, if the number is not above `small`.
    init?(small digits: some StringProtocol) {
        guard let value = Int(digits), value.magnitude <= Self.small.magnitude else { return nil }
        self = value
    }
}

/// A whole number of any size. It stays a machine word while it fits, which is nearly always in school maths.
public struct BigInt: Hashable, Comparable, Sendable, ExpressibleByIntegerLiteral, CustomStringConvertible {
    /// Always `.small` if the value fits, so that equal numbers are stored equally.
    private enum Storage: Hashable, Sendable {
        case small(Int)
        /// Little-endian limbs without leading zeros.
        case large(isNegative: Bool, limbs: [UInt32])
    }

    private var storage: Storage

    public static let zero = BigInt(0)
    public static let one = BigInt(1)

    public init(_ value: Int) { storage = .small(value) }
    public init(integerLiteral value: Int) { storage = .small(value) }

    private init(isNegative: Bool, limbs: [UInt32]) {
        var limbs = limbs
        while limbs.last == 0 { limbs.removeLast() }
        if limbs.count <= 2 {
            let magnitude = limbs.reversed().reduce(UInt64(0)) { $0 << 32 | UInt64($1) }
            if magnitude <= UInt64(Int.max) {
                storage = .small(isNegative ? -Int(magnitude) : Int(magnitude))
                return
            }
            if isNegative, magnitude == UInt64(Int.max) + 1 {
                storage = .small(.min)
                return
            }
        }
        storage = .large(isNegative: isNegative, limbs: limbs)
    }

    /// `nil` unless every character is a digit.
    public init?(digits: some StringProtocol) {
        guard !digits.isEmpty, digits.utf8.allSatisfy({ $0 >= 48 && $0 <= 57 }) else { return nil }
        if digits.utf8.count <= 18, let value = Int(digits) {
            self.init(value)
            return
        }
        var limbs: [UInt32] = []
        for digit in digits.utf8 {
            var carry = UInt64(digit - 48)
            for i in limbs.indices {
                let next = UInt64(limbs[i]) * 10 + carry
                limbs[i] = UInt32(truncatingIfNeeded: next)
                carry = next >> 32
            }
            if carry > 0 { limbs.append(UInt32(carry)) }
        }
        self.init(isNegative: false, limbs: limbs)
    }

    /// The nearest whole number, or `nil` if the value is not finite or absurdly large.
    public init?(rounding value: Double) {
        let rounded = value.rounded()
        guard rounded.isFinite, abs(rounded) < 1e300 else { return nil }
        if abs(rounded) < 9e18 {
            self.init(Int(rounded))
            return
        }
        let shift = max(0, rounded.exponent - 52)
        self = BigInt(Int(rounded / pow(2, Double(shift)))) << Int(shift)
    }

    // MARK: Properties

    /// The value if it fits into a machine word.
    var word: Int? { if case .small(let value) = storage { return value } else { return nil } }

    /// The value if it is not above `Int.small`, so that rules can calculate with it. A page may hold numbers of any length.
    public var int: Int? { word.flatMap { $0.magnitude <= Int.small.magnitude ? $0 : nil } }

    public var isZero: Bool { storage == .small(0) }
    public var isOne: Bool { storage == .small(1) }

    public var isNegative: Bool {
        switch storage {
        case .small(let value): return value < 0
        case .large(let isNegative, _): return isNegative
        }
    }

    public var isEven: Bool {
        switch storage {
        case .small(let value): return value & 1 == 0
        case .large(_, let limbs): return limbs[0] & 1 == 0
        }
    }

    public var magnitude: BigInt { isNegative ? -self : self }

    /// Bits of the magnitude.
    public var bitWidth: Int {
        switch storage {
        case .small(let value): return Int.bitWidth - value.magnitude.leadingZeroBitCount
        case .large(_, let limbs): return limbs.count * 32 - limbs[limbs.count - 1].leadingZeroBitCount
        }
    }

    public var double: Double {
        switch storage {
        case .small(let value): return Double(value)
        case .large(let isNegative, let limbs):
            let value = limbs.reversed().reduce(0.0) { $0 * 4_294_967_296 + Double($1) }
            return isNegative ? -value : value
        }
    }

    private var limbs: [UInt32] {
        switch storage {
        case .small(let value):
            let magnitude = value.magnitude
            if magnitude == 0 { return [] }
            let low = UInt32(truncatingIfNeeded: magnitude), high = UInt32(truncatingIfNeeded: magnitude >> 32)
            return high == 0 ? [low] : [low, high]
        case .large(_, let limbs): return limbs
        }
    }

    public var description: String {
        switch storage {
        case .small(let value): return String(value)
        case .large(let isNegative, var limbs):
            var parts: [String] = []
            while !limbs.isEmpty {
                var rest: UInt64 = 0
                for i in limbs.indices.reversed() {
                    let next = rest << 32 | UInt64(limbs[i])
                    limbs[i] = UInt32(next / 1_000_000_000)
                    rest = next % 1_000_000_000
                }
                while limbs.last == 0 { limbs.removeLast() }
                let text = String(rest)
                parts.append(limbs.isEmpty ? text : String(repeating: "0", count: 9 - text.count) + text)
            }
            return (isNegative ? "-" : "") + parts.reversed().joined()
        }
    }

    // MARK: Arithmetic

    public static func < (a: BigInt, b: BigInt) -> Bool {
        if case .small(let x) = a.storage, case .small(let y) = b.storage { return x < y }
        if a.isNegative != b.isNegative { return a.isNegative }
        let order = compare(a.limbs, b.limbs)
        return a.isNegative ? order > 0 : order < 0
    }

    public static prefix func - (a: BigInt) -> BigInt {
        switch a.storage {
        case .small(let value) where value != .min: return BigInt(-value)
        default: return BigInt(isNegative: !a.isNegative, limbs: a.limbs)
        }
    }

    public static func + (a: BigInt, b: BigInt) -> BigInt {
        if case .small(let x) = a.storage, case .small(let y) = b.storage {
            let (sum, overflow) = x.addingReportingOverflow(y)
            if !overflow { return BigInt(sum) }
        }
        if a.isNegative == b.isNegative { return BigInt(isNegative: a.isNegative, limbs: add(a.limbs, b.limbs)) }
        let order = compare(a.limbs, b.limbs)
        if order == 0 { return .zero }
        return order > 0 ? BigInt(isNegative: a.isNegative, limbs: subtract(a.limbs, b.limbs))
            : BigInt(isNegative: b.isNegative, limbs: subtract(b.limbs, a.limbs))
    }

    public static func - (a: BigInt, b: BigInt) -> BigInt {
        if case .small(let x) = a.storage, case .small(let y) = b.storage {
            let (difference, overflow) = x.subtractingReportingOverflow(y)
            if !overflow { return BigInt(difference) }
        }
        return a + -b
    }

    public static func * (a: BigInt, b: BigInt) -> BigInt {
        if case .small(let x) = a.storage, case .small(let y) = b.storage {
            let (product, overflow) = x.multipliedReportingOverflow(by: y)
            if !overflow { return BigInt(product) }
        }
        let x = a.limbs, y = b.limbs
        guard !x.isEmpty, !y.isEmpty else { return .zero }
        var result = [UInt32](repeating: 0, count: x.count + y.count)
        for i in x.indices {
            var carry: UInt64 = 0
            for j in y.indices {
                let next = UInt64(x[i]) * UInt64(y[j]) + UInt64(result[i + j]) + carry
                result[i + j] = UInt32(truncatingIfNeeded: next)
                carry = next >> 32
            }
            result[i + y.count] = UInt32(carry)
        }
        return BigInt(isNegative: a.isNegative != b.isNegative, limbs: result)
    }

    public static func << (a: BigInt, shift: Int) -> BigInt {
        guard shift > 0, !a.isZero else { return a }
        let words = shift / 32, bits = shift % 32
        var result = [UInt32](repeating: 0, count: words), carry: UInt32 = 0
        for limb in a.limbs {
            result.append(bits == 0 ? limb : limb << UInt32(bits) | carry)
            carry = bits == 0 ? 0 : limb >> UInt32(32 - bits)
        }
        result.append(carry)
        return BigInt(isNegative: a.isNegative, limbs: result)
    }

    /// Division that rounds towards zero, like `Int`. The divisor must not be zero.
    public func quotientAndRemainder(dividingBy b: BigInt) -> (quotient: BigInt, remainder: BigInt) {
        precondition(!b.isZero, "division by zero")
        if case .small(let x) = storage, case .small(let y) = b.storage, !(x == .min && y == -1) {
            return (BigInt(x / y), BigInt(x % y))
        }
        let (quotient, remainder) = Self.divide(limbs, b.limbs)
        return (BigInt(isNegative: isNegative != b.isNegative, limbs: quotient), BigInt(isNegative: isNegative, limbs: remainder))
    }

    public static func / (a: BigInt, b: BigInt) -> BigInt { a.quotientAndRemainder(dividingBy: b).quotient }
    public static func % (a: BigInt, b: BigInt) -> BigInt { a.quotientAndRemainder(dividingBy: b).remainder }

    public static func gcd(_ a: BigInt, _ b: BigInt) -> BigInt {
        if case .small(let x) = a.storage, case .small(let y) = b.storage {
            var (p, q) = (x.magnitude, y.magnitude)
            while q != 0 { (p, q) = (q, p % q) }
            return p <= UInt(Int.max) ? BigInt(Int(p)) : -BigInt(.min)
        }
        if a.isOne || b.isOne { return .one }
        var (p, q) = (a.magnitude, b.magnitude)
        while !q.isZero { (p, q) = (q, p % q) }
        return p
    }

    /// `nil` if the result would have more than `limit` bits.
    public func raised(to exponent: Int, limit: Int = 4096) -> BigInt? {
        guard exponent >= 0 else { return nil }
        if exponent == 0 || isOne { return .one }
        if isZero { return .zero }
        if self == BigInt(-1) { return exponent % 2 == 0 ? .one : self }
        guard exponent < limit, (bitWidth - 1) * exponent < limit else { return nil }
        var result = BigInt.one, base = self, n = exponent
        while n > 0 {
            if n & 1 == 1 { result = result * base }
            n >>= 1
            if n > 0 { base = base * base }
        }
        return result
    }

    /// The largest whole number whose `n`-th power is not above this one.
    public func root(_ n: Int) -> BigInt {
        guard !isNegative, n > 1, self > .one else { return self }
        // Newton's method from above
        var root = BigInt.one << (bitWidth / n + 1)
        while let power = root.raised(to: n - 1, limit: .max) {
            let next = (root * BigInt(n - 1) + self / power) / BigInt(n)
            if next >= root { break }
            root = next
        }
        return root
    }

    // MARK: Limbs

    private static func compare(_ a: [UInt32], _ b: [UInt32]) -> Int {
        if a.count != b.count { return a.count < b.count ? -1 : 1 }
        for i in a.indices.reversed() where a[i] != b[i] { return a[i] < b[i] ? -1 : 1 }
        return 0
    }

    private static func add(_ a: [UInt32], _ b: [UInt32]) -> [UInt32] {
        let (long, short) = a.count >= b.count ? (a, b) : (b, a)
        var result = long, carry: UInt64 = 0
        for i in long.indices {
            let next = UInt64(long[i]) + (i < short.count ? UInt64(short[i]) : 0) + carry
            result[i] = UInt32(truncatingIfNeeded: next)
            carry = next >> 32
        }
        if carry > 0 { result.append(UInt32(carry)) }
        return result
    }

    /// `a` must not be smaller than `b`.
    private static func subtract(_ a: [UInt32], _ b: [UInt32]) -> [UInt32] {
        var result = a, borrow: Int64 = 0
        for i in a.indices {
            var next = Int64(a[i]) - (i < b.count ? Int64(b[i]) : 0) - borrow
            borrow = next < 0 ? 1 : 0
            if next < 0 { next += 1 << 32 }
            result[i] = UInt32(next)
        }
        return result
    }

    /// Schoolbook division (Knuth, algorithm D).
    private static func divide(_ a: [UInt32], _ b: [UInt32]) -> ([UInt32], [UInt32]) {
        if compare(a, b) < 0 { return ([], a) }
        if b.count == 1 {
            var result = a, rest: UInt64 = 0
            for i in a.indices.reversed() {
                let next = rest << 32 | UInt64(a[i])
                result[i] = UInt32(next / UInt64(b[0]))
                rest = next % UInt64(b[0])
            }
            return (result, [UInt32(rest)])
        }
        // Shifted so that the top bit of the divisor is set: then each guessed digit is at most two too large.
        let shift = UInt32(b[b.count - 1].leadingZeroBitCount)
        func shifted(_ x: [UInt32]) -> [UInt32] {
            guard shift > 0 else { return x + [0] }
            var result: [UInt32] = [], carry: UInt32 = 0
            for limb in x {
                result.append(limb << shift | carry)
                carry = limb >> (32 - shift)
            }
            return result + [carry]
        }
        var u = shifted(a)
        let v = Array(shifted(b).prefix(b.count)), n = v.count, m = u.count - n - 1
        var quotient = [UInt32](repeating: 0, count: m + 1)
        for j in stride(from: m, through: 0, by: -1) {
            let top = UInt64(u[j + n]) << 32 | UInt64(u[j + n - 1])
            var digit = top / UInt64(v[n - 1]), rest = top % UInt64(v[n - 1])
            while digit > 0xffff_ffff || digit * UInt64(v[n - 2]) > rest << 32 | UInt64(u[j + n - 2]) {
                digit -= 1
                rest += UInt64(v[n - 1])
                if rest > 0xffff_ffff { break }
            }
            var borrow: Int64 = 0, carry: UInt64 = 0
            for i in 0..<n {
                let product = digit * UInt64(v[i]) + carry
                carry = product >> 32
                let next = Int64(u[i + j]) - borrow - Int64(product & 0xffff_ffff)
                u[i + j] = UInt32(truncatingIfNeeded: next)
                borrow = next < 0 ? 1 : 0
            }
            let next = Int64(u[j + n]) - borrow - Int64(carry)
            u[j + n] = UInt32(truncatingIfNeeded: next)
            if next < 0 {
                digit -= 1
                var carry: UInt64 = 0
                for i in 0..<n {
                    let sum = UInt64(u[i + j]) + UInt64(v[i]) + carry
                    u[i + j] = UInt32(truncatingIfNeeded: sum)
                    carry = sum >> 32
                }
                u[j + n] = u[j + n] &+ UInt32(carry)
            }
            quotient[j] = UInt32(digit)
        }
        var remainder = Array(u.prefix(n))
        if shift > 0 {
            for i in 0..<n { remainder[i] = remainder[i] >> shift | (i + 1 < n ? remainder[i + 1] << (32 - shift) : 0) }
        }
        return (quotient, remainder)
    }
}
