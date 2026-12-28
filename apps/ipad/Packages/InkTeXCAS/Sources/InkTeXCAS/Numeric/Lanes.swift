import Foundation

typealias Eight = SIMD8<Double>

/// Eight values at once, each with a bound on its rounding error. Not a number where an expression has no real value.
struct Lanes {
    var v: Eight
    var e: Eight

    static let epsilon = 2.3e-16
    /// The error of a power that is too small for any number other than 0.
    static let least = 1e-300
    static let nan = Lanes(v: Eight(repeating: .nan), e: .zero)

    init(v: Eight, e: Eight) { (self.v, self.e) = (v, e) }
    init(_ value: Double) { (v, e) = (Eight(repeating: value), Eight(repeating: abs(value) * Self.epsilon)) }

    static func magnitude(_ x: Eight) -> Eight { x.replacing(with: -x, where: x .< 0) }

    /// Which lanes hold an ordinary number.
    var isFinite: SIMDMask<SIMD8<Int64>> { v - v .== 0 }

    @inline(__always) static func + (a: Lanes, b: Lanes) -> Lanes { Lanes(v: a.v + b.v, e: a.e + b.e) }
    @inline(__always) static prefix func - (a: Lanes) -> Lanes { Lanes(v: -a.v, e: a.e) }

    @inline(__always) static func * (a: Lanes, b: Lanes) -> Lanes {
        let v = a.v * b.v
        return Lanes(v: v, e: magnitude(a.v) * b.e + magnitude(b.v) * a.e + magnitude(v) * epsilon)
    }

    static func / (a: Lanes, b: Lanes) -> Lanes {
        var v = a.v / b.v
        v.replace(with: .nan, where: b.v .== 0)
        let size = magnitude(b.v)
        return Lanes(v: v, e: (a.e + magnitude(v) * b.e) / size + magnitude(v) * epsilon)
    }

    /// Applies a function lane by lane; `slope` tells how much an error of the input matters.
    @inline(__always) func map(_ f: (Double) -> Double, slope: (Double, Double) -> Double) -> Lanes {
        var result = self
        for i in 0..<8 {
            let x = v[i], y = f(x)
            // An infinite value of a finite one is an overflow, not a result.
            result.v[i] = y.isInfinite && x.isFinite ? .nan : y
            // e^{-\infty} is exactly zero.
            result.e[i] = (x.isInfinite && y.isFinite ? 0 : abs(slope(x, y)) * e[i]) + abs(y) * 4 * Self.epsilon
        }
        return result
    }
}

/// Values for the names in an expression.
struct Env {
    private(set) var names: [String] = []
    private(set) var values: [Lanes] = []
    /// The value of `\pm`.
    var sign = 1.0
    /// Numbers that were rounded further up on the page: each may be off by half a unit of its last digit.
    var rough: Set<Rational> = []
    /// Steps left for sums and integrals, so that nothing takes long.
    var work = 4000
    /// Inside of a sum or an integral.
    fileprivate(set) var isInside = false

    subscript(name: String) -> Lanes? {
        for i in names.indices.reversed() where names[i] == name { return values[i] }
        return nil
    }

    mutating func push(_ name: String, _ value: Lanes) {
        names.append(name)
        values.append(value)
    }

    mutating func pop() {
        names.removeLast()
        values.removeLast()
    }

    mutating func set(_ name: String, _ value: Lanes) {
        if let i = names.lastIndex(of: name) { values[i] = value } else { push(name, value) }
    }

    /// Every lane as it is in one of them.
    func lane(_ i: Int) -> Env {
        var result = self
        for k in values.indices { result.values[k] = Lanes(v: Eight(repeating: values[k].v[i]), e: Eight(repeating: values[k].e[i])) }
        return result
    }

    static func hash(_ name: String) -> UInt64 { name.utf8.reduce(0xcbf2_9ce4_8422_2325) { ($0 ^ UInt64($1)) &* 0x100_0000_01b3 } }

    enum Region: Int, CaseIterable {
        /// Positive and moderate; all positive or all negative; below one; far out; negative; close to zero; each letter with signs of its own.
        case near, both, small, far, negative, tiny, mixed
    }

    /// Every way to give four of eight values a minus, so that two letters have equal signs in some lanes and different ones in others.
    private static let mixedSigns: [Int] = (0..<256).filter { $0.nonzeroBitCount == 4 }

    /// Points that depend only on the names, so that values of different expressions can be compared.
    static func sample(_ names: some Sequence<String>, integers: Set<String> = [], in region: Region = .near) -> Env {
        var env = Env()
        for name in names {
            var random = SeededRandom(hash(name) &+ UInt64(region.rawValue) &* 0x9e37_79b9_7f4a_7c15)
            var v = Eight.zero
            let signs = mixedSigns[Int(hash(name) >> 7 % UInt64(mixedSigns.count))]
            for i in 0..<8 {
                if integers.contains(name) {
                    let start = region == .far ? 9 : 1
                    v[i] = Double(start + (i + Int(hash(name) % 5)) % 8)
                    continue
                }
                switch region {
                case .near: v[i] = Double.random(in: 0.35...3.4, using: &random)
                case .both: v[i] = Double.random(in: 0.3...4.2, using: &random) * (i % 2 == 0 ? 1 : -1)
                case .small: v[i] = Double.random(in: 0.03...0.96, using: &random)
                case .far: v[i] = Double.random(in: 5...70, using: &random) * (i % 4 == 3 ? -1 : 1)
                case .negative: v[i] = -Double.random(in: 0.2...3.7, using: &random)
                case .tiny: v[i] = Double.random(in: 0.005...0.3, using: &random) * (i % 2 == 0 ? 1 : -1)
                case .mixed: v[i] = Double.random(in: 0.3...4.2, using: &random) * (signs >> i & 1 == 0 ? 1 : -1)
                }
            }
            env.push(name, Lanes(v: v, e: .zero))
        }
        return env
    }
}

// MARK: - Evaluation

extension Expr {
    /// The value at one point; NaN if a letter has none.
    func number(_ values: [String: Double] = [:]) -> Double {
        var env = Env()
        for (name, value) in values { env.push(name, Lanes(value)) }
        return lanes(&env).v[0]
    }

    /// Eight values at once. Definitions, derivatives and matrices must have been worked out before (`Scope.resolve`).
    func lanes(_ env: inout Env) -> Lanes {
        switch self {
        case .number(let value):
            var result = Lanes(value.double)
            if !env.rough.isEmpty, value.isInteger, env.rough.contains(value) { result.e = Eight(repeating: 0.5) }
            return result
        case .decimal(let value, let places):
            var result = Lanes(value.double)
            if places >= 0, !env.rough.isEmpty, env.rough.contains(value) { result.e = Eight(repeating: 0.5 * pow(10, -Double(places))) }
            return result
        case .constant(.pi): return Lanes(.pi)
        case .constant(.e): return Lanes(M_E)
        case .constant(.infinity): return Lanes(v: Eight(repeating: .infinity), e: .zero)
        case .constant(.i): return .nan
        case .variable(let name): return env[name] ?? .nan
        case .plusMinus: return Lanes(env.sign)
        case .sum(let all):
            var result = Lanes(v: .zero, e: .zero)
            for term in all { result = result + term.lanes(&env) }
            return result
        case .product(let all):
            var result = Lanes(v: .one, e: .zero)
            for factor in all { result = result * factor.lanes(&env) }
            return result.v[0].isNaN && variables.isEmpty ? beyond(&env) ?? result : result
        case .negative(let a): return -a.lanes(&env)
        case .quotient(let a, let b):
            let result = a.lanes(&env) / b.lanes(&env)
            return result.v[0].isNaN && variables.isEmpty ? beyond(&env) ?? result : result
        case .power(let a, let b):
            if let n = b.int, abs(n) <= 64 { return Self.power(a.lanes(&env), n) }
            // The real cube root of a negative number, which `pow` does not give.
            if let exponent = b.rational, !exponent.isInteger, let q = exponent.bottom.int, let p = exponent.top.int, q < 64, abs(p) < 64 { return Self.power(Self.root(a.lanes(&env), q), p) }
            return Self.power(a.lanes(&env), b.lanes(&env))
        case .root(let a, let index):
            if let n = index.int, n > 0, n < 64 { return Self.root(a.lanes(&env), n) }
            return Self.power(a.lanes(&env), Lanes(1) / index.lanes(&env))
        case .function(let name, let a): return Self.call(name, a.lanes(&env))
        case .log(let base, let a): return Self.call(.ln, a.lanes(&env)) / Self.call(.ln, base.lanes(&env))
        case .degrees(let a): return a.lanes(&env) * Lanes(.pi / 180)
        case .list(.mixed, let all): return all[0].lanes(&env) + all[1].lanes(&env)
        case .list(.ratio, _): return divided.lanes(&env)
        case .list(let name, let all): return Self.list(name, all.map { $0.lanes(&env) })
        case .apply(let name, let primes, let arguments): return Self.unknown(name, primes, arguments.map { $0.lanes(&env) })
        case .binomial(let a, let b):
            let n = a.lanes(&env), k = b.lanes(&env)
            var result = Lanes.nan
            for i in 0..<8 {
                let top: Double = n.v[i], bottom: Double = k.v[i]
                // Nothing can be chosen from n = -5 things.
                guard top == top.rounded(), bottom == bottom.rounded(), bottom >= 0, case let count = top < bottom ? bottom : min(bottom, top - bottom), count <= 500, top >= 0 || a.variables.isEmpty else { continue }
                var value = 1.0
                for j in 0..<Int(count) { value *= (top - Double(j)) / Double(j + 1) }
                result.v[i] = value.rounded()
                result.e[i] = Swift.abs(value) * 1e-14
            }
            return result
        case .series(let body, let name, let from, let to, let isProduct):
            let (a, b) = (from.lanes(&env), to.lanes(&env))
            return Memo.value(isProduct ? .product : .sum, body, name, a, b, &env) { Self.series(body, name, a, b, isProduct, &$0) }
        case .integral(let body, let name, let from?, let to?):
            let (a, b) = (from.lanes(&env), to.lanes(&env))
            return Memo.value(.integral, body, name, a, b, &env) { Self.integral(body, name, a, b, &$0) }
        case .limit(let body, let name, let to, let side): return Self.limit(body, name, to.lanes(&env), side, &env)
        case .derivative(let body, let name, let order):
            guard order > 0, order < 6 else { return .nan }
            return (0..<order).reduce(body) { result, _ in result.differentiated(by: name) }.lanes(&env)
        case .evaluated(let body, let name, let from, let to):
            func at(_ point: Expr, _ side: Int) -> Lanes {
                let value = point.lanes(&env)
                env.push(name, value)
                let result = body.lanes(&env)
                env.pop()
                // xe^{-x} at infinity
                if value.v[0].isInfinite, result.v[0].isNaN || result.e[0].isNaN { return Self.limit(body, name, value, 0, &env) }
                // x\ln x at 0
                if side != 0, result.v[0].isNaN { return Self.limit(body, name, value, side, &env) }
                return result
            }
            guard let from else { return at(to, 0) }
            let isUp = !(to.lanes(&env).v[0] < from.lanes(&env).v[0])
            return at(to, isUp ? -1 : 1) + -at(from, isUp ? 1 : -1)
        case .piecewise(let pieces):
            var result = Lanes.nan, isOpen = SIMDMask<SIMD8<Int64>>(repeating: true)
            for piece in pieces {
                var holds = isOpen
                let sides = piece.sides.map { $0.lanes(&env) }
                for (i, relation) in piece.relations.enumerated() { holds = holds .& Self.holds(relation, sides[i].v, sides[i + 1].v) }
                let value = piece.value.lanes(&env)
                result.v.replace(with: value.v, where: holds)
                result.e.replace(with: value.e, where: holds)
                isOpen = isOpen .& .!holds
            }
            return result
        case .integral, .matrix, .transpose, .determinant, .cross: return .nan
        }
    }

    static func holds(_ relation: Relation, _ a: Eight, _ b: Eight) -> SIMDMask<SIMD8<Int64>> {
        switch relation {
        case .less: return a .< b
        case .greater: return a .> b
        case .lessOrEqual: return a .<= b
        case .greaterOrEqual: return a .>= b
        case .unequal: return a .!= b
        default: return a .== b
        }
    }

    private static func power(_ a: Lanes, _ n: Int) -> Lanes {
        if n == 0 { return Lanes(v: Eight.one + (a.v - a.v), e: .zero) }
        if n == 1 { return a }
        if n == 2 { return a * a }
        var result: Lanes?, base = a, left = abs(n)
        while left > 0 {
            if left & 1 == 1 { result = result.map { $0 * base } ?? base }
            left >>= 1
            if left > 0 { base = base * base }
        }
        return n < 0 ? Lanes(1) / result! : result!
    }

    private static func root(_ a: Lanes, _ n: Int) -> Lanes {
        if n == 1 { return a }
        return a.map({ x in
            if n == 2 { return x < 0 ? .nan : x.squareRoot() }
            if x < 0 { return n % 2 == 1 ? -pow(-x, 1 / Double(n)) : .nan }
            let root = pow(x, 1 / Double(n))
            return n == 3 ? cbrt(x) : root
        }, slope: { x, y in x == 0 ? 1e6 : y / (Double(n) * x) })
    }

    private static func power(_ a: Lanes, _ b: Lanes) -> Lanes {
        var result = Lanes.nan
        for i in 0..<8 {
            let x: Double = a.v[i], n: Double = b.v[i]
            let isDefined = x > 0 || (x == 0 ? n > 0 : n == n.rounded())
            guard isDefined else { continue }
            let y: Double = pow(x, n)
            result.v[i] = y.isInfinite && x.isFinite && n.isFinite ? .nan : y
            if x == 0 || n.isInfinite { if n.isInfinite { result.e[i] = 0 }; continue }
            let fromBase: Double = Swift.abs(n / x) * a.e[i], fromExponent: Double = Swift.abs(Foundation.log(Swift.abs(x))) * b.e[i]
            result.e[i] = y == 0 ? Lanes.least : Swift.abs(y) * (fromBase + fromExponent + 4 * Lanes.epsilon)
        }
        return result
    }

    static func call(_ name: MathFunction, _ a: Lanes) -> Lanes {
        /// 1 over a function, not a number close to its poles.
        func inverse(_ b: Lanes) -> Lanes {
            var b = b
            b.v.replace(with: .nan, where: Lanes.magnitude(b.v) .< 1e-9)
            return Lanes(1) / b
        }
        switch name {
        case .sin: return a.map({ Foundation.sin($0) }, slope: { x, _ in Foundation.cos(x) })
        case .cos: return a.map({ Foundation.cos($0) }, slope: { x, _ in Foundation.sin(x) })
        case .tan: return a.map({ abs(Foundation.cos($0)) < 1e-9 ? .nan : Foundation.tan($0) }, slope: { _, y in 1 + y * y })
        case .sec: return inverse(call(.cos, a))
        case .csc: return inverse(call(.sin, a))
        case .cot: return call(.cos, a) * inverse(call(.sin, a))
        case .arcsin: return a.map({ asin($0) }, slope: { x, _ in 1 / max(1e-6, 1 - x * x).squareRoot() })
        case .arccos: return a.map({ acos($0) }, slope: { x, _ in 1 / max(1e-6, 1 - x * x).squareRoot() })
        case .arctan: return a.map({ atan($0) }, slope: { _, _ in 1 })
        case .arcsec: return call(.arccos, Lanes(1) / a)
        case .arccsc: return call(.arcsin, Lanes(1) / a)
        case .arccot: return a.map({ .pi / 2 - atan($0) }, slope: { _, _ in 1 })
        case .sinh: return a.map({ Foundation.sinh($0) }, slope: { x, _ in Foundation.cosh(x) })
        case .cosh: return a.map({ Foundation.cosh($0) }, slope: { x, _ in Foundation.sinh(x) })
        case .tanh: return a.map({ Foundation.tanh($0) }, slope: { _, _ in 1 })
        case .sech: return Lanes(1) / call(.cosh, a)
        case .csch: return inverse(call(.sinh, a))
        case .coth: return inverse(call(.tanh, a))
        case .arsinh: return a.map({ asinh($0) }, slope: { _, _ in 1 })
        case .arcosh: return a.map({ $0 < 1 ? .nan : acosh($0) }, slope: { x, _ in 1 / max(1e-6, x * x - 1).squareRoot() })
        case .artanh: return a.map({ abs($0) >= 1 ? .nan : atanh($0) }, slope: { x, _ in 1 / max(1e-6, 1 - x * x) })
        case .exp:
            var result = a.map({ Foundation.exp($0) }, slope: { _, y in y })
            result.e.replace(with: Eight(repeating: Lanes.least), where: (result.v .== 0) .& a.isFinite)
            return result
        case .ln, .log:
            var a = a
            // An argument that is zero except for rounding has no logarithm.
            a.v.replace(with: .nan, where: a.v .<= a.e)
            return a.map({ $0 > 0 ? (name == .ln ? Foundation.log($0) : log10($0)) : .nan }, slope: { x, _ in 1 / x })
        case .abs: return Lanes(v: Lanes.magnitude(a.v), e: a.e)
        case .floor: return a.map({ ($0 + 1e-10).rounded(.down) }, slope: { _, _ in 0 })
        case .ceil: return a.map({ ($0 - 1e-10).rounded(.up) }, slope: { _, _ in 0 })
        case .factorial: return a.map({ $0 >= 0 && abs($0 - $0.rounded()) < 1e-9 && $0 < 170 ? tgamma($0.rounded() + 1).rounded() : .nan }, slope: { _, _ in 0 })
        case .re, .conjugate: return a
        case .im: return a.map({ $0.isNaN ? .nan : 0 }, slope: { _, _ in 0 })
        case .arg: return a.map({ $0.isNaN || $0 == 0 ? .nan : $0 > 0 ? 0 : .pi }, slope: { _, _ in 0 })
        }
    }

    private static func list(_ name: ListFunction, _ all: [Lanes]) -> Lanes {
        guard var result = all.first else { return .nan }
        for next in all.dropFirst() {
            for i in 0..<8 {
                let (x, y) = (result.v[i], next.v[i])
                switch name {
                case .max: result.v[i] = Swift.max(x, y)
                case .min: result.v[i] = Swift.min(x, y)
                default:
                    guard x == x.rounded(), y == y.rounded(), abs(x) < 1e15, abs(y) < 1e15, y != 0 || name == .gcd && x != 0 else { result.v[i] = .nan; continue }
                    let shared = BigInt.gcd(BigInt(Int(x)), BigInt(Int(y))).double
                    result.v[i] = name == .gcd ? shared : name == .lcm ? abs(x * y) / shared : x - y * (x / y).rounded(.down)
                }
            }
        }
        return result
    }

    /// A function that nothing is known about. It gets some smooth shape of its own, with derivatives that belong to it,
    /// so that rules such as `(fg)' = f'g + fg'` hold and nothing else does.
    private static func unknown(_ name: String, _ primes: Int, _ arguments: [Lanes]) -> Lanes {
        var random = SeededRandom(Env.hash(name))
        let a = Double.random(in: 0.7...1.9, using: &random), w = Double.random(in: 0.6...1.3, using: &random), c = Double.random(in: 0...1.5, using: &random), k = Double.random(in: 0.2...0.5, using: &random)
        var t = Lanes(0)
        for argument in arguments { t = t + argument * Lanes(arguments.count == 1 ? 1 : Double.random(in: 0.5...1.5, using: &random)) }
        let n = Double(primes)
        return t.map({ a * pow(w, n) * Foundation.sin(w * $0 + c + n * .pi / 2) + pow(k, n) * Foundation.exp(k * $0) + (primes == 0 ? 2 : 0) }, slope: { _, _ in 3 })
    }
}

// MARK: - Sums, integrals and limits

extension Expr {
    /// Whether an expression has the same value in every lane, apart from one name.
    private func isUniform(apart from: String, _ env: Env) -> Bool {
        variables.allSatisfy { name in name == from || env[name].map { $0.v == Eight(repeating: $0.v[0]) } ?? true }
    }

    /// Runs `work` once if all lanes are equal, otherwise for each lane.
    private static func byLane(_ isUniform: Bool, _ env: Env, _ work: (Env, Int) -> (Double, Double)) -> Lanes {
        var result = Lanes.nan
        if isUniform {
            let (v, e) = work(env, 0)
            return Lanes(v: Eight(repeating: v), e: Eight(repeating: e))
        }
        for i in 0..<8 { (result.v[i], result.e[i]) = work(env.lane(i), i) }
        return result
    }

    private static let eight = Eight(0, 1, 2, 3, 4, 5, 6, 7)

    private static func series(_ body: Expr, _ name: String, _ from: Lanes, _ to: Lanes, _ isProduct: Bool, _ env: inout Env) -> Lanes {
        let isUniform = from.v == Eight(repeating: from.v[0]) && to.v == Eight(repeating: to.v[0]) && body.isUniform(apart: name, env)
        var left = env.work
        let result = byLane(isUniform, env) { env, lane in
            var env = env
            let a = from.v[lane], b = to.v[lane]
            guard a == a.rounded(), abs(a) < 1e9, b == b.rounded() || b == .infinity else { return (.nan, 0) }
            if b < a { return b == a - 1 ? (isProduct ? 1 : 0, 0) : (.nan, 0) }
            env.push(name, Lanes(0))
            env.isInside = true
            var total = isProduct ? 1.0 : 0, error = 0.0, k = a, partial: [Double] = [], checkpoint = 64.0, last = 0.0
            while k <= b {
                left -= 1
                guard left > 0, left & 7 != 0 || !Deadline.isOver else { return (.nan, 0) }
                env.set(name, Lanes(v: Eight(repeating: k) + eight, e: .zero))
                let terms = body.lanes(&env)
                for i in 0..<8 where k + Double(i) <= b {
                    if isProduct { total *= terms.v[i] } else { total += terms.v[i] }
                    error += terms.e[i] + abs(total) * Lanes.epsilon
                    last = terms.v[i]
                }
                guard total.isFinite else { return (.nan, 0) }
                k += 8
                guard b == .infinity, k - a >= checkpoint else { continue }
                partial.append(total)
                if !isProduct, abs(last) < 1e-16 * max(1, abs(total)) { return (total, error + 1e-14) }
                checkpoint *= 2
                // Each doubling leaves a fixed share of the rest, so the sequence can be extended to its end.
                if partial.count == 7 {
                    // 1-1+1-... looks settled if only every eighth sum is seen.
                    guard isProduct || abs(last) < 1e-3 * max(1, abs(total)) else { return (.nan, 0) }
                    guard let (value, spread) = extrapolated(partial) else { return (.nan, 0) }
                    return (value, spread + error)
                }
            }
            return (total, isProduct ? abs(total) * 1e-14 : error)
        }
        env.work = left
        return result
    }

    /// The limit of a sequence that closes in by a steady ratio (Aitken), and how well it is known.
    private static func extrapolated(_ sequence: [Double]) -> (Double, Double)? {
        var row = sequence, best: (Double, Double)?
        let steps = zip(sequence, sequence.dropFirst()).map { $1 - $0 }
        // Steps that do not shrink belong to a sum without a limit.
        guard steps.count > 3, abs(steps[steps.count - 1]) < 0.8 * abs(steps[steps.count - 3]) || abs(steps[steps.count - 1]) < 1e-13 else { return nil }
        while row.count >= 3 {
            var next: [Double] = []
            for i in 0..<(row.count - 2) {
                let d1 = row[i + 1] - row[i], d2 = row[i + 2] - row[i + 1], bend = d2 - d1
                next.append(abs(bend) < 1e-300 ? row[i + 2] : row[i + 2] - d2 * d2 / bend)
            }
            let value = next[next.count - 1], spread = 10 * abs(value - (next.count > 1 ? next[next.count - 2] : row[row.count - 1])) + 1e-13 * abs(value)
            if spread < best?.1 ?? .infinity { best = (value, spread) }
            row = next
        }
        return best
    }

    /// Nodes and weights of the double-exponential rule, for t from 0 on, eight at a time and by step size.
    private static let nodes: [[(t: Eight, w: Eight)]] = (0..<4).map { level in
        let h = 0.5 / pow(2, Double(level)), first = level == 0 ? 0 : 1, stride = level == 0 ? 1 : 2
        // Later levels only add the points in between.
        let ts = Swift.stride(from: first, through: Int(4.4 / h), by: stride).map { Double($0) * h }
        return Swift.stride(from: 0, to: ts.count, by: 8).map { start in
            var t = Eight(repeating: 6), w = Eight.zero
            for i in 0..<8 where start + i < ts.count { (t[i], w[i]) = (ts[start + i], 1) }
            return (t, w)
        }
    }

    /// `\int_{-1}^{2}|x|\,dx` goes from -1 to 0 and from 0 to 2: with the corner between the points, only a few digits would be right.
    private static func integral(_ body: Expr, _ variable: String, _ from: Lanes, _ to: Lanes, _ env: inout Env) -> Lanes {
        let corners = corners(body, variable, from, to, env)
        guard !corners.isEmpty else { return smooth(body, variable, from, to, &env) }
        var result = Lanes(0), start = from
        for corner in corners.map({ Lanes($0) }) + [to] {
            result = result + smooth(body, variable, start, corner, &env)
            start = corner
        }
        return result
    }

    /// Where the inside of `|u|` changes its sign between the bounds, in order.
    private static func corners(_ body: Expr, _ variable: String, _ from: Lanes, _ to: Lanes, _ env: Env) -> [Double] {
        var inside: [Expr] = []
        body.visit { if case .function(.abs, let u) = $0, u.depends(on: variable), !u.usesCalculus, inside.count < 4 { inside.append(u) } }
        let (a, b) = (from.v[0], to.v[0])
        guard !inside.isEmpty, a.isFinite, b.isFinite, from.v == Eight(repeating: a), to.v == Eight(repeating: b), body.isUniform(apart: variable, env) else { return [] }
        var env = env, result: [Double] = []
        env.push(variable, Lanes(0))
        func value(_ u: Expr, _ x: Double) -> Double {
            env.set(variable, Lanes(x))
            return u.lanes(&env).v[0]
        }
        for u in inside {
            var x = a, y = value(u, a)
            for k in 1...64 {
                let next = a + (b - a) * Double(k) / 64, end = value(u, next)
                if y * end < 0 {
                    var (p, q) = (x, next)
                    for _ in 0..<50 {
                        let middle = (p + q) / 2
                        if (value(u, middle) < 0) == (y < 0) { p = middle } else { q = middle }
                    }
                    result.append((p + q) / 2)
                } else if end == 0, k < 64 { result.append(next) }
                (x, y) = (next, end)
            }
        }
        return result.count > 12 ? [] : a < b ? result.sorted() : result.sorted(by: >)
    }

    private static func smooth(_ body: Expr, _ variable: String, _ from: Lanes, _ to: Lanes, _ env: inout Env) -> Lanes {
        let isUniform = from.v == Eight(repeating: from.v[0]) && to.v == Eight(repeating: to.v[0]) && body.isUniform(apart: variable, env)
        var left = env.work
        // \int_{-\infty}^{\infty}\frac{\cos x}{x^{2}+1}dx: far out, the points are too few for the waves.
        let hasWaves = body.contains { if case .function(let name, let u) = $0 { return name.isTrigonometric && u.depends(on: variable) } else { return false } }
        let result = byLane(isUniform, env) { env, lane in
            var env = env, (a, b) = (from.v[lane], to.v[lane]), sign = 1.0
            guard !a.isNaN, !b.isNaN else { return (.nan, 0) }
            if a == b { return (0, 0) }
            if a > b { (a, b, sign) = (b, a, -1) }
            env.push(variable, Lanes(0))
            env.isInside = true
            env.work = left / 4
            func at(_ t: Eight) -> (x: Eight, slope: Eight) {
                var x = Eight.zero, slope = Eight.zero
                for i in 0..<8 {
                    let s = Double.pi / 2 * Foundation.sinh(t[i]), c = Double.pi / 2 * Foundation.cosh(t[i])
                    if a.isFinite, b.isFinite {
                        // The distance to the nearer end keeps its digits where the integrand has a pole there.
                        let near = 1 / (1 + Foundation.exp(2 * abs(s))), size = b - a
                        x[i] = s < 0 ? a + size * near : b - size * near
                        slope[i] = size * 2 * c * near * (1 - near)
                        if x[i] <= a || x[i] >= b { (x[i], slope[i]) = ((a + b) / 2, 0) }
                    } else if a.isFinite || b.isFinite {
                        let r = Foundation.exp(s)
                        x[i] = a.isFinite ? a + r : b - r
                        slope[i] = r * c
                    } else {
                        x[i] = Foundation.sinh(s)
                        slope[i] = Foundation.cosh(s) * c
                    }
                    if !slope[i].isFinite || abs(x[i]) > 1e12 { (x[i], slope[i]) = (a.isFinite ? a + 1 : b.isFinite ? b - 1 : 0, 0) }
                }
                return (x, slope)
            }
            var sum = 0.0, size = 0.0, previous = Double.nan, bad = 0, tail = 0.0, last = Double.infinity
            for level in 0..<4 {
                if Deadline.isOver { return (.nan, 0) }
                let h = 0.5 / pow(2, Double(level))
                for (t, w) in nodes[level] {
                    for direction in [1.0, -1] {
                        left -= 1
                        guard left > 0 else { return (.nan, 0) }
                        let (x, slope) = at(t * direction)
                        env.set(variable, Lanes(v: x, e: .zero))
                        let y = body.lanes(&env)
                        for i in 0..<8 where w[i] > 0 && slope[i] > 0 && !(t[i] == 0 && direction < 0) {
                            let part = y.v[i] * slope[i]
                            if part.isFinite {
                                sum += part
                                size += abs(part)
                                if hasWaves, abs(x[i]) > 25 { tail += abs(part) }
                            } else if slope[i] > 1e-9 {
                                bad += 1
                            }
                        }
                    }
                }
                let value = sum * h
                // An integrand that is undefined over a stretch has no integral.
                guard bad <= 2 else { return (.nan, 0) }
                if level > 0 {
                    let spread = abs(value - previous)
                    // It does not settle down: there is a pole between the points.
                    if level == 3, spread > 1e-3 * size * h, spread > last / 2 { return (.nan, 0) }
                    defer { last = spread }
                    if spread <= 1e-9 * max(size * h, 1e-12) || level == 3 { return spread > 0.02 * size * h ? (.nan, 0) : (value * sign, spread * (level == 3 ? 4 : 1) + 1e-14 * size * h + (a.isFinite && b.isFinite ? 0 : tail * h)) }
                }
                previous = value
            }
            return (.nan, 0)
        }
        env.work = left
        return result
    }

    private static func limit(_ body: Expr, _ name: String, _ to: Lanes, _ side: Int, _ env: inout Env) -> Lanes {
        let isUniform = to.v == Eight(repeating: to.v[0]) && body.isUniform(apart: name, env)
        guard env.work > 20, !Deadline.isOver else { return .nan }
        env.work -= 20
        return byLane(isUniform, env) { env, lane in
            var env = env
            let target = to.v[lane]
            guard !target.isNaN else { return (.nan, 0) }
            env.push(name, Lanes(0))
            func approach(_ direction: Double) -> (Double, Double)? {
                var steps = Eight.zero
                for i in 0..<8 { steps[i] = (target.isFinite ? 0.06 : 0.02) * pow(0.6, Double(i)) }
                env.set(name, target.isFinite ? Lanes(v: Eight(repeating: target) + steps * direction, e: .zero) : Lanes(v: Eight.one / steps * (target < 0 ? -1 : 1), e: .zero))
                let y = body.lanes(&env)
                guard all(y.isFinite) else { return nil }
                // Extends the polynomial through the points to a step of zero (Neville).
                var row = (0..<8).map { y.v[$0] }, previous = row[7], best = (row[7], Double.infinity)
                for k in 1..<8 {
                    for i in 0..<(8 - k) { row[i] = (steps[i] * row[i + 1] - steps[i + k] * row[i]) / (steps[i] - steps[i + k]) }
                    let spread = abs(row[7 - k] - previous)
                    if spread < best.1 { best = (row[7 - k], spread) }
                    previous = row[7 - k]
                }
                let noise = (0..<8).map { y.e[$0] }.max()! * 1e3
                // A limit has to be near: a function that runs off or swings has none.
                guard best.1 < 1e-4 * max(1, abs(best.0)), abs(y.v[7] - best.0) <= max(1e-9, 2 * abs(y.v[0] - best.0)) else { return nil }
                return (best.0, best.1 * 4 + noise)
            }
            if !target.isFinite { return approach(1) ?? (.nan, 0) }
            let above = side >= 0 ? approach(1) : nil, below = side <= 0 ? approach(-1) : nil
            if side != 0 { return above ?? below ?? (.nan, 0) }
            guard let above, let below, abs(above.0 - below.0) <= above.1 + below.1 + 1e-6 * max(1, abs(above.0)) else { return (.nan, 0) }
            return ((above.0 + below.0) / 2, above.1 + below.1 + abs(above.0 - below.0))
        }
    }
}
