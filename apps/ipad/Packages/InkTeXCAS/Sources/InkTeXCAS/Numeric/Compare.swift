import Foundation

/// What samples say about two expressions.
enum Comparison: Equatable {
    case equal
    /// Equal for positive values, as in `\sqrt{x^{2}} = x`, or only where both are defined in a small part.
    case equalInPart
    /// Agrees once the decimals are taken as rounded.
    case equalAfterRounding
    /// The digits of the input are too few to tell.
    case tooCoarse
    case different
    case unknown

    var isEqual: Bool { self == .equal || self == .equalAfterRounding }
}

enum Compare {
    private static let counters: Set<String> = ["n", "m", "k", "l", "N", "M"]
    static let regions: [Env.Region] = [.near, .both, .small, .far, .negative]

    /// Names that only make sense as whole numbers: those in factorials, binomials, bounds of sums and exponents of -1.
    static func integerNames(_ all: [Expr]) -> Set<String> {
        var result = Set<String>()
        func visit(_ e: Expr) {
            switch e {
            case .function(.factorial, let a): result.formUnion(a.variables)
            case .binomial(let a, let b): result.formUnion(a.variables.union(b.variables))
            case .series(_, _, let from, let to, _): result.formUnion(from.variables.union(to.variables))
            case .list(let name, let parts) where [.gcd, .lcm, .mod].contains(name): for part in parts { result.formUnion(part.variables) }
            case .power(let a, let n) where a.rational?.isNegative == true: result.formUnion(n.variables)
            // \sin n\pi = 0
            case .function(let name, let a) where name.isTrigonometric && a.contains(where: { $0 == .pi }): result.formUnion(a.variables.filter(counters.contains))
            case .power(.constant(.e), let n) where n.contains(where: { $0 == .pi }) && n.contains(where: { $0 == .i }): result.formUnion(n.variables.filter(counters.contains))
            default: break
            }
            e.children.forEach(visit)
        }
        all.forEach(visit)
        return result
    }

    /// Per lane: whether two values agree, differ, or cannot be compared.
    static func lanes(_ a: Lanes, _ b: Lanes, relative: Double = 1e-9) -> (same: SIMDMask<SIMD8<Int64>>, differs: SIMDMask<SIMD8<Int64>>) {
        let known = a.isFinite .& b.isFinite
        let gap = Lanes.magnitude(a.v - b.v), (x, y) = (Lanes.magnitude(a.v), Lanes.magnitude(b.v))
        let size = x.replacing(with: y, where: x .< y)
        let allowed = size * relative + (a.e + b.e) * 40
        // A bound as large as the values says nothing.
        let isUseful = (a.e + b.e) * 4 .<= size .| (gap .<= allowed)
        // Nor is it a sign that they agree.
        let isSharp = allowed .<= size * 1e-3 .| (allowed .<= 1e-6) .| (gap .<= size * relative)
        return (known .& isSharp .& (gap .<= allowed), known .& isUseful .& (gap .> allowed))
    }

    private static func count(_ mask: SIMDMask<SIMD8<Int64>>) -> Int {
        var n = 0
        for i in 0..<8 where mask[i] { n += 1 }
        return n
    }

    /// Equality as functions of all their variables. `sign` is the value of `\pm` in both.
    static func values(_ a: Expr, _ b: Expr, positive: Set<String> = []) -> Comparison {
        if a == b { return a.contains { $0 == .undefined } ? .unknown : .equal }
        if Deadline.isOver { return .unknown }
        if a.hasPlusMinus || b.hasPlusMinus { return withSigns(a, b) }
        if a.isComplex || b.isComplex { return complex(a, b) }
        let names = a.variables.union(b.variables), whole = integerNames([a, b])
        let hasDecimals = a.hasDecimals || b.hasDecimals
        var same = 0, isBlurred = false
        for region in names.isEmpty ? [.near] : regions {
            var env = Env.sample(names, integers: whole, in: region)
            let p = a.lanes(&env), q = b.lanes(&env), (s, d) = lanes(p, q)
            let n = count(s)
            if n == 0, !any(d), !isBlurred { isBlurred = any(p.isFinite .& q.isFinite) }
            if any(d) {
                if hasDecimals { return rounded(a, b, names, whole, region) }
                // Equal in some lanes and not in others: branches such as |x|. Whole numbers can agree by chance.
                return whole.isEmpty && same + n >= 2 ? .equalInPart : .different
            }
            same += n
            if names.isEmpty, n > 0 { return .equal }
            // Two regions of agreement are enough, one of them with both signs.
            if same >= 11, region != .near { return .equal }
        }
        if same >= 4 { return .equal }
        if isBlurred { return .unknown }
        // Defined almost nowhere among the reals: roots of negative numbers and the like.
        let result = complex(a, b)
        return result == .unknown && same > 0 ? .equalInPart : result
    }

    private static func rounded(_ a: Expr, _ b: Expr, _ names: Set<String>, _ whole: Set<String>, _ region: Env.Region) -> Comparison {
        func values(_ e: Expr, rounds: Bool) -> Lanes {
            var env = Env.sample(names, integers: whole, in: region)
            env.roundsDecimals = rounds
            return e.lanes(&env)
        }
        func agree(_ p: Lanes, _ q: Lanes, _ factor: Double) -> Bool {
            let gap = Lanes.magnitude(p.v - q.v), known = p.isFinite .& q.isFinite
            let allowed: Eight = (p.e + q.e) * (factor * (1 + 1e-9)) + Lanes.magnitude(p.v) * 1e-12
            let isClose = gap .<= allowed
            return any(known) && all(isClose .| .!known)
        }
        let (p, q) = (values(a, rounds: false), values(b, rounds: false)), (r, s) = (values(a, rounds: true), values(b, rounds: true))
        // One side is exact and the other is its rounded, or cut off, value.
        if agree(p, s, 1) || agree(r, q, 1) { return .equalAfterRounding }
        if b.decimalCount == 1 && agree(p, s, 2) || a.decimalCount == 1 && agree(r, q, 2) { return .equalAfterRounding }
        return agree(r, s, 1.2) ? .tooCoarse : .different
    }

    private static func withSigns(_ a: Expr, _ b: Expr) -> Comparison {
        let (a1, a2) = (a.withSign(1), a.withSign(-1)), (b1, b2) = (b.withSign(1), b.withSign(-1))
        let straight = (values(a1, b1), values(a2, b2))
        if straight.0.isEqual, straight.1.isEqual { return straight.0 == .equal ? straight.1 : straight.0 }
        let crossed = (values(a1, b2), values(a2, b1))
        if crossed.0.isEqual, crossed.1.isEqual { return crossed.0 == .equal ? crossed.1 : crossed.0 }
        return [straight.0, straight.1].contains(.unknown) ? .unknown : [straight.0, straight.1, crossed.0, crossed.1].contains(.tooCoarse) ? .tooCoarse : .different
    }

    static func complex(_ a: Expr, _ b: Expr) -> Comparison {
        let names = a.variables.union(b.variables), whole = integerNames([a, b])
        // `z` is any complex number, other letters are real.
        var same = 0
        for k in 0..<6 {
            var values: [String: Complex] = [:]
            for name in names {
                var random = SeededRandom(Env.hash(name) &+ UInt64(k) &* 77)
                if whole.contains(name) {
                    values[name] = Complex(Double(1 + (k + Int(Env.hash(name) % 5)) % 6))
                } else {
                    let isComplex = name.first == "z" || name.first == "w"
                    let re = Double.random(in: 0.3...2.6, using: &random), im = Double.random(in: -1.8...1.8, using: &random)
                    values[name] = Complex(re: re, im: isComplex ? im : 0)
                }
            }
            let p = a.complex(values), q = b.complex(values)
            guard p.isFinite, q.isFinite else { continue }
            if (p - q).size > 1e-8 * max(1, p.size, q.size) { return a.hasDecimals || b.hasDecimals ? .tooCoarse : .different }
            same += 1
        }
        return same >= (names.isEmpty ? 1 : 3) ? .equal : .unknown
    }
}

extension Expr {
    func withSign(_ sign: Int) -> Expr { hasPlusMinus ? map { $0 == .plusMinus ? Expr(sign) : $0 } : self }

    var decimalCount: Int {
        if case .decimal(_, let places) = self { return places > 0 ? 1 : 0 }
        return children.reduce(0) { $0 + $1.decimalCount }
    }
}
