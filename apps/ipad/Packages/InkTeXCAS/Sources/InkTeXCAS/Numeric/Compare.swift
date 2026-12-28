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
    static let regions: [Env.Region] = [.near, .both, .small, .far, .negative, .tiny]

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

    /// Equality as functions of all their variables. Numbers in `rough` were rounded on the way; `isApproximate` stands for `\approx`.
    static func values(_ a: Expr, _ b: Expr, rough: Set<Rational> = [], isApproximate: Bool = false) -> Comparison {
        if a == b { return a.contains { $0 == .undefined } ? .unknown : .equal }
        if Deadline.isOver { return .unknown }
        if a.hasPlusMinus || b.hasPlusMinus { return withSigns(a, b, rough, isApproximate) }
        if a.isComplex || b.isComplex { return complex(a, b, rough) }
        let names = a.variables.union(b.variables)
        // P(1) is not 5 because the value that stands for it here comes close.
        if names.isEmpty { return a.hasUnknownFunction != b.hasUnknownFunction ? .tooCoarse : numbers(a, b, rough, isApproximate) }
        let whole = integerNames([a, b]), hasDecimals = a.hasDecimals || b.hasDecimals
        var same = 0, isBlurred = false, isFaint = true
        // \binom{n}{r}\binom{r}{k}: most other numbers have no value there.
        if whole.count > 1, !hasDecimals, rough.isEmpty {
            let found = [1, 2].compactMap { Env.ordered(for: [a, b], names, whole, seed: $0) }.map { env -> (Int, Bool) in
                var env = env
                let (s, d) = lanes(a.lanes(&env), b.lanes(&env))
                return (count(s), any(d))
            }
            if found.contains(where: \.1) { return .different }
            // \binom{n}{k} = \binom{k}{n} only has values on both sides for n = k.
            if found.contains(where: { $0.0 > 0 }), Env.isPinned(by: [a, b], names, whole) { return .different }
            if found.reduce(0, { $0 + $1.0 }) == 16 { return .equal }
        }
        /// Samples may hide a difference: 5e^{-2000t} and 6e^{-2000t} are nearly always 0, and 10^{12}x+5 has no room for the 5. `nil` if there is no better place to look.
        func closerLook() -> Comparison? {
            let isSame = hasDecimals || !rough.isEmpty ? nil : PrimeField.areEqual(a, b)
            if isSame == true { return .equal }
            var env = Env.focused(on: [a, b], names, whole) ?? Env(), isFocused = !env.names.isEmpty
            if !isFocused {
                for name in names { env.push(name, Lanes(0)) }
                // x^{2}+10^{-10} is nearly x^{2} everywhere. With decimals, a small number may have been left out.
                let (p, q) = (a.lanes(&env).v[0], b.lanes(&env).v[0])
                isFocused = abs(p - q) > 1e-6 && (isSame == false || p != 0 && q != 0)
            }
            guard isFocused else { return isSame == false ? .tooCoarse : nil }
            let sample = env, (s, d) = lanes(a.lanes(&env), b.lanes(&env))
            guard any(d) else { return isSame == false ? .tooCoarse : count(s) > 2 ? .equal : nil }
            if hasDecimals || !rough.isEmpty { return Rounding.compare(a, b, rough: rough, names: names, at: sample) }
            return count(s) > 1 ? .equalInPart : .different
        }
        func confirmed() -> Comparison { closerLook() ?? (isFaint && !a.isZero && !b.isZero ? .unknown : .equal) }
        // Close to zero is for narrow domains such as that of \arcsin 3x.
        for region in regions where region != .tiny || !isBlurred {
            var env = Env.sample(names, integers: whole, in: region)
            let p = a.lanes(&env), q = b.lanes(&env), (s, d) = lanes(p, q)
            let n = count(s)
            if n == 0, !any(d), !isBlurred { isBlurred = any(p.isFinite .& q.isFinite) }
            if any(d) {
                if !whole.isEmpty, names.count == 1, holdFromThreeOn(a, b, names.first!) { return .equalInPart }
                if hasDecimals || !rough.isEmpty {
                    // The value of a function that nobody knows only looks like a number.
                    if a.hasUnknownFunction != b.hasUnknownFunction { return .tooCoarse }
                    return Rounding.compare(a, b, rough: rough, names: names, at: .sample(names, integers: whole, in: region))
                }
                // Equal in some lanes and not in others: branches such as |x|. Whole numbers can agree by chance.
                guard whole.isEmpty, same + n >= 2 || same == 0 && region != .near && holdForSomeSigns(a, b, names) else { return .different }
                // 1-e^{-50t} and 1-e^{-60t} only look alike.
                return closerLook() == .different ? .different : .equalInPart
            }
            same += n
            isFaint = isFaint && !any(s .& (p.v .!= 0))
            // Two regions of agreement are enough, one of them with both signs.
            if same >= 11, region != .near { return confirmed() }
        }
        if same >= 4 { return confirmed() }
        if let result = closerLook() { return result }
        if isBlurred { return .unknown }
        if same == 0, names.count == 1, whole.isEmpty, !hasDecimals, rough.isEmpty, let x = names.first, let result = besideNumbers(a, b, x) { return result }
        // Defined almost nowhere among the reals: roots of negative numbers and the like.
        // \int_{-1}^{1}\frac{1}{x-a}dx has a value for some a, and \ln\frac{1-a}{1+a} for the others.
        if a.hasLongSum || b.hasLongSum { return same > 0 ? .equalInPart : .unknown }
        let result = complex(a, b, rough)
        return result == .unknown && same > 0 ? .equalInPart : result
    }

    /// `\ln(x-1000)` and `\sqrt{(x-100)(101-x)}` have values only near the numbers in them.
    private static func besideNumbers(_ a: Expr, _ b: Expr, _ x: String) -> Comparison? {
        let numbers = a.writtenNumbers.union(b.writtenNumbers).map(\.magnitude.double).filter { $0 < 1e9 }.sorted()
        for number in numbers.prefix(4) {
            for sign in [1.0, -1] {
                var env = Env()
                env.push(x, Lanes(v: (Eight(0.15, 0.4, 0.65, 0.9, 1.3, 3, 7, 12) + number) * sign, e: .zero))
                let (same, differs) = lanes(a.lanes(&env), b.lanes(&env)), n = count(same)
                if any(differs) { return n >= 2 ? .equalInPart : .different }
                if n >= 3 { return .equal }
            }
        }
        return nil
    }

    /// Whether a sum over the corners of a polygon holds for every `n` but 1 and 2: `\sum_{k=0}^{n-1}\cos^{2}\frac{2\pi k}{n} = \frac{n}{2}`.
    private static func holdFromThreeOn(_ a: Expr, _ b: Expr, _ n: String) -> Bool {
        func isAround(_ e: Expr) -> Bool { if case .series(let term, _, _, let end, _) = e { return term.depends(on: n) && end.depends(on: n) } else { return false } }
        guard a.contains(where: isAround) || b.contains(where: isAround) else { return false }
        var env = Env()
        env.push(n, Lanes(v: [3, 4, 5, 6, 7, 8, 9, 10], e: .zero))
        return count(lanes(a.lanes(&env), b.lanes(&env)).same) == 8
    }

    /// Whether two expressions agree where only some letters are negative: `\sqrt{-\frac{g}{c^{2}}}` and `\frac{\sqrt{-g}}{c}` need a negative `g` and a positive `c`.
    private static func holdForSomeSigns(_ a: Expr, _ b: Expr, _ names: Set<String>) -> Bool {
        guard names.count > 1 else { return false }
        // Among eight lanes, any two of seven letters have every pair of signs.
        let masks = [1, 2, 4, 7, 3, 5, 6]
        var env = Env.sample([], in: .near)
        for (i, name) in names.sorted().enumerated() {
            guard var value = Env.sample([name], in: .near)[name] else { return false }
            for lane in 0..<8 where (masks[i % 7] & lane).nonzeroBitCount % 2 == 1 { value.v[lane] = -value.v[lane] }
            env.push(name, value)
        }
        return count(lanes(a.lanes(&env), b.lanes(&env)).same) >= 2
    }

    /// Whether two expressions that agree for positive values also do where each letter has a sign of its own.
    static func holdForAllSigns(_ a: Expr, _ b: Expr) -> Bool {
        // The larger values are for |x-5| = 5-x.
        let names = a.variables.union(b.variables)
        return [1.0, 25].allSatisfy { scale in
            var env = Env()
            for (name, value) in zip(names, Env.sample(names, in: .mixed).values) { env.push(name, Lanes(v: value.v * scale, e: .zero)) }
            return !any(lanes(a.lanes(&env), b.lanes(&env)).differs)
        }
    }

    private static func numbers(_ a: Expr, _ b: Expr, _ rough: Set<Rational>, _ isApproximate: Bool) -> Comparison {
        // Whole numbers and fractions exactly: 99999\cdot 99999 has more digits than a sample can tell apart.
        if let p = a.fractionValue, let q = b.fractionValue {
            if p == q { return .equal }
            // 10^{-400}
            if [p, q].contains(where: { !$0.double.isFinite || $0.double == 0 && !$0.isZero }) { return .different }
            // 10^{20}+1 is not 10^{20}, which only samples cannot tell. (10^{6}+1)(10^{6}-1) is not 10^{12}+1 either.
            let isExact = rough.isEmpty && ![a, b].contains { $0.hasDecimals || WrittenNumber($0)?.hasPoint == true }
            if isExact || p.isInteger && q.isInteger, abs((p - q).double) <= (isExact ? 1e-9 : 1e-13) * abs(p.double) { return isApproximate ? .equalAfterRounding : .different }
        } else {
            var env = Env()
            let p = a.lanes(&env), q = b.lanes(&env), (s, d) = lanes(p, q)
            // 2^{2000} is no computer number, and neither is 10^{-400}.
            if !p.v[0].isFinite || !q.v[0].isFinite || p.v[0] == 0 || q.v[0] == 0, let u = PrimePowers(a), let v = PrimePowers(b) {
                return u == v ? .equal : u.isRounded(v, blur: a.decimalBlur + b.decimalBlur) ? .equalAfterRounding : isApproximate && u.isRounded(v, blur: 0.5) ? .unknown : .different
            }
            if any(s) { return isApproximate || a.hasDecimals || b.hasDecimals ? .equal : withSmallExponents(a, b) ?? .equal }
            if !any(d) { return any(p.isFinite .& q.isFinite) ? .unknown : complex(a, b, rough) }
        }
        // (1+\frac{1}{\infty})^{\infty} stands for a limit.
        if [a, b].contains(where: \.hasInfinitePower) { return .unknown }
        return Rounding.compare(a, b, rough: rough, isApproximate: isApproximate)
    }

    /// `e^{-1000}` is not `e^{-2000}`, and `1-e^{-50}` is only nearly 1. `nil` if nothing speaks against two equal samples.
    private static func withSmallExponents(_ a: Expr, _ b: Expr) -> Comparison? {
        guard let small = Expr.withSmallExponents([a, b]) else { return nil }
        var env = Env()
        guard any(lanes(small[0].lanes(&env), small[1].lanes(&env)).differs) else { return nil }
        return a.lanes(&env).v[0] == 0 ? .different : .tooCoarse
    }

    private static func withSigns(_ a: Expr, _ b: Expr, _ rough: Set<Rational>, _ isApproximate: Bool) -> Comparison {
        func values(_ a: Expr, _ b: Expr) -> Comparison { self.values(a, b, rough: rough, isApproximate: isApproximate) }
        let (a1, a2) = (a.withSign(1), a.withSign(-1)), (b1, b2) = (b.withSign(1), b.withSign(-1))
        let straight = (values(a1, b1), values(a2, b2))
        if straight.0.isEqual, straight.1.isEqual { return straight.0 == .equal ? straight.1 : straight.0 }
        let crossed = (values(a1, b2), values(a2, b1))
        if crossed.0.isEqual, crossed.1.isEqual { return crossed.0 == .equal ? crossed.1 : crossed.0 }
        return [straight.0, straight.1].contains(.unknown) ? .unknown : [straight.0, straight.1, crossed.0, crossed.1].contains(.tooCoarse) ? .tooCoarse : .different
    }

    static func complex(_ a: Expr, _ b: Expr, _ rough: Set<Rational> = []) -> Comparison {
        let names = a.variables.union(b.variables), whole = integerNames([a, b])
        if names.isEmpty { return complexNumbers(a, b) }
        var last: [String: Complex] = [:]
        // `z` is any complex number, other letters are real.
        var same = 0, scale = 1.0
        for k in 0..<9 {
            var values: [String: Complex] = [:]
            // e^{(-50+200i)t} once more where it is not almost 0
            if k == 6 {
                let largest = [a, b].exponents.map { $0.complex(last).size }.filter(\.isFinite).max() ?? 0
                guard largest > 20 else { break }
                scale = 1 / largest
            }
            for name in names {
                var random = SeededRandom(Env.hash(name) &+ UInt64(k) &* 77)
                if whole.contains(name) {
                    values[name] = Complex(Double(1 + (k + Int(Env.hash(name) % 5)) % 6))
                } else {
                    let isComplex = name.first == "z" || name.first == "w"
                    let re = Double.random(in: 0.3...2.6, using: &random), im = Double.random(in: -1.8...1.8, using: &random)
                    values[name] = Complex(re: re * scale, im: isComplex ? im * scale : 0)
                }
            }
            last = values
            let p = a.complex(values), q = b.complex(values)
            guard p.isFinite, q.isFinite else { continue }
            if (p - q).size > 1e-8 * max(1, p.size, q.size) { return a.hasDecimals || b.hasDecimals ? .tooCoarse : .different }
            same += 1
        }
        return same >= 3 ? .equal : .unknown
    }

    private static func complexNumbers(_ a: Expr, _ b: Expr) -> Comparison {
        // \int_{-\infty}^{\infty}\frac{\sin x}{x}\,dx = \text{Im}(i\pi): the integral knows how exact it is.
        for (integral, other) in [(a, b), (b, a)] where !integral.isComplex && integral.hasLongSum && !other.hasLongSum {
            let value = other.complex([:])
            guard value.isFinite else { return .unknown }
            guard abs(value.im) <= 1e-9 * value.size else { return .different }
            var env = Env()
            let (same, differs) = lanes(integral.lanes(&env), Lanes(value.re))
            return same[0] ? .equal : differs[0] ? .different : .unknown
        }
        let q = b.complex([:])
        var p = a.complex([:])
        // \arg(-3-4i) = 233.1^{\circ} is the angle -126.9^{\circ} and a full turn.
        if case .function(.arg, _) = a, b.hasDecimals, p.isFinite, q.isFinite { p = p + Complex(((q.re - p.re) / (2 * .pi)).rounded() * 2 * .pi) }
        let gap = (p - q).size, size = max(p.size, q.size)
        guard p.isFinite, q.isFinite else { return .unknown }
        if gap <= 1e-9 * size + 1e-12 { return .equal }
        if b.hasDecimals, let result = Rounding.compareParts(p, b) { return result }
        if a.hasDecimals || b.hasDecimals {
            // How far off half a unit in the last digit of each new number takes the result: 5e^{0.927i} for 3+4i.
            let (new, value) = b.hasDecimals ? (b, q) : (a, p), known = b.hasDecimals ? a.decimals : []
            let blur = new.decimals.subtracting(known).reduce(0.0) { total, number in
                let places = number.decimalPlaces ?? 0, moved = Expr.number(number + Rational(1, 2)! * (Rational(10).raised(to: -places) ?? .zero))
                let change = (new.map { if case .decimal(number, _) = $0 { return moved } else { return $0 } }.complex([:]) - value).size
                return (total * total + change * change).squareRoot()
            }
            if gap <= 1.05 * blur { return .equalAfterRounding }
            if gap <= 4 * blur { return .tooCoarse }
        }
        // Angles and logarithms may differ by whole turns, roots of -4 and the like by their sign.
        let turns = gap / (2 * .pi), isWhole = abs(turns - turns.rounded()) < 1e-9
        if isWhole, case .function(.arg, _) = a { return .equal }
        if isWhole, (a + b).contains(where: { if case .function(let name, _) = $0 { return name == .arg || name == .ln || name == .log } else { return false } }) { return .unknown }
        guard abs(p.size - q.size) <= 1e-9 * size else { return .different }
        if (a + b).contains(where: \.isManyValued) { return .unknown }
        let others = [Complex(re: p.re, im: -p.im), -p, Complex(re: -p.re, im: p.im)]
        return (a + b).contains(where: \.isRootOfNegative) && others.contains { ($0 - q).size <= 1e-9 * size } ? .unknown : .different
    }
}

extension Expr {
    fileprivate var hasInfinitePower: Bool { contains { if case .power(_, let n) = $0 { return n.contains { $0 == .infinity } } else { return false } } }

    /// One of the two values of `\pm`.
    func withSign(_ sign: Int) -> Expr {
        guard hasPlusMinus else { return self }
        switch self {
        case .plusMinus: return Expr(sign)
        case .negative(let a):
            // 1\mp 3 is 1+3 for the lower sign.
            if case .negative(let size) = a.withSign(sign) { return size }
            return .negative(a.withSign(sign))
        case .product(let all) where all.contains(.plusMinus) && all.count > 1:
            let rest = all.filter { $0 != .plusMinus }.map { $0.withSign(sign) }, size = rest.count == 1 ? rest[0] : rest.isEmpty ? .one : .product(rest)
            return sign < 0 ? .negative(size) : size
        default: return with(children.map { $0.withSign(sign) })
        }
    }

    /// `\sqrt{-4}`
    fileprivate var isRootOfNegative: Bool {
        guard case .root(let a, .number(2)) = self else { return false }
        let value = a.complex([:])
        return value.re < 0 || value.im != 0
    }

    /// `\sqrt[3]{-8}` and `(-8)^{\frac{1}{3}}`, of which the real or the principal value may be meant.
    fileprivate var isManyValued: Bool {
        let base: Expr
        switch self {
        case .root(let a, let index) where index != 2: base = a
        case .power(let a, let n) where n.int == nil: base = a
        default: return false
        }
        let value = base.complex([:])
        return value.re < 0 || value.im != 0
    }
}
