import Foundation

/// Results of the differentiation rules as one would write them down: numbers are multiplied, equal factors put together and
/// like terms added, but no bracket is multiplied out. `5(3x^{2}+1)^{4}\cdot 6x` becomes `30x(3x^{2}+1)^{4}`.
extension Expr {
    var neat: Expr {
        map { node in
            switch node {
            case .sum(let all): return Self.neatSum(all)
            case .negative(let a): return a.isZero ? .zero : a.negated
            case .product, .quotient: return Factors(node).expr
            case .power(let a, let n):
                if n.isOne { return a }
                if n.isZero { return .one }
                if case .power(let b, let m) = a, let m = m.rational, let n = n.int { return .raise(b, Expr(m * Rational(n))) }
                if let a = a.rational, let n = n.int, abs(n) < 8, let value = a.raised(to: n) { return Expr(value) }
                return node
            case .function(.ln, .constant(.e)): return .one
            case .function(.abs, let u) where u.rational != nil: return Expr(u.rational!.magnitude)
            default: return node
            }
        }
    }

    /// Adds like terms where they first stand.
    private static func neatSum(_ all: [Expr]) -> Expr {
        var parts: [(rest: Expr, count: Rational)] = []
        func take(_ e: Expr, _ sign: Rational) {
            switch e {
            case .sum(let inner): inner.forEach { take($0, sign) }
            case .negative(let a): take(a, -sign)
            default:
                let factors = Factors(e), rest = factors.withoutNumber
                if let i = parts.firstIndex(where: { $0.rest == rest }) { parts[i].count = parts[i].count + sign * factors.number } else { parts.append((rest, sign * factors.number)) }
            }
        }
        all.forEach { take($0, .one) }
        let kept = parts.filter { !$0.count.isZero }.map { $0.rest.isOne ? Expr($0.count) : Factors($0.rest, times: $0.count).expr }
        return .total(kept)
    }

    /// The factors of a product or quotient, with a number in front.
    private struct Factors {
        var number = Rational.one
        private var parts: [(base: Expr, exponent: Rational, isBelow: Bool)] = []

        init(_ e: Expr, times value: Rational = .one) {
            number = value
            take(e, .one, isBelow: false)
        }

        private mutating func take(_ e: Expr, _ n: Rational, isBelow: Bool) {
            switch e {
            case .product(let all): all.forEach { take($0, n, isBelow: isBelow) }
            case .quotient(let a, let b) where n.isInteger:
                take(a, n, isBelow: isBelow)
                take(b, -n, isBelow: true)
            case .negative(let a) where n.int != nil:
                if n.int! % 2 != 0 { number = -number }
                take(a, n, isBelow: isBelow)
            case .number(let value) where n.int != nil && value.raised(to: n.int!) != nil: number = number * value.raised(to: n.int!)!
            case .power(let a, let m) where m.rational != nil && (n.isOne || n == -1): take(a, n * m.rational!, isBelow: isBelow)
            default:
                if let i = parts.firstIndex(where: { $0.base == e }) {
                    parts[i].exponent = parts[i].exponent + n
                    parts[i].isBelow = parts[i].isBelow || isBelow
                } else { parts.append((e, n, isBelow)) }
            }
        }

        var withoutNumber: Expr {
            var copy = self
            copy.number = .one
            return copy.expr
        }

        /// Numbers, letters, brackets, functions.
        private static func rank(_ e: Expr) -> Int {
            switch e {
            case .constant(.e): return 4
            case .constant: return 0
            case .variable: return 1
            case .power(let a, _): return a == .e ? 4 : rank(a)
            case .apply: return 5
            case .sum: return 3
            case .function(.ln, let u) where u.variables.isEmpty: return 6
            default: return 4
            }
        }

        /// `2xy`, not `2yx`; other letters stay as they were.
        private var ordered: [(base: Expr, exponent: Rational, isBelow: Bool)] {
            func place(_ e: Expr) -> Int {
                // u'v+uv'
                if let name = e.name, name.hasSuffix("\\prime}"), "fghuvw".contains(name.first!) { return 0 }
                return ["x": 1, "y": 2, "z": 3][e.name ?? ""] ?? (e.name?.contains("\\prime") == true || e.name?.hasPrefix("\\frac") == true || e.name?.hasPrefix("\\dot") == true || e.name.map(Expr.isDifferential) == true ? 4 : 0)
            }
            let kept = parts.filter { !$0.exponent.isZero }.enumerated().map { (key: [Self.rank($0.element.base), place($0.element.base), $0.offset], part: $0.element) }
            return kept.sorted { $0.key.lexicographicallyPrecedes($1.key) }.map(\.part)
        }

        var expr: Expr {
            if number.isZero { return .zero }
            var above: [Expr] = [], below: [Expr] = []
            for part in ordered {
                // x^{-2} stays as it is unless something was divided by x.
                if part.exponent.isNegative, part.isBelow { below.append(.raise(part.base, Expr(-part.exponent))) } else { above.append(.raise(part.base, Expr(part.exponent))) }
            }
            let size = number.magnitude
            if below.isEmpty, size.isInteger || above.isEmpty { return .multiply([Expr(number)] + above) }
            if below.isEmpty, above.allSatisfy({ $0.terms.count == 1 && !$0.contains { if case .root = $0 { return true } else { return false } } }), above.count == 1 || size.top.isOne { return .multiply([Expr(number)] + above) }
            // \frac{1}{y}\frac{dy}{dx} instead of one fraction inside another
            let rates = above.filter { $0.name?.hasPrefix("\\frac") == true }
            above.removeAll(where: rates.contains)
            let top = Expr.multiply([Expr(Rational(size.top))] + above), bottom = Expr.multiply([Expr(Rational(size.bottom))] + below)
            let whole = rates.isEmpty ? Expr.divide(top, bottom) : .product([.divide(top, bottom)] + rates)
            return number.isNegative ? .negative(whole) : whole
        }
    }
}
