import Foundation

struct Fraction: Equatable, Hashable, Sendable {
    let top: Int
    let bottom: Int

    static let zero = Fraction(0)
    static let one = Fraction(1)

    init(_ value: Int) { (top, bottom) = (value, 1) }

    /// `nil` on a zero divisor.
    init?(_ top: Int, _ bottom: Int) {
        guard bottom != 0, top != .min, bottom != .min else { return nil }
        var (a, b) = (abs(top), abs(bottom))
        while b != 0 { (a, b) = (b, a % b) }
        let sign = bottom < 0 ? -1 : 1
        (self.top, self.bottom) = (sign * top / max(a, 1), abs(bottom) / max(a, 1))
    }

    /// The simplest fraction close to a value.
    init?(near value: Double, largestDivisor: Int = 1000) {
        guard value.isFinite, abs(value) < 1e9 else { return nil }
        for bottom in 1...largestDivisor {
            let top = (value * Double(bottom)).rounded()
            if abs(top / Double(bottom) - value) <= 1e-9 * max(1, abs(value)) {
                self.init(Int(top), bottom)
                return
            }
        }
        return nil
    }

    var value: Double { Double(top) / Double(bottom) }
    var isNegative: Bool { top < 0 }
    var magnitude: Fraction { Fraction(abs(top), bottom)! }

    var latex: String {
        bottom == 1 ? "\(top)" : "\(top < 0 ? "-" : "")\\frac{\(abs(top))}{\(bottom)}"
    }

    static func + (a: Fraction, b: Fraction) -> Fraction? {
        let (x, o1) = a.top.multipliedReportingOverflow(by: b.bottom), (y, o2) = b.top.multipliedReportingOverflow(by: a.bottom)
        let (top, o3) = x.addingReportingOverflow(y), (bottom, o4) = a.bottom.multipliedReportingOverflow(by: b.bottom)
        return o1 || o2 || o3 || o4 ? nil : Fraction(top, bottom)
    }

    static func * (a: Fraction, b: Fraction) -> Fraction? {
        let (top, o1) = a.top.multipliedReportingOverflow(by: b.top), (bottom, o2) = a.bottom.multipliedReportingOverflow(by: b.bottom)
        return o1 || o2 ? nil : Fraction(top, bottom)
    }

    static prefix func - (a: Fraction) -> Fraction { Fraction(-a.top, a.bottom)! }
}

/// A polynomial with exact coefficients: the expanded and simplified form that corrections show.
struct Polynomial: Equatable, Sendable {
    /// Exponents by letter, without zeros.
    typealias Monomial = [String: Int]

    private(set) var terms: [Monomial: Fraction] = [:]

    init(_ constant: Fraction) { if constant != .zero { terms[[:]] = constant } }

    private init(terms: [Monomial: Fraction]) { self.terms = terms.filter { $0.value != .zero } }

    /// `nil` if the expression is not a polynomial.
    init?(_ expression: MathExpression) {
        switch expression {
        case .number(let value):
            guard let fraction = Fraction(near: value, largestDivisor: 1) ?? Fraction(near: value, largestDivisor: 1000) else { return nil }
            self.init(fraction)
        case .constant(let name), .variable(let name): self.init(terms: [[name: 1]: .one])
        case .negative(let a):
            guard let a = Polynomial(a) else { return nil }
            self.init(terms: a.terms.mapValues { -$0 })
        case .sum(let all):
            var result = Polynomial(.zero)
            for part in all {
                guard let next = Polynomial(part), let sum = result + next else { return nil }
                result = sum
            }
            self = result
        case .product(let all):
            var result = Polynomial(.one)
            for part in all {
                guard let next = Polynomial(part), let product = result * next else { return nil }
                result = product
            }
            self = result
        case .power(let base, let exponent):
            guard let base = Polynomial(base), let n = Polynomial(exponent)?.constant, n.bottom == 1, (0...10).contains(n.top) else { return nil }
            var result = Polynomial(.one)
            for _ in 0..<n.top {
                guard let product = result * base else { return nil }
                result = product
            }
            self = result
        case .quotient(let a, let b):
            guard let a = Polynomial(a), let b = Polynomial(b), let result = a.divided(by: b) else { return nil }
            self = result
        case .derivative(let a, let name):
            guard let result = Polynomial(a)?.derivative(by: name) else { return nil }
            self = result
        case .plusMinus, .function, .apply, .integral: return nil
        }
    }

    /// The value if there are no letters.
    var constant: Fraction? { terms.isEmpty ? .zero : terms.count == 1 ? terms[[:]] : nil }
    var degree: Int { terms.keys.map { $0.values.reduce(0, +) }.max() ?? 0 }
    var letters: Set<String> { terms.keys.reduce(into: []) { $0.formUnion($1.keys) } }

    static func + (a: Polynomial, b: Polynomial) -> Polynomial? {
        var terms = a.terms
        for (key, value) in b.terms {
            guard let sum = (terms[key] ?? .zero) + value else { return nil }
            terms[key] = sum
        }
        return Polynomial(terms: terms)
    }

    static func * (a: Polynomial, b: Polynomial) -> Polynomial? {
        guard a.terms.count * b.terms.count <= 400 else { return nil }
        var terms: [Monomial: Fraction] = [:]
        for (x, p) in a.terms {
            for (y, q) in b.terms {
                let key = x.merging(y, uniquingKeysWith: +)
                guard let product = p * q, let sum = (terms[key] ?? .zero) + product else { return nil }
                terms[key] = sum
            }
        }
        return Polynomial(terms: terms)
    }

    /// `nil` if a remainder is left.
    func divided(by b: Polynomial) -> Polynomial? {
        if let number = b.constant {
            guard let inverse = Fraction(number.bottom, number.top) else { return nil }
            return self * Polynomial(inverse)
        }
        let names = letters.union(b.letters)
        guard names.count == 1, let x = names.first, let lead = b.terms.max(by: { ($0.key[x] ?? 0) < ($1.key[x] ?? 0) }),
              let inverse = Fraction(lead.value.bottom, lead.value.top) else { return nil }
        var rest = self, result = Polynomial(.zero)
        while !rest.terms.isEmpty {
            let top = rest.terms.max { ($0.key[x] ?? 0) < ($1.key[x] ?? 0) }!
            let power = (top.key[x] ?? 0) - (lead.key[x] ?? 0)
            guard power >= 0, let factor = top.value * inverse else { return nil }
            let step = Polynomial(terms: [power == 0 ? [:] : [x: power]: factor])
            guard let sum = result + step, let product = step * b, let left = rest + product.negated else { return nil }
            (result, rest) = (sum, left)
        }
        return result
    }

    var negated: Polynomial { Polynomial(terms: terms.mapValues { -$0 }) }

    func derivative(by name: String) -> Polynomial? {
        var result: [Monomial: Fraction] = [:]
        for (key, value) in terms {
            guard let n = key[name] else { continue }
            var lower = key
            lower[name] = n == 1 ? nil : n - 1
            guard let product = value * Fraction(n) else { return nil }
            result[lower] = product
        }
        return Polynomial(terms: result)
    }

    // MARK: Text

    /// Terms from the highest power down.
    var ordered: [(monomial: Monomial, coefficient: Fraction)] {
        terms.map { ($0.key, $0.value) }.sorted { a, b in
            let (m, n) = (a.0.values.reduce(0, +), b.0.values.reduce(0, +))
            if m != n { return m > n }
            let names = Set(a.0.keys).union(b.0.keys).sorted()
            for name in names where a.0[name] ?? 0 != b.0[name] ?? 0 { return a.0[name] ?? 0 > b.0[name] ?? 0 }
            return false
        }
    }

    var latex: String {
        guard !terms.isEmpty else { return "0" }
        var text = ""
        for (monomial, coefficient) in ordered {
            if !text.isEmpty { text += coefficient.isNegative ? "-" : "+" } else if coefficient.isNegative { text += "-" }
            text += Self.latex(monomial, coefficient.magnitude)
        }
        return text
    }

    static func latex(_ monomial: Monomial, _ coefficient: Fraction) -> String {
        let letters = monomial.sorted { a, b in (a.key.hasPrefix("\\pi") ? 0 : 1, a.key) < (b.key.hasPrefix("\\pi") ? 0 : 1, b.key) }
            .map { name, power in (name.hasPrefix("\\") ? name + " " : name) + (power == 1 ? "" : "^{\(power)}") }.joined()
        if letters.isEmpty { return coefficient.latex }
        if coefficient == .one { return letters }
        if coefficient == -Fraction.one { return "-" + letters }
        return coefficient.latex + letters
    }
}
