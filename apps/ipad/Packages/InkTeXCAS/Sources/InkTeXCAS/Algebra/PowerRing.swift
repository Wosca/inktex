import Foundation

/// Powers of a letter for which one equation is known: with `x^{2} = x+1` every power is a sum `ax+b`.
struct PowerRing {
    /// The coefficients of `1, x, x^{2}, …`
    typealias Element = [Rational]

    let name: String
    /// Letters for the identity matrix, which counts as 1.
    let units: Set<String>
    /// What the lowest power is that can be replaced, and by what. Empty as long as nothing is known.
    private(set) var tail: Element = []

    var degree: Int { tail.count }

    /// `nil` if the equation is no polynomial in `name`, or a linear one.
    init?(_ chain: Chain, _ name: String, units: Set<String>) {
        (self.name, self.units) = (name, units)
        guard chain.isEquation, chain.sides.count == 2, let a = value(chain.exprs[0]), let b = value(chain.exprs[1]) else { return nil }
        let p = Self.sum(a, b.map { -$0 })
        guard let n = p.lastIndex(where: { !$0.isZero }), n > 1, n < 7, let factor = Rational.one.divided(by: -p[n]) else { return nil }
        tail = p[..<n].map { $0 * factor }
    }

    /// The remainder of a calculation with `name`, `nil` if there is anything else in it.
    func value(_ e: Expr) -> Element? {
        switch e {
        case .number(let c), .decimal(let c, _): return reduced([c])
        case .variable(let letter): return letter == name ? reduced([.zero, .one]) : units.contains(letter) ? reduced([.one]) : nil
        case .negative(let a): return value(a)?.map { -$0 }
        case .sum(let all): return all.reduce(reduced([])) { sum, term in sum.flatMap { a in value(term).map { Self.sum(a, $0) } } }
        case .product(let all): return all.reduce(reduced([.one])) { result, factor in result.flatMap { a in value(factor).flatMap { product(a, $0) } } }
        case .quotient(let a, let b): return value(a).flatMap { a in value(b).flatMap(inverse).flatMap { product(a, $0) } }
        case .power(let a, let n):
            guard let n = n.int, abs(n) < 40, let base = value(a), let factor = n < 0 ? inverse(base) : base else { return nil }
            return (0..<abs(n)).reduce(reduced([.one])) { result, _ in result.flatMap { product($0, factor) } }
        default: return nil
        }
    }

    /// `2x+1`, or `2A+E`
    func expr(_ a: Element, unit: String?) -> Expr {
        return .total(a.indices.reversed().filter { !a[$0].isZero }.map { k in
            let part: Expr? = k == 0 ? unit.map { .variable($0) } : k == 1 ? .variable(name) : .power(.variable(name), Expr(k)), size = Expr(a[k].magnitude)
            let term = part.map { size.isOne ? $0 : size * $0 } ?? size
            return a[k].isNegative ? .negative(term) : term
        })
    }

    // MARK: Arithmetic

    private static func sum(_ a: Element, _ b: Element) -> Element {
        (0..<max(a.count, b.count)).map { (a.indices.contains($0) ? a[$0] : .zero) + (b.indices.contains($0) ? b[$0] : .zero) }
    }

    /// Without the powers that can be replaced; `nil` if a number gets out of hand.
    private func reduced(_ a: Element) -> Element? {
        guard degree > 0 else { return a.count < 12 ? a : nil }
        var a = a
        while a.count > degree {
            let top = a.removeLast(), start = a.count - degree
            guard !top.isZero else { continue }
            for k in 0..<degree { a[start + k] = a[start + k] + top * tail[k] }
        }
        return a + Array(repeating: .zero, count: degree - a.count)
    }

    private func product(_ a: Element, _ b: Element) -> Element? {
        guard !a.isEmpty, !b.isEmpty else { return reduced([]) }
        var result = Element(repeating: .zero, count: a.count + b.count - 1)
        for i in a.indices where !a[i].isZero { for j in b.indices { result[i + j] = result[i + j] + a[i] * b[j] } }
        return reduced(result)
    }

    private func inverse(_ a: Element) -> Element? {
        guard let c = Rational.one.divided(by: a.first ?? .zero), a.dropFirst().allSatisfy(\.isZero) else {
            // a·(c₀+c₁x+…) = 1 is a linear system for the coefficients.
            let columns = (0..<degree).compactMap { k in product(a, Element(repeating: .zero, count: k) + [.one]) }
            guard degree > 0, columns.count == degree else { return nil }
            let system = RowSpace((0..<degree).map { i in columns.map { $0[i] } + [i == 0 ? .one : .zero] })
            return system.rank == degree && !system.isContradiction ? system.rows.map { $0[degree] } : nil
        }
        return reduced([c])
    }
}
