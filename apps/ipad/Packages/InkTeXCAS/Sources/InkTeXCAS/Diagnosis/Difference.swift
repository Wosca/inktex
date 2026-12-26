import Foundation

/// Says what differs between two expressions when no known slip explains it.
struct Difference {
    let algebra: Algebra

    private func written(_ e: Expr) -> String { e.inline }

    /// What is wrong with `new`, which should be equal to `old`.
    func describe(_ old: Expr, _ new: Expr) -> Mistake? {
        if old.isComplex || new.isComplex { return nil }
        guard let a = algebra.form(old), let b = algebra.form(new) else { return values(old, new) }
        if old.variables.isEmpty, new.variables.isEmpty { return numbers(old, new, a, b) }
        // A product that should multiply out to the line above
        if new.factors.count > 1 && new.factors.contains(where: { $0.terms.count > 1 }) || { if case .power(let base, _) = new { return base.terms.count > 1 } else { return false } }(), a.isPolynomial, b.isPolynomial, a.top.terms.count > 1 {
            return factoring(a, b, new)
        }
        // The same denominator, or none
        guard let ratio = try? algebra.subtract(a, b), !ratio.isZero else { return nil }
        if a.bottom == b.bottom, let mistake = coefficients(a.top, b.top, isFraction: !a.isPolynomial) { return mistake }
        return values(old, new)
    }

    private func factoring(_ a: Fraction, _ b: Fraction, _ new: Expr) -> Mistake {
        let right = algebra.expr(a), written = algebra.expr(b)
        // (x-1)(x-6): the numbers have the right product and the wrong sum.
        if case .product(let all) = new, all.count == 2, let x = right.mainVariable {
            let atom = algebra.atom(.variable(x)), c = a.top.coefficients(in: atom), d = b.top.coefficients(in: atom)
            if c.count == 3, d.count == 3, c[2].isOne, d[2].isOne, let c0 = c[0].constant, let c1 = c[1].constant, let d0 = d[0].constant, let d1 = d[1].constant {
                func n(_ value: Rational) -> String { "$\(algebra.number(value).latex)$" }
                if c0 == d0 { return Mistake(.factoring, "The two numbers multiply to \(n(c0)), but they have to add up to \(n(c1)), not \(n(d1)).", weight: 3) }
                if c1 == d1 { return Mistake(.factoring, "The two numbers add up to \(n(c1)), but they have to multiply to \(n(c0)), not \(n(d0)).", weight: 3) }
            }
        }
        return Mistake(.factoring, new.size(limit: 40) < 40 && written.size(limit: 40) < 40 ? "Multiply out to check: \(new.inline) is \(written.inline)." : "Multiply out to check: this does not give back the line above.", weight: 1)
    }

    /// Compares two polynomials term by term.
    private func coefficients(_ a: Poly, _ b: Poly, isFraction: Bool) -> Mistake? {
        let gap = a - b
        guard gap.terms.count <= 1 || a == -b else { return nil }
        if a == -b, !a.isZero { return Mistake(.wrongSign, "Every sign is turned around here. Check the minus signs.", weight: 2) }
        guard let monomial = gap.terms.keys.first else { return nil }
        let right = a.terms[monomial] ?? .zero, wrong = b.terms[monomial] ?? .zero
        func term(_ value: Rational) -> Expr { algebra.expr(Poly(monomial, value)) }
        let place = isFraction ? " in the numerator" : ""
        if wrong.isZero { return Mistake(.missingTerm, "The term \(term(right).inline)\(place) is missing.", weight: 2) }
        if right.isZero { return Mistake(.extraTerm, "The term \(term(wrong).inline)\(place) should not be there.", weight: 2) }
        if right == -wrong { return Mistake(.wrongSign, "Check the sign of \(term(right.magnitude).inline)\(place).", weight: 2) }
        if monomial.isOne { return Mistake(.coefficient, "The number \(term(wrong).inline)\(place) should be \(term(right).inline).", weight: 2) }
        return Mistake(.coefficient, "The term \(term(wrong).inline)\(place) should be \(term(right).inline).", weight: 2)
    }

    private func numbers(_ old: Expr, _ new: Expr, _ a: Fraction, _ b: Fraction) -> Mistake? {
        var env = Env()
        let p = old.lanes(&env).v[0], q = new.lanes(&env).v[0]
        guard p.isFinite, q.isFinite else { return nil }
        if abs(p + q) < 1e-9 * abs(p) { return Mistake(.wrongSign, "Check the sign: the value is \(p < 0 ? "negative" : "positive").", weight: 2) }
        if new.hasDecimals {
            let places = max(2, new.decimalPlaces)
            return Mistake(.rounding, "Check the value: \(old.inline) is about $\(Self.text(p, places))$.", weight: 1)
        }
        if let right = a.constant, right.isInteger || right.bottom < 10_000 { return Mistake(.arithmetic, "Check this calculation. The value is \(algebra.number(right).inline).", weight: 1) }
        return Mistake(.arithmetic, "Check this calculation: \(Self.about(old, p)) and \(Self.about(new, q)).", weight: 1)
    }

    /// An example that shows the difference.
    private func values(_ old: Expr, _ new: Expr) -> Mistake? {
        let names = old.variables.union(new.variables).sorted()
        guard !names.isEmpty, names.count <= 3, !old.contains(where: { if case .apply = $0 { return true } else { return false } }) else { return nil }
        for value in [2.0, 3, 1, 0, 4, 5, 0.5, -1] {
            var env = Env()
            for (i, name) in names.enumerated() { env.push(name, Lanes(value + Double(i))) }
            let p = old.lanes(&env), q = new.lanes(&env)
            guard p.v[0].isFinite, q.v[0].isFinite, abs(p.v[0]) < 1e5, abs(q.v[0]) < 1e5, abs(p.v[0] - q.v[0]) > 1e-3 * max(1, abs(p.v[0])) else { continue }
            let at = names.enumerated().map { "$\($1)=\(Self.text(value + Double($0)))$" }.joined(separator: " and ")
            return Mistake(.notEqual, "Not equal. Try \(at): the value before is $\(Self.text(p.v[0]))$, and here it is $\(Self.text(q.v[0]))$.", weight: 0)
        }
        return nil
    }

    /// `\log 5+\log 4 is about 1.301`, but just `2`
    private static func about(_ e: Expr, _ value: Double) -> String { e.rational != nil ? "the result here is \(e.inline)" : "\(e.inline) is about $\(text(value))$" }

    static func text(_ value: Double, _ places: Int = 3) -> String {
        if value == value.rounded(), abs(value) < 1e12 { return String(Int(value)) }
        var text = String(format: "%.\(places)f", value)
        while text.hasSuffix("0") { text.removeLast() }
        if text.hasSuffix(".") { text.removeLast() }
        return text == "-0" ? "0" : text
    }
}

extension Expr {
    /// The most digits behind a point.
    var decimalPlaces: Int {
        if case .decimal(_, let places) = self { return places }
        return children.map(\.decimalPlaces).max() ?? 0
    }
}
