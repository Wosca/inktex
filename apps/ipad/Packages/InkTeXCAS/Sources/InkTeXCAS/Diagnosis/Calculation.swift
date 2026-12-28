import Foundation

/// Names what came out wrong when a calculation follows no known wrong rule: `Check $14-3$: it is $11$, not $12$.`
///
/// Only values that can be read on the student's line are called wrong.
struct Calculation {
    let algebra: Algebra
    let budget: Budget

    func explain(_ old: Expr, _ new: Expr) -> Mistake? {
        if old.hasUnknownFunction || new.hasUnknownFunction { return nil }
        return old.variables.isEmpty && new.variables.isEmpty ? numbers(old, new) : terms(old, new)
    }

    // MARK: Numbers

    private func numbers(_ old: Expr, _ new: Expr) -> Mistake? {
        var env = Env()
        let p = old.lanes(&env).v[0], q = new.lanes(&env).v[0]
        guard p.isFinite, q.isFinite, p != q || old.fractionValue != nil else { return nil }
        if let mistake = conversion(old, new, p, q) { return mistake }
        if let mistake = factors(old, new) ?? shareOf(old, new, q) { return mistake }
        // 2\pi is as short as it gets.
        if old.isExactProduct, !new.hasDecimals, new.rational == nil { return nil }
        guard old.unsigned.1.steps > 0 || new.isStandardForm || new.unsigned.1.percentage != nil else { return nil }
        var right = algebra.shown(old, like: new)
        // That 10^{10}+7 is about 10^{10} says nothing against 10^{10}+8.
        if let a = old.fractionValue, let b = new.fractionValue, a.isInteger, b.isInteger, abs((a - b).double) < 1e-3 * abs(a.double), abs(a.double) < 1e30 { right = (Expr(a), true) }
        // \frac{100}{7} is no answer to what \frac{100}{7} is.
        if let exact = right, exact.isExact, exact.expr == old || exact.expr.latex == old.latex { right = Style.rounded(p, digits: max(3, new.significantDigits), isStandardForm: false).map { ($0, $0.rational?.double == p) } }
        // Nor is \frac{157}{2\pi}, if a number stands there.
        if let exact = right, exact.isExact, new.rational != nil, exact.expr.dividesByPi { right = Style.rounded(p, digits: max(4, new.significantDigits), isStandardForm: false).map { ($0, false) } ?? right }
        // \log 100 for \log 25+\log 4 is no answer to a plain number.
        if let exact = right, exact.expr.hasLogarithm, new.rational != nil { right = p == p.rounded() || abs(p - p.rounded()) < 1e-12 ? (Expr(Int(clamped: p.rounded())), true) : Style.rounded(p, digits: 4, isStandardForm: false).map { ($0, false) } ?? right }
        // \frac{10}{\pi^{2}} is none either.
        if let exact = right, exact.isExact, new.rational != nil, exact.expr.contains(where: { if case .quotient(_, let below) = $0 { return below.contains { $0 == .pi || $0 == .constant(.e) } } else { return false } }) { right = Style.rounded(p, digits: 4, isStandardForm: false).map { ($0, false) } ?? right }
        // \pm 3 and \pm 9: nothing to work out
        if old.hasPlusMinus, new.hasPlusMinus, old.withSign(1).rational != nil { return Mistake(.arithmetic, "The line above has \(old.inline), not \(new.inline).", weight: 3) }
        if let mistake = mixed(old, new) ?? fractions(old, new) { return mistake }
        let isShort = old.size(limit: 24) < 20
        let result = right.map { "it is \($0.isExact ? "" : "about ")\($0.expr.inline)" }
        // -\log 0.0025 = -2.6
        let isTurned = p * q < 0 && WrittenNumber(new).map { [.exact, .rounded].contains(Rounding.fit(.init(value: -p, hasDecimals: true), $0)) } == true
        if p != 0, abs(p + q) < 1e-9 * abs(p) || isTurned { return Mistake(.wrongSign, sign(old, p, isShort ? result : nil), weight: 2) }
        if let mistake = signOfTerm(old, p, q) ?? power(old, new, p, q) { return mistake }
        if let mistake = rootFirst(old) ?? exponent(old, new) ?? lostExponent(old, new) { return mistake }
        guard let result, let right, right.expr.latex != new.latex else { return Mistake(.arithmetic, "Check this calculation again.", weight: 1) }
        let wrong = new.size(limit: 12) < 10 ? ", not \(new.inline)" : "", name = isShort ? old.inline : "this calculation"
        if case .integral = old.unsigned.1 { return Mistake(.integral, "Work out \(name) again: \(result)\(wrong).", weight: 1) }
        let isClose = !right.isExact && abs(p - q) < 0.05 * abs(p)
        return Mistake(isClose ? .rounding : .arithmetic, "Check \(name): \(result)\(wrong).", weight: isShort && old.isSingleStep ? 3 : 1)
    }

    /// Nothing is worked out in `-(-5) = -5` and `0.05 = \frac{5}{10}`, but it can be written in one way only.
    private func conversion(_ old: Expr, _ new: Expr, _ p: Double, _ q: Double) -> Mistake? {
        if case .negative(let a) = old, a.unsigned.isNegative, a.unsigned.1.rational != nil, p == -q { return Mistake(.wrongSign, "Minus a negative number is plus: \(old.inline) is \(a.unsigned.1.inline).", weight: 4) }
        guard case .decimal(let value, let places) = old.unsigned.1, places > 0, let written = new.rational else { return nil }
        var numerator: Expr?
        switch new.unsigned.1 {
        case .quotient(let top, let bottom) where top.int != nil && (bottom.int ?? 0) > 1: numerator = top
        case .list(.mixed, _): break
        default: return nil
        }
        // 0.67 and 0.66 are both meant as \frac{2}{3}.
        guard abs(p - q) > (abs(q) > abs(p) ? 0.999 : 0.501) * pow(10, -Double(places)) else { return nil }
        let unit = Rational(10).raised(to: places)
        if let unit, let top = numerator, let above = top.int, places < 7, value * unit == Rational(above), !old.unsigned.isNegative { return Mistake(.arithmetic, "\(old.inline) has \(places) decimal place\(places == 1 ? "" : "s"), so it is \(Expr.quotient(top, Expr(unit)).inline).", weight: 4) }
        guard let digits = written.decimalPlaces, digits < 7 else { return Mistake(.arithmetic, "Divide to check: \(new.inline) is about $\(Difference.text(q, places + 1))$, not \(old.inline).", weight: 3) }
        return Mistake(.arithmetic, "Divide to check: \(new.inline) is \(Expr.decimal(written, places: digits).inline), not \(old.inline).", weight: 3)
    }

    /// `60 = 2^{2}\cdot 3\cdot 7`: a number is written as a product.
    private func factors(_ old: Expr, _ new: Expr) -> Mistake? {
        func isWhole(_ e: Expr) -> Bool { if case .power(let a, let n) = e { return a.int != nil && (n.int ?? 0) > 1 } else { return (e.int ?? 0) > 1 } }
        guard old.int != nil, !new.isStandardForm, new.int == nil, new.factors.allSatisfy(isWhole), let value = new.fractionValue, !Expr(value).hasLongNumber else { return nil }
        return Mistake(.arithmetic, "\(new.factors.count > 1 ? "Multiply to check" : "Check the power"): \(new.inline) is \(Expr(value).inline), not \(old.inline).", weight: 4)
    }

    /// `2\frac{3}{4} = \frac{9}{4}` and `\frac{17}{5} = 3\frac{1}{5}`
    private func mixed(_ old: Expr, _ new: Expr) -> Mistake? {
        func parts(_ e: Expr) -> (whole: Rational, top: Rational, bottom: Rational)? {
            guard case .list(.mixed, let all) = e, let whole = all[0].rational, let rest = all[1].rational else { return nil }
            return (whole, Rational(rest.top), Rational(rest.bottom))
        }
        func text(_ value: Rational) -> String { Expr(value).latex }
        if let (whole, top, bottom) = parts(old.unsigned.1), let written = new.rational, written.bottom == bottom.top || written.isInteger || { if case .quotient(_, let below) = new.unsigned.1 { return below.rational == bottom } else { return false } }() {
            return Mistake(.arithmetic, "\(old.unsigned.1.inline) is $\(text(whole))\\cdot \(text(bottom))+\(text(top))=\(text(whole * bottom + top))$ over $\(text(bottom))$.", weight: 4)
        }
        guard let (whole, top, bottom) = parts(new.unsigned.1), let value = old.unsigned.1.rational, !value.isInteger, case .quotient(let above, let below) = old.unsigned.1, let a = above.rational, let b = below.rational, bottom == b else { return nil }
        let count = Rational(value.floor), rest = a - count * b
        let start = "\(above.inline) divided by \(below.inline) is $\(text(count))$ with the remainder $\(text(rest))$, so the "
        if whole != count { return Mistake(.arithmetic, start + "whole number is $\(text(count))$, not $\(text(whole))$.", weight: 4) }
        return top == rest ? nil : Mistake(.arithmetic, start + "fraction is $\\frac{\(text(rest))}{\(text(b))}$.", weight: 4)
    }

    /// `\frac{2}{3} = \frac{5}{7}`: nothing was multiplied or divided, so only a comparison helps.
    private func fractions(_ old: Expr, _ new: Expr) -> Mistake? {
        guard case .quotient(let a, let b) = old, case .quotient(let c, let d) = new, let a = a.int, let b = b.int, let c = c.int, let d = d.int, b != d, c != d, [a, b, c, d].allSatisfy({ (1...999).contains($0) }) else { return nil }
        return Mistake(.arithmetic, "\(old.inline) and \(new.inline) are not equal: $\(a)\\cdot \(d)=\(a * d)$, but $\(c)\\cdot \(b)=\(c * b)$.", weight: 3)
    }

    /// `16^{\frac{3}{4}} = 4`: the root first, then the power.
    private func rootFirst(_ old: Expr) -> Mistake? {
        guard case .power(let a, let n) = old, let value = a.rational, let n = n.rational, !n.isInteger, !n.isNegative, let q = n.bottom.int, let p = n.top.int, let base = value.root(q), let result = base.raised(to: p) else { return nil }
        let root = Expr.root(a, index: Expr(q)), start = "The denominator of the exponent is a root: \(root.inline) is \(Expr(base).inline)"
        return Mistake(.fractionalExponent, start + (p == 1 ? "." : ", and \(Expr.power(Expr(base), Expr(p)).inline) is \(Expr(result).inline)."), weight: 4)
    }

    /// `(8-2)^{2} = 6`
    private func lostExponent(_ old: Expr, _ new: Expr) -> Mistake? {
        guard case .power(let a, let n) = old.unsigned.1, a.steps > 0, n.int ?? 0 > 1, let base = algebra.form(a)?.constant, base == algebra.form(new.unsigned.1)?.constant, let value = algebra.form(.power(a, n))?.constant else { return nil }
        return Mistake(.arithmetic, "The exponent got lost: \(Expr.power(a, n).inline) is $\(Expr.power(Expr(base), n).latex)=\(Expr(value).latex)$, not \(Expr(base).inline).", weight: 4)
    }

    /// `2^{5} = 2^{4}`
    private func exponent(_ old: Expr, _ new: Expr) -> Mistake? {
        guard case .power(let b, let n) = old.unsigned.1, case .power(let a, let m) = new.unsigned.1, a == b || a.rational != nil && algebra.form(a) == algebra.form(b), n.rational != nil, m.rational != nil, n != m else { return nil }
        return Mistake(.arithmetic, "Check the exponent of \(a.inline): it is \(n.inline), not \(m.inline).", weight: 3)
    }

    /// The size is right and the sign is not.
    private func sign(_ old: Expr, _ value: Double, _ result: String?) -> String {
        let factors = old.signedFactors, count = factors.filter { $0 }.count
        guard let result else { return "Check the sign: the value is \(value < 0 ? "negative" : "positive")." }
        if factors.count > 1, count > 0 {
            let isDivision = { if case .quotient = old.unsigned.1 { return true } else { return false } }()
            if count == 2, factors.count == 2 { return "Check the sign of \(old.inline): minus \(isDivision ? "divided by" : "times") minus is plus." }
        }
        return "Check the sign of \(old.inline): \(result)."
    }

    /// `5+4\cdot(-3) = 17`: one of the products got the wrong sign.
    private func signOfTerm(_ old: Expr, _ p: Double, _ q: Double) -> Mistake? {
        guard case .sum(let terms) = old, terms.count < 8 else { return nil }
        var env = Env()
        // The minus in front of -6\cdot(-2) belongs to the 6, but not the one in 5-4\cdot(-3).
        let wrong = terms.enumerated().compactMap { i, term -> Expr? in
            let shown = i == 0 ? term : term.unsigned.1, factors = shown.signedFactors
            return factors.count > 1 && factors.contains(true) && abs(p - q - 2 * term.lanes(&env).v[0]) < 1e-9 * max(1, abs(p)) ? shown : nil
        }
        guard wrong.count == 1, case let term = wrong[0], term.size(limit: 24) < 20, let right = algebra.shown(term), right.isExact else { return nil }
        let value = term.lanes(&env).v[0]
        return Mistake(.wrongSign, sign(term, value, "it is \(right.expr.inline)"), weight: 5)
    }

    /// The digits are right, but the point is in the wrong place.
    private func power(_ old: Expr, _ new: Expr, _ p: Double, _ q: Double) -> Mistake? {
        guard p != 0, q / p > 0 else { return nil }
        let shift = log10(q / p), n = Int(clamped: shift.rounded())
        guard n != 0, abs(shift - Double(n)) < 0.002, !old.isPowerOfTen else { return nil }
        // 5\% = 0.5 and 0.3 = 3\%
        if (new.unsigned.1.percentage == nil) != (old.unsigned.1.percentage == nil) { return Mistake(.arithmetic, "Per cent means hundredths, so the point moves by two places.", weight: 4) }
        // 0.0023 = 2.3\cdot 10^{-2}
        if WrittenNumber(old) != nil {
            guard new.isStandardForm, let value = algebra.form(new)?.constant, let places = value.decimalPlaces, places < 9 else { return nil }
            let plain = value.isInteger ? Expr(value) : .decimal(value, places: places)
            return plain.hasLongNumber ? Mistake(.arithmetic, "Count again how many places the point moves.", weight: 3) : Mistake(.arithmetic, "Count how many places the point moves: \(new.inline) is \(plain.inline).", weight: 4)
        }
        if old.hasPowerOfTen {
            var rules: [(String, String)] = []
            if old.contains(where: { if case .product(let all) = $0 { return all.filter(\.hasPowerOfTen).count > 1 } else { return false } }) { rules.append(("add", "when you multiply")) }
            if old.contains(where: { if case .quotient(_, let b) = $0 { return b.hasPowerOfTen } else { return false } }) { rules.append(("subtract", "when you divide")) }
            if old.contains(where: { if case .power(let a, _) = $0 { return a.hasPowerOfTen } else { return false } }) { rules.append(("multiply", "for a power")) }
            if old.contains(where: { if case .root(let a, .number(2)) = $0 { return a.hasPowerOfTen } else { return false } }) { rules.append(("halve", "for a square root")) }
            let text = rules.enumerated().map { i, rule in "\(rule.0) \(i == 0 ? "the exponents" : "them") \(rule.1)" }.joined(separator: ", ")
            return Mistake(.arithmetic, "The digits are right, but the power of ten is not." + (text.isEmpty ? "" : " Remember: \(text)."), weight: 4)
        }
        // \frac{1}{100000} = 10^{-6}
        if new.contains(where: \.isPowerOfTen) { return Mistake(.arithmetic, "The digits are right, but the power of ten is not. Count the places again.", weight: 4) }
        guard old.hasDecimals || new.hasDecimals || old.contains(where: { $0.percentage != nil }) else { return nil }
        return Mistake(.arithmetic, "The digits are right, but the decimal point is in the wrong place. Check the size of \(old.size(limit: 24) < 20 ? old.inline : "the result").", weight: 3)
    }

    // MARK: Terms with letters

    /// The terms with one power of the letters do not add up: `3x+5x = 9x`.
    private func terms(_ old: Expr, _ new: Expr) -> Mistake? {
        guard let p = algebra.form(old), let q = algebra.form(new), p.isPolynomial, q.isPolynomial else { return nil }
        let gap = p.top - q.top
        guard gap.terms.count == 1, let monomial = gap.terms.keys.first else { return nil }
        func parts(_ e: Expr) -> [Expr]? {
            var result: [Expr] = []
            for term in e.openedTerms {
                guard let f = algebra.form(term), f.isPolynomial, f.top.terms.count <= 1 else { return nil }
                if f.top.terms.keys.first == monomial { result.append(term) }
            }
            return result
        }
        guard var sources = parts(old), var targets = parts(new) else { return nil }
        // 6-3\cdot 4 = 6-7: the 6 is right.
        while targets.count > 1, let i = targets.firstIndex(where: { target in sources.contains { algebra.form($0) == algebra.form(target) } }), let j = sources.firstIndex(where: { algebra.form($0) == algebra.form(targets[i]) }) {
            targets.remove(at: i)
            sources.remove(at: j)
        }
        guard !sources.isEmpty, targets.count == 1, let wrong = algebra.form(targets[0])?.top.terms[monomial] else { return nil }
        let right = algebra.form(.sum(sources))?.top.terms[monomial] ?? .zero
        func term(_ value: Rational) -> String { algebra.expr(Poly(monomial, value)).inline }
        let shown = old.terms.count == 1 && old.openedTerms.count == 1 && old.size(limit: 30) < 24 ? old : Expr.total(sources.count > 1 ? sources.map { term in term.hasLooseFactors || term.unsigned.1.factors.dropFirst().contains { $0.rational != nil } ? algebra.form(term).map(algebra.expr) ?? term : term } : sources)
        let one = sources[0].unsigned.1
        // \frac{360^{\circ}}{5}
        var isDivision = false
        if case .quotient(let above, let below) = one { isDivision = below.rational != nil && above.factors.contains { $0.rational != nil } }
        guard shown.unsigned.1.steps > 0, shown.size(limit: 30) < 24, sources.count > 1 || one.factors.count > 1 || isDivision, shown.latex != algebra.expr(Poly(monomial, right)).latex else { return nil }
        if sources.count == 1, right == -wrong { return Mistake(.wrongSign, "Check the sign: \(shown.inline) is \(term(right)).", weight: 3) }
        return Mistake(.arithmetic, "Check \(shown.inline): it is \(term(right)), not \(term(wrong)).", weight: 3)
    }
}

extension Expr {
    /// The terms with brackets multiplied out, each as a product that can be read off the line: `2\cdot x`, `2\cdot 3`.
    var openedTerms: [Expr] {
        var result: [Expr] = []
        func add(_ e: Expr, _ isNegative: Bool) {
            guard result.count < 30 else { return }
            let (isMinus, size) = e.unsigned, sign = isNegative != isMinus
            switch size {
            case .sum(let all): all.forEach { add($0, sign) }
            case .product(let all) where all.contains(where: { $0.unsigned.1.terms.count > 1 }):
                var products: [[Expr]] = [[]]
                for factor in all {
                    let (isMinus, inner) = factor.unsigned
                    let choices = inner.terms.map { isMinus ? $0.negated : $0 }
                    products = products.flatMap { start in choices.map { start + [$0] } }
                    guard products.count <= 16 else { break }
                }
                for product in products { result.append(sign ? .negative(.product(product)) : .product(product)) }
            default: result.append(sign ? .negative(size) : size)
            }
        }
        add(self, false)
        // The product of plain signs reads better as one: -\left(2\cdot\left(-3\right)\right) as +2\cdot 3
        return result.map { term in
            let (isMinus, size) = term.unsigned
            guard case .product(let all) = size else { return term }
            let minuses = all.filter { $0.unsigned.isNegative }.count
            guard minuses > 0 else { return term }
            let plain = Expr.product(all.map(\.unsigned.1))
            return isMinus != (minuses % 2 == 1) ? .negative(plain) : plain
        }
    }

    /// `2\pi`, `3e`
    fileprivate var isExactProduct: Bool { if case .product(let all) = unsigned.1 { return all.count == 2 && all[0].int != nil && { if case .constant = all[1] { return true } else { return false } }() } else { return false } }

    /// `2.3\cdot 10^{-3}` or `10^{5}`
    var isStandardForm: Bool {
        switch unsigned.1 {
        case .product(let all): return all.count == 2 && all[0].rational != nil && all[1].isPowerOfTen
        default: return unsigned.1.isPowerOfTen
        }
    }

    /// `10^{3}` somewhere, but not the hundred of a percent sign.
    fileprivate var hasPowerOfTen: Bool { isPowerOfTen || percentage == nil && children.contains(where: \.hasPowerOfTen) }

    var isPowerOfTen: Bool { if case .power(.number(10), let n) = self { return n.int != nil } else { return false } }

    /// One operation on plain numbers, or several of the same kind: `2+3-4`, `3\cdot 4`, `5^{2}`.
    fileprivate var isSingleStep: Bool {
        let size = unsigned.1
        switch size {
        case .sum(let all): return all.allSatisfy { $0.unsigned.1.isSingleValue }
        default: return size.children.allSatisfy { $0.unsigned.1.isSingleValue }
        }
    }

    private var isSingleValue: Bool {
        switch self {
        case .degrees(let a): return a.isSingleValue
        case .quotient(.number, .number): return true
        case .product(let all): return isStandardForm || all.count == 2 && all.allSatisfy { $0.children.isEmpty }
        default: return children.isEmpty || isPowerOfTen
        }
    }

    /// For a product or quotient, whether each factor is negative; the minus in front counts for the first.
    fileprivate var signedFactors: [Bool] {
        let isNegative: Bool, size: Expr
        if case .negative(let a) = self { (isNegative, size) = (true, a) } else { (isNegative, size) = (false, self) }
        var signs: [Bool]
        switch size {
        case .product(let all): signs = all.map(\.unsigned.isNegative)
        case .quotient(let a, let b): signs = [a.unsigned.isNegative, b.unsigned.isNegative]
        default: return []
        }
        if isNegative { signs[0].toggle() }
        return signs
    }
}
