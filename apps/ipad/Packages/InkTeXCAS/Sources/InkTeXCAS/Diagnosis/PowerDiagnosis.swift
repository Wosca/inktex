import Foundation

/// Exponents of one base that were put together in the wrong way: `a^{3}\cdot a^{-5} = a^{8}`, `e^{2x}\cdot e^{3x} = e^{6x}`.
struct PowerDiagnosis {
    let algebra: Algebra

    /// `x^{3}`, or the `x^{3\cdot 2}` in `(2x^{3})^{2}`, with the exponent as it stands.
    private struct Part {
        let base: Expr
        var exponent: Expr
        /// Whether the power of a product or of a power belongs to it.
        var isNested = false
        /// `x`, not `x^{1}`
        var isBare = false
        /// The `k` in `(5kt^{3})^{2}`
        var isInside = false
        /// `x^{\frac{2}{3}}` stands for `\sqrt[3]{x^{2}}`.
        var isRoot = false
    }

    /// The slip, and what a power with letters above should be.
    func explain(_ old: Expr, _ new: Expr) -> (mistake: Mistake, right: Expr?)? {
        guard old.terms.count == 1, new.terms.count == 1, old.variables == new.variables || algebra.form(old)?.constant != nil, new.size(limit: 30) < 24, old.size(limit: 40) < 36, !old.usesCalculus else { return nil }
        let (top, bottom) = Self.split(old.unsigned.1)
        var above: [Part] = [], below: [Part] = [], others: (top: [Expr], bottom: [Expr]) = ([], [])
        for factor in top.map(\.unsigned.1).flatMap(\.factors) { if let parts = parts(factor) { above += parts } else { others.top.append(factor) } }
        for factor in bottom.map(\.unsigned.1).flatMap(\.factors) { if let parts = parts(factor) { below += parts } else { others.bottom.append(factor) } }
        var tried = Set<Expr>()
        for x in (above + below).map(\.base) where tried.insert(x).inserted {
            let mine = above.filter { $0.base == x }, under = below.filter { $0.base == x }
            func rest(_ all: [Part]) -> [Expr] { all.filter { $0.base != x }.map { .raise($0.base, $0.exponent) } }
            // \frac{1}{(x^{3})^{2}} = \frac{1}{x^{5}}: said about the power as it stands below.
            let isBelow = mine.isEmpty
            guard let (rule, sum) = isBelow ? rule(under, []) : rule(mine, under), let right = algebra.form(sum), let exponent = exponent(of: x, in: new.unsigned.1) else { continue }
            let written = isBelow ? exponent.negated : exponent
            guard let value = algebra.form(written), value != right else { continue }
            // (3a)^{3} = 27a and (xy)^{-2} = x^{2}y^{-2} have rules of their own.
            if mine.first?.isInside == true, value == .one || value == -right { continue }
            let same = Expr.multiply([.divide(.times(others.top + rest(above)), .times(others.bottom + rest(below))), .raise(x, exponent)])
            // \sqrt[18]{x^{2}} exists for negative x as well.
            let verdict = Compare.values(same, new.unsigned.1)
            guard verdict == .equal || verdict == .equalInPart && (mine + under).contains(where: \.isRoot) else { continue }
            let shown = algebra.expr(right), isDone = shown.latex == sum.latex, isAlone = tried.count == 1 && above.count + below.count == mine.count + under.count && others.top.isEmpty && others.bottom.isEmpty
            let mistake = Mistake(.multipliedExponents, "\(rule)\(isDone ? "here that is" : "\(sum.inline) is") \(shown.inline), not \(algebra.expr(value).inline).", weight: 6)
            return (mistake, isAlone && !isBelow && !shown.variables.isEmpty && !old.unsigned.isNegative ? .power(x, shown) : nil)
        }
        return nil
    }

    /// Factors above and below, also of `\left(\frac{x^{2}}{y^{3}}\right)^{2}` and `\sqrt{16x^{4}}`.
    private static func split(_ e: Expr) -> ([Expr], [Expr]) {
        switch e {
        case .quotient(let a, let b): return (a.factors, b.factors)
        case .product(let all) where all.contains(where: \.isFractional):
            let parts = all.map { if case .quotient(let a, let b) = $0 { return (a.factors, b.factors) } else { return ([$0], []) } } as [([Expr], [Expr])]
            return (parts.flatMap(\.0), parts.flatMap(\.1))
        case .power(.quotient(let a, let b), let n): return (a.factors.map { .power($0, n) }, b.factors.map { .power($0, n) })
        case .root(let a, let n):
            let (top, bottom) = split(a)
            return bottom.isEmpty && top.count < 2 ? ([e], []) : (top.map { .root($0, index: n) }, bottom.map { .root($0, index: n) })
        default: return (e.factors, [])
        }
    }

    /// The rule for the powers of the same base, and the calculation of the exponent.
    private func rule(_ mine: [Part], _ under: [Part]) -> (String, Expr)? {
        let first = mine[0], all = mine + under
        guard all.count > 1 else {
            if first.isInside { return ("Every factor in the brackets gets the exponent outside, also \(first.base.inline): ", first.exponent) }
            // Nothing is left to work out in x^{3} and e^{2x}.
            guard first.isNested || algebra.form(first.exponent).map({ algebra.expr($0).steps < first.exponent.steps }) == true else { return nil }
            if first.isRoot {
                let isNested = { if case .product = first.exponent { return true } else { return false } }()
                return (isNested ? "Write roots as powers of \(first.base.inline) and multiply the exponents: " : "Taking a root divides the exponent: ", first.exponent)
            }
            return (first.isNested ? "A power of a power multiplies the exponents: " : "Check the exponent of \(first.base.inline): ", first.exponent)
        }
        guard all.count < 6, all.contains(where: { !$0.exponent.isOne }) else { return nil }
        if all.contains(where: \.isRoot) { return ("Write roots as powers of \(first.base.inline)\(mine.count > 1 && under.isEmpty ? " and add" : under.count == 1 && mine.count == 1 ? " and subtract" : ", then add and subtract") the exponents: ", .sum(mine.map(\.exponent) + under.map { .negative($0.exponent) })) }
        let isMixed = mine.count > 1 && !under.isEmpty || under.count > 1, plain = all.contains(where: \.isBare) ? ", and \(first.base.inline) is \(Expr.power(first.base, .one).inline)" : ""
        let start = under.isEmpty ? "Multiplying powers of the same base adds the exponents" : isMixed ? "The exponents above are added, those below are subtracted" : "Dividing powers of the same base subtracts the exponents"
        return (start + plain + ": ", .sum(mine.map(\.exponent) + under.map { .negative($0.exponent) }))
    }

    private static func isBase(_ e: Expr) -> Bool {
        if case .sum = e { return true }
        if case .function(let name, _) = e { return name != .factorial && name != .abs }
        return e.name != nil || e == .e || e.rational.map { !$0.isZero && !$0.isOne } == true
    }

    /// The powers in a factor, or `nil` if it is something else.
    private func parts(_ e: Expr) -> [Part]? {
        if Self.isBase(e) { return [Part(base: e, exponent: .one, isBare: true)] }
        if case .root(let a, let n) = e, n.int != nil, let inner = parts(a), inner.count == 1, !inner[0].isNested, inner[0].base.rational == nil, inner[0].exponent.variables.isEmpty { return [Part(base: inner[0].base, exponent: inner[0].isRoot ? .product([inner[0].exponent, .quotient(.one, n)]) : .quotient(inner[0].exponent, n), isRoot: true)] }
        guard case .power(let a, let n) = e else { return nil }
        if Self.isBase(a) { return [Part(base: a, exponent: n)] }
        var result: [Part] = []
        for factor in a.unsigned.1.factors {
            guard let inner = parts(factor), inner.allSatisfy({ !$0.isNested || !$0.isRoot }) else { return nil }
            result += inner.map { $0.exponent.isOne ? Part(base: $0.base, exponent: n, isInside: $0.base.rational == nil && n.rational != nil && a.unsigned.1.factors.count > 1) : Part(base: $0.base, exponent: .product($0.isNested ? $0.exponent.factors + [n] : [$0.exponent, n]), isNested: true, isRoot: $0.isRoot) }
        }
        return result
    }

    /// `\sqrt[6]{x^{5}}` for `\sqrt[3]{x^{2}}\cdot\sqrt[6]{x}`
    func joined(_ e: Expr) -> (base: Expr, exponent: Rational)? {
        let isNested = { if case .root(.root, _) = e { return true } else if case .power(.root, _) = e { return true } else { return false } }()
        let (factors, bottom) = Self.split(e)
        guard bottom.isEmpty, factors.count > 1 || isNested, case let all = factors.compactMap(parts), all.count == factors.count, case let parts = all.joined(), parts.contains(where: \.isRoot), let base = parts.first?.base, base.rational == nil, parts.allSatisfy({ $0.base == base }), let n = algebra.form(.sum(parts.map(\.exponent)))?.constant else { return nil }
        return (base, n)
    }

    /// The exponent of `x` in `\frac{3}{x^{2}}` is `-2`. Nothing is wrong yet in `x^{5-2}`.
    private func exponent(of x: Expr, in e: Expr) -> Expr? {
        let (top, bottom) = Self.split(e)
        func values(_ all: [Expr]) -> [Part] { all.flatMap { parts($0) ?? [] }.filter { $0.base == x && !$0.isNested } }
        let above = values(top), below = values(bottom)
        guard above.count + below.count == 1, let found = above.first ?? below.first, found.isRoot || found.exponent.rational != nil || !found.exponent.variables.isEmpty else { return nil }
        return above.isEmpty ? found.exponent.negated : found.exponent
    }
}
