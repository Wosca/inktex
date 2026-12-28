import Foundation

/// A formula and the numbers put into it, side by side: `\pi r^{3} = \pi\cdot 4^{2}`.
struct FormulaMatch {
    /// Values of the letters
    private var values: [Expr: Double] = [:]
    /// Numbers of the formula that stand there differently in the second expression.
    private(set) var clashes: [(formula: Expr, numbers: Expr, isExponent: Bool)] = []
    /// Terms with another sign
    private(set) var signs: [Expr] = []
    /// How much agrees
    private(set) var hits = 0
    private var isUnclear = false

    /// `nil` if the second is no copy of the first, or if nothing is wrong with it.
    static func clash(_ formula: Expr, _ numbers: Expr) -> Mistake? {
        guard !formula.variables.isEmpty || formula.hasUnknownFunction, numbers.variables.isEmpty, !numbers.hasUnknownFunction, numbers.steps > 0 else { return nil }
        var match = FormulaMatch()
        match.compare(formula, numbers, false)
        guard !match.isUnclear, match.hits > 0, match.clashes.count + match.signs.count == 1 else { return nil }
        if let term = match.signs.first { return Mistake(.wrongSign, "The formula and the numbers do not match: the sign in front of \(term.inline) is different.", weight: 5) }
        let clash = match.clashes[0], what = clash.isExponent ? "the exponent " : ""
        return Mistake(clash.isExponent ? .powerOfProduct : .substitution, "The formula and the numbers do not match: \(what)\(clash.formula.inline) in the formula is \(clash.numbers.inline) where the numbers are put in.", weight: 5)
    }

    /// The number that stands in for each letter. `nil` if the second is no copy of the first.
    static func values(_ formula: Expr, _ numbers: Expr) -> [String: Double]? {
        guard numbers.variables.isEmpty, !numbers.hasUnknownFunction, numbers.steps > 0 else { return nil }
        var match = FormulaMatch()
        match.compare(formula, numbers, false)
        guard !match.isUnclear, match.clashes.isEmpty, match.signs.isEmpty else { return nil }
        return Dictionary(uniqueKeysWithValues: match.values.compactMap { letter, value in letter.name.map { ($0, value) } })
    }

    private mutating func compare(_ a: Expr, _ b: Expr, _ isExponent: Bool) {
        if isUnclear { return }
        if a.variables.isEmpty, !a.hasUnknownFunction {
            let (x, y) = (a.number(), b.number())
            guard x.isFinite, y.isFinite else { isUnclear = true; return }
            // \pi and 3.14
            if abs(x - y) <= 0.006 * max(abs(x), abs(y)) { hits += 1; return }
            guard a.rational != nil, b.rational != nil else { return descend(a, b, isExponent) }
            clashes.append((a, b, isExponent))
            return
        }
        switch a {
        case .variable, .apply:
            let y = b.number()
            guard y.isFinite else { isUnclear = true; return }
            if let old = values[a] { if abs(old - y) > 0.006 * max(abs(old), abs(y)) { isUnclear = true } else { hits += 1 } } else { values[a] = y }
        case .power(let u, let n):
            guard case .power(let v, let m) = b else { isUnclear = true; return }
            compare(u, v, false)
            compare(n, m, true)
        case .sum(let all):
            guard case .sum(let other) = b, all.count == other.count else { isUnclear = true; return }
            for (p, q) in zip(all, other) {
                let (s, u) = p.unsigned, (t, v) = q.unsigned
                // x+3 = -2+3
                if s != t {
                    if u.name != nil || q.rational != nil { compare(p, q, false); continue }
                    // b^{2}-4ac = 4^{2}+4\cdot 5 for c = -5
                    if !u.variables.isEmpty { isUnclear = true; return }
                    signs.append(u)
                }
                compare(u, v, false)
            }
        case .negative(let u):
            guard case .negative(let v) = b else { isUnclear = true; return }
            compare(u, v, false)
        default: descend(a, b, isExponent)
        }
    }

    private mutating func descend(_ a: Expr, _ b: Expr, _ isExponent: Bool) {
        let (p, q) = (a.children, b.children)
        guard p.count == q.count, !p.isEmpty, a.with(q) == b else { isUnclear = true; return }
        for (u, v) in zip(p, q) { compare(u, v, isExponent) }
    }
}

extension Judge {
    /// `P(X=4) = \binom{5}{2}\cdot 0.3^{2}\cdot 0.7^{3}`: the number of successes in the name and in the formula
    func otherCount(_ latex: String, _ chain: Chain) -> Finding? {
        guard chain.relations.allSatisfy({ $0 == .equal || $0 == .approximately }), chain.exprs.count > 1, let match = latex.range(of: #"^\s*(\\event\{)?\s*[A-Z]\s*(\\left)?\(\s*[A-Z]\s*=\s*[0-9]+\s*(\\right)?\)\s*\}?\s*="#, options: .regularExpression),
              let k = Int(small: latex[match].split(separator: "=")[1].filter(\.isNumber)) else { return nil }
        let factors = chain.exprs[1].factors.flatMap { factor -> [Expr] in if case .quotient(let a, let b) = factor { return a.factors + b.factors } else { return [factor] } }
        func power(_ n: Int) -> Bool { factors.contains { if case .power(let p, let m) = $0, p.number() < 1, m.int == n { return true } else { return false } } }
        if factors.count == 3, case .binomial(let n, let j)? = factors.first, let n = n.int, let j = j.int, j != k, n - j != k, k <= n, power(j), power(n - j) {
            return .wrong(Mistake(.counting, "The name says $\(k)$, but the formula is the one for $\(j)$: check $\\binom{\(n)}{\(j)}$ and the exponents.", weight: 6))
        }
        if factors.count > 2, let j = factors.lazyCompactMap({ (e: Expr) -> Int? in if case .function(.factorial, let a) = e { return a.int } else { return nil } }).first, j != k, factors.contains(where: { if case .power(_, let m) = $0 { return m.int == j } else { return false } }), factors.contains(where: { if case .power(let e, _) = $0 { return e == .constant(.e) } else { return false } }) {
            return .wrong(Mistake(.counting, "The name says $\(k)$, but the formula is the one for $\(j)$.", weight: 6))
        }
        return nil
    }
}
