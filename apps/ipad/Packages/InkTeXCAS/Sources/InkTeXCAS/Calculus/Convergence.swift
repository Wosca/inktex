import Foundation

/// Whether an infinite sum has a value, as far as that is plain from its terms.
enum Convergence {
    /// `\sum_{k=0}^{\infty}2^{k}`: every term is the ratio times the one before.
    case geometric(ratio: Expr, value: Double)
    /// The terms do not go to 0. The sign is there if it is always the same.
    case termsStay(sign: Double?)
    /// `\sum_{k=1}^{\infty}\frac{1}{k}`
    case tooSlow(sign: Double)
    /// `\sum_{k=1}^{\infty}\frac{1}{k^{2}}`
    case hasValue

    init?(_ a: Expr, _ k: String, _ algebra: Algebra) {
        guard a.variables == [k], !a.usesCalculus, !a.isComplex, !a.hasOpenPart else { return nil }
        /// Eight terms in a row
        func terms(_ n: Double) -> [Double] {
            var env = Env()
            env.push(k, Lanes(v: Eight(repeating: n) + Eight(0, 1, 2, 3, 4, 5, 6, 7), e: .zero))
            let values = a.lanes(&env).v
            return (0..<8).map { values[$0] }
        }
        if let f = algebra.form(.divide(a.replacing(k, with: .variable(k) + .one), a)), case let ratio = algebra.expr(f), !ratio.depends(on: k) {
            let value = ratio.number()
            guard value.isFinite else { return nil }
            self = .geometric(ratio: ratio, value: value)
            return
        }
        let near = terms(1000), far = terms(1_000_000), all = near + far
        guard all.allSatisfy({ $0.isFinite && $0 != 0 }) else {
            let (first, second, third) = (terms(10), terms(20), terms(40))
            guard (first + second + third).allSatisfy(\.isFinite), third.allSatisfy({ abs($0) > 1 }), zip(first, second).allSatisfy({ abs($0) < abs($1) }), zip(second, third).allSatisfy({ abs($0) < abs($1) }) else { return nil }
            self = .termsStay(sign: third.allSatisfy { $0 > 0 } ? 1 : third.allSatisfy { $0 < 0 } ? -1 : nil)
            return
        }
        let sign: Double? = all.allSatisfy { $0 > 0 } ? 1 : all.allSatisfy { $0 < 0 } ? -1 : nil
        // The terms go like k^{-s}.
        let speeds = zip(near, far).map { log(abs($0 / $1)) / log(1000) }
        guard let low = speeds.min(), let high = speeds.max(), high - low < 0.05 else { return nil }
        if high < 0.02 { self = .termsStay(sign: sign); return }
        guard let sign else { return nil }
        if high < 0.95 { self = .tooSlow(sign: sign); return }
        // \frac{1}{k\ln k} is too close to tell by numbers.
        guard let f = algebra.form(a), f.top.atoms.union(f.bottom.atoms).allSatisfy({ algebra.atoms[$0] == .variable(k) }) else {
            if low > 1.2 { self = .hasValue; return }
            return nil
        }
        self = low > 1.5 ? .hasValue : .tooSlow(sign: sign)
    }
}

extension Identity {
    /// `\sum_{n=1}^{\infty}\frac{1}{n} = 1`: a sum without a value, or `= \infty` for one that has a value.
    func endless(_ old: Expr, _ new: Expr) -> Verdict? {
        // e^{x} = \sum_{n=0}^{\infty}\frac{x^{n}}{n}
        if let (_, a, k, from, _) = new.series(), from.int != nil, a.contains(where: { node in
            if case .quotient(_, let b) = node, b.variables == [k] { return algebra.form(b.replacing(k, with: from))?.isZero == true } else { return false }
        }) { return .different(Diagnosis(mistake: Mistake(.divisionByZero, "For $\(k)=\(from.latex)$ the term \(a.inline) divides by $0$.", weight: 6))) }
        if let found = changedTerms(old, new) { return .different(found) }
        guard new.variables.isEmpty, !new.hasLongSum, let (front, a, k, _, _) = old.series(to: .infinity), front.variables.isEmpty, let kind = Convergence(a, k, algebra) else { return nil }
        let factor = front.number()
        guard factor.isFinite, factor != 0 else { return nil }
        func infinite(_ sign: Double?) -> Verdict { sign.map { ($0 * factor > 0) == !new.unsigned.isNegative } == true ? .equal : .unknown }
        func wrong(_ hint: String, isOpen: Bool = true) -> Verdict { .different(Diagnosis(mistake: Mistake(.series, hint, weight: 6), isOpen: isOpen)) }
        switch kind {
        case .geometric(let ratio, let value) where abs(value) >= 1:
            if new.isInfinite { return infinite(value > 0 ? 1 : nil) }
            // \sum(-1)^{n} = \frac{1}{2} is meant in another sense.
            if value < 0, Compare.values(new, .divide(front * a.replacing(k, with: old.seriesStart ?? .zero), .one - ratio)).isEqual { return .unknown }
            return wrong("This geometric series has the ratio \(ratio.inline). It only has a value if the ratio lies between $-1$ and $1$.")
        case .geometric, .hasValue:
            return new.isInfinite ? wrong("The terms \(a.inline) get small fast enough, so this sum is a number.") : nil
        case .termsStay(let sign):
            if new.isInfinite { return infinite(sign) }
            if new.isRegularized { return .unknown }
            return wrong("The terms \(a.inline) do not go to $0$, so this sum has no value.")
        case .tooSlow(let sign):
            if new.isInfinite { return infinite(sign) }
            return wrong("The terms \(a.inline) go to $0$ too slowly: this sum grows without bound.")
        }
    }
}

extension Identity {
    /// `\sum_{k=1}^{\infty}(\frac{1}{k}+\frac{1}{k+1})` for `\sum_{k=1}^{\infty}\frac{1}{k(k+1)}`: the one has a value and the other has none.
    private func changedTerms(_ old: Expr, _ new: Expr) -> Diagnosis? {
        guard let (p, a, k, from, _) = old.series(to: .infinity), let (q, b, l, start, _) = new.series(to: .infinity), k == l, from == start, p.variables.isEmpty, q.variables.isEmpty, hasValue(a, k) == true, hasValue(b, k) == false else { return nil }
        let (f, g) = (p.isOne ? a : p * a, q.isOne ? b : q * b)
        if let (mistake, right) = takenApart(f, g, k) { return Diagnosis(mistake: mistake, right: .series(right, by: k, from: from, to: .infinity, isProduct: false)) }
        if let found = explain(f, g), found.mistake.weight >= 3 { return Diagnosis(mistake: found.mistake) }
        return Diagnosis(mistake: Mistake(.series, "The terms have changed: \(g.inline) is not equal to \(f.inline).", weight: 4))
    }

    /// `\sum_{k=1}^{n}(\frac{1}{k}-\frac{1}{k+2})` for `\sum_{k=1}^{n}\frac{1}{k(k+2)}`
    func termsApart(_ old: Expr, _ new: Expr) -> Diagnosis? {
        guard let (p, a, k, from, to) = old.series(), let (q, b, l, start, end) = new.series(), k == l, from == start, to == end, b.terms.count > 1, a.terms.count == 1, p.variables.isEmpty, q.variables.isEmpty else { return nil }
        let (f, g) = (p.isOne ? a : p * a, q.isOne ? b : q * b)
        guard algebra.form(f) != algebra.form(g), let (mistake, right) = takenApart(f, g, k) else { return nil }
        return Diagnosis(mistake: mistake, right: .series(right, by: k, from: from, to: to, isProduct: false))
    }

    private func hasValue(_ a: Expr, _ k: String) -> Bool? {
        switch Convergence(a, k, algebra) {
        case .geometric(_, let ratio): return abs(ratio) < 1
        case .termsStay, .tooSlow: return false
        case .hasValue: return true
        case nil: return nil
        }
    }
}

extension Expr {
    /// `\sum_{n=1}^{\infty}n = -\frac{1}{12}` is written by people who know what they do.
    fileprivate var isRegularized: Bool { self == .negative(.quotient(.one, .number(12))) }

    fileprivate var seriesStart: Expr? { factors.lazy.compactMap { if case .series(_, _, let from, _, false) = $0 { return from } else { return nil } }.first }

    /// The parts of `3\sum_{k=1}^{n}a`. With `to`, only for that upper bound.
    func series(to bound: Expr? = nil) -> (front: Expr, term: Expr, index: String, from: Expr, to: Expr)? {
        let (isNegative, whole) = unsigned
        var rest = whole.factors
        guard let i = rest.firstIndex(where: { if case .series(_, _, _, let to, false) = $0 { return bound == nil || to == bound } else { return false } }), case .series(let a, let k, let from, let to, _) = rest[i] else { return nil }
        rest.remove(at: i)
        let front = Expr.multiply(rest)
        guard !front.contains(where: { if case .series = $0 { return true } else { return false } }) else { return nil }
        return (isNegative ? front.negated : front, a, k, from, to)
    }
}
