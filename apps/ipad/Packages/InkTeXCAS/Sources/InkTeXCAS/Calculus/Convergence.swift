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
    /// `\sum_{k=1}^{\infty}\frac{(-1)^{k}}{k}`: the signs alternate, and the terms go to 0 step by step.
    case alternates

    var converges: Bool {
        switch self {
        case .geometric(_, let value): return abs(value) < 1
        case .termsStay, .tooSlow: return false
        case .hasValue, .alternates: return true
        }
    }

    /// Why the sum of `a` has a value or none.
    func reason(_ a: Expr) -> String {
        switch self {
        case .geometric(let ratio, let value) where abs(value) < 1: return "This geometric series has the ratio \(ratio.inline), which lies between $-1$ and $1$, so the sum is a number."
        case .geometric(let ratio, _): return "This geometric series has the ratio \(ratio.inline). It only has a value if the ratio lies between $-1$ and $1$."
        case .termsStay: return "The terms \(a.inline) do not go to $0$, so this sum has no value."
        case .tooSlow: return "The terms \(a.inline) go to $0$ too slowly: this sum grows without bound."
        case .hasValue: return "The terms \(a.inline) get small fast enough, so this sum is a number."
        case .alternates: return "The signs alternate and the terms \(a.inline) go to $0$ step by step, so this sum is a number."
        }
    }

    /// `\frac{1}{k}` for `\frac{(-1)^{k}}{k}`. `nil` if the sign of the terms changes in another way.
    static func size(_ a: Expr, _ k: String) -> Expr? {
        var hasSign = false
        let plain = a.map { node -> Expr in
            switch node {
            case .power(let b, let n) where b.rational == -.one && n.depends(on: k): hasSign = true; return .one
            case .function(.cos, let u) where Compare.values(u, .multiply([.variable(k), .pi])).isEqual: hasSign = true; return .one
            default: return node
            }
        }
        let size = hasSign ? plain.neat : a, values = terms(size, k, from: 20) + terms(size, k, from: 50)
        return values.allSatisfy { $0 > 0 } ? size : values.allSatisfy { $0 < 0 } ? size.negated : nil
    }

    /// Eight terms in a row
    private static func terms(_ a: Expr, _ k: String, from n: Double) -> [Double] {
        var env = Env()
        env.push(k, Lanes(v: Eight(repeating: n) + Eight(0, 1, 2, 3, 4, 5, 6, 7), e: .zero))
        let values = a.lanes(&env).v
        return (0..<8).map { values[$0] }
    }

    /// The ratio test. `nil` if the ratio goes to 1 or is not clear.
    private static func grows(_ size: Expr, _ k: String, _ algebra: Algebra) -> Bool? {
        if let ratio = algebra.form(Expr.quotient(size.replacing(k, with: .variable(k) + .one), size).withSharedFactorials(algebra)).map(algebra.expr)?.exactLimit(by: k, to: .infinity, side: 0, algebra), case let value = ratio.number(), !value.isNaN {
            return value == 1 ? nil : value > 1
        }
        // \frac{n!}{n^{n}}
        func ratio(_ n: Double) -> Double { let all = terms(size, k, from: n); return all[1] / all[0] }
        let (near, middle, far) = (ratio(15), ratio(30), ratio(60))
        if near < 0.9, middle < 0.9, far < 0.9, far < near + 0.03 { return false }
        return near > 1.1 && middle > 1.1 && far > 1.1 && far > near - 0.03 && far.isFinite ? true : nil
    }

    init?(_ a: Expr, _ k: String, _ algebra: Algebra) {
        guard a.variables == [k], !a.usesCalculus, !a.isComplex, !a.hasOpenPart else { return nil }
        func terms(_ n: Double) -> [Double] { Self.terms(a, k, from: n) }
        if let f = algebra.form(.divide(a.replacing(k, with: .variable(k) + .one), a)), case let ratio = algebra.expr(f), !ratio.depends(on: k) {
            let value = ratio.number()
            guard value.isFinite else { return nil }
            self = .geometric(ratio: ratio, value: value)
            return
        }
        // \frac{2^{k}}{k!}: what one more step multiplies the terms by
        if a.contains(where: { node in if case .power(_, let n) = node { return n.depends(on: k) } else { return node.isFactorial } }), let size = Self.size(a, k), let grows = Self.grows(size, k, algebra) {
            self = grows ? .termsStay(sign: size == a ? 1 : size == a.negated ? -1 : nil) : .hasValue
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
        guard let sign else {
            func alternate(_ all: [Double]) -> Bool { zip(all, all.dropFirst()).allSatisfy { ($0 > 0) != ($1 > 0) && abs($0) > abs($1) } }
            guard low > 0.05, alternate(near), alternate(far) else { return nil }
            self = .alternates
            return
        }
        if high < 0.95 { self = .tooSlow(sign: sign); return }
        // \frac{1}{k\ln k} is too close to tell by numbers.
        guard let f = algebra.form(a), f.top.atoms.union(f.bottom.atoms).allSatisfy({ algebra.atoms[$0] == .variable(k) }) else {
            if low > 1.2 { self = .hasValue; return }
            // \sin\frac{1}{k} is like \frac{1}{k}.
            if let share = (.variable(k) * a).exactLimit(by: k, to: .infinity, side: 0, algebra), !share.isInfinite, share.number() != 0 { self = .tooSlow(sign: sign); return }
            // The sum goes with the integral.
            guard let end = a.antiderivative(by: k, algebra)?.exactLimit(by: k, to: .infinity, side: 0, algebra) else { return nil }
            self = end.isInfinite ? .tooSlow(sign: sign) : .hasValue
            return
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
        let isUndefined = new == .noValue, wrong = Verdict.different(Diagnosis(mistake: Mistake(.series, kind.reason(a), weight: 6), right: kind.converges ? result(old) : nil, isOpen: !kind.converges))
        if kind.converges { return new.isInfinite || isUndefined ? wrong : nil }
        if isUndefined { return .equal }
        switch kind {
        case .geometric(let ratio, let value):
            if new.isInfinite { return infinite(value > 0 ? 1 : nil) }
            // \sum(-1)^{n} = \frac{1}{2} is meant in another sense.
            if value < 0, Compare.values(new, .divide(front * a.replacing(k, with: old.seriesStart ?? .zero), .one - ratio)).isEqual { return .unknown }
        case .termsStay(let sign):
            if new.isInfinite { return infinite(sign) }
            if new.isRegularized { return .unknown }
        case .tooSlow(let sign): if new.isInfinite { return infinite(sign) }
        default: break
        }
        return wrong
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

    private func hasValue(_ a: Expr, _ k: String) -> Bool? { Convergence(a, k, algebra)?.converges }
}

extension Expr {
    /// `\sum_{n=1}^{\infty}n = -\frac{1}{12}` is written by people who know what they do.
    fileprivate var isRegularized: Bool { self == .negative(.quotient(.one, .number(12))) }

    fileprivate var seriesStart: Expr? { factors.lazyCompactMap { if case .series(_, _, let from, _, false) = $0 { return from } else { return nil } }.first }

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
