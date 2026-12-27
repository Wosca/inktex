import Foundation

/// What comes out if the value is simply put into a limit, and says nothing about it yet: `\frac{0}{0}`, `0\cdot\infty`, `1^{\infty}`.
enum LimitForm {
    case zeroOverZero, infinityOverInfinity, zeroTimesInfinity, infinityMinusInfinity, oneToInfinity, zeroToZero, infinityToZero
    /// `\frac{1}{0}`
    case pole

    /// - Parameter e: Numbers, with `\infty` among them.
    init?(_ e: Expr, _ algebra: Algebra) {
        guard e.variables.isEmpty, !e.usesCalculus, !e.hasMatrix, e.size(limit: 60) < 60 else { return nil }
        if let inner = e.children.lazy.compactMap({ LimitForm($0, algebra) }).first {
            self = inner
            return
        }
        switch e {
        case .quotient(let a, let b):
            guard let q = algebra.extended(b), q.isZero || q.isInfinite, let p = algebra.extended(a) else { return nil }
            if q.isZero { self = p.isZero ? .zeroOverZero : .pole } else if p.isInfinite { self = .infinityOverInfinity } else { return nil }
        case .product(let all):
            let values = all.map(algebra.extended)
            guard values.contains(where: { $0?.isZero == true }), values.contains(where: { $0?.isInfinite == true }) else { return nil }
            self = .zeroTimesInfinity
        case .sum(let all):
            let values = all.map(algebra.extended)
            guard values.contains(.infinity), values.contains(.negative(.infinity)) else { return nil }
            self = .infinityMinusInfinity
        case .power(let a, let n):
            guard let p = algebra.extended(a), let q = algebra.extended(n) else { return nil }
            if p.isOne, q.isInfinite { self = .oneToInfinity } else if p.isZero, q.isZero { self = .zeroToZero } else if p.isInfinite, q.isZero { self = .infinityToZero } else { return nil }
        default: return nil
        }
    }

    /// The form that a limit has by itself.
    init?(of a: Expr, by x: String, to target: Expr, side: Int, _ algebra: Algebra) {
        func value(_ e: Expr) -> Expr? { e.exactLimit(by: x, to: target, side: side, algebra) }
        switch a.unsigned.1 {
        case .quotient(let p, let q):
            guard let below = value(q), let above = value(p) else { return nil }
            if below.isZero { self = above.isZero ? .zeroOverZero : .pole } else if below.isInfinite, above.isInfinite { self = .infinityOverInfinity } else { return nil }
        case .product(let all):
            let values = all.map(value)
            guard values.contains(where: { $0?.isZero == true }), values.contains(where: { $0?.isInfinite == true }) else { return nil }
            self = .zeroTimesInfinity
        case .sum(let all):
            let values = all.map(value)
            guard values.contains(.infinity), values.contains(.negative(.infinity)) else { return nil }
            self = .infinityMinusInfinity
        case .power(let b, let n):
            guard let p = value(b), let q = value(n) else { return nil }
            if p.isOne, q.isInfinite { self = .oneToInfinity } else if p.isZero, q.isZero { self = .zeroToZero } else if p.isInfinite, q.isZero { self = .infinityToZero } else { return nil }
        default: return nil
        }
    }

    var latex: String {
        switch self {
        case .zeroOverZero: return "\\frac{0}{0}"
        case .infinityOverInfinity: return "\\frac{\\infty}{\\infty}"
        case .zeroTimesInfinity: return "0\\cdot\\infty"
        case .infinityMinusInfinity: return "\\infty-\\infty"
        case .oneToInfinity: return "1^{\\infty}"
        case .zeroToZero: return "0^{0}"
        case .infinityToZero: return "\\infty^{0}"
        case .pole: return "\\frac{1}{0}"
        }
    }
}
