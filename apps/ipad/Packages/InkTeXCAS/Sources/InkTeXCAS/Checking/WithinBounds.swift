import Foundation

/// Expressions that are only looked at for some numbers.
extension Judge {
    /// `|x| = -x` below `x < 0`: with every letter kept inside of its bounds, the two sides are the same or not. `nil` if bounds make no difference here.
    func agreeWithinBounds(_ a: Expr, _ b: Expr) -> Bool? {
        guard !state.limits.isEmpty, a.dependsOnSigns || b.dependsOnSigns else { return nil }
        var values: [String: Expr] = [:]
        for name in a.variables.union(b.variables) { if let inside = inside(name) { values[name] = inside } }
        return values.isEmpty ? nil : Compare.values(a.replacing(values), b.replacing(values)).isEqual
    }

    /// `1+x^{2}` for `x > 1`, `3-x^{2}` for `x < 3`: takes every value that is allowed, whatever `x` is.
    private func inside(_ name: String) -> Expr? {
        var lower: Expr?, upper: Expr?
        for chain in state.limits.flatMap(\.chains) where chain.variables == [name] && chain.sides.count == chain.exprs.count {
            for (i, relation) in chain.relations.enumerated() where relation.isInequality && relation != .unequal {
                let (a, b) = (chain.exprs[i], chain.exprs[i + 1]), isLess = relation == .less || relation == .lessOrEqual
                if a.name == name, b.variables.isEmpty { if isLess { upper = b } else { lower = b } }
                if b.name == name, a.variables.isEmpty { if isLess { lower = a } else { upper = a } }
            }
        }
        let square = Expr.power(.variable(name), .two)
        switch (lower, upper) {
        case (let a?, let b?): return a + (b - a) * .quotient(square, .one + square)
        case (let a?, nil): return a + square
        case (nil, let b?): return b - square
        default: return nil
        }
    }
}

extension Expr {
    /// `|x|`, `\sqrt{x^{2}}`
    fileprivate var dependsOnSigns: Bool {
        contains { e in
            switch e {
            case .function(.abs, let a): return !a.variables.isEmpty
            case .root(let a, let n): return !a.variables.isEmpty && (n.int ?? 1) % 2 == 0
            case .power(let a, let n): return !a.variables.isEmpty && n.rational?.bottom.isEven == true
            default: return false
            }
        }
    }
}
