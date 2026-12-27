import Foundation

/// Rules that hold for some signs only: `|a+b| = |a|+|b|`, `|a-b| = a-b`, `\sqrt{(a-b)^{2}} = a-b`.
extension ExpressionDiagnosis {
    /// The rule behind two expressions that agree in some places and not in others.
    func branch(_ old: Expr, _ new: Expr) -> Diagnosis? {
        guard old.size(limit: 60) < 60 else { return nil }
        var found: Diagnosis?
        func test(_ wrong: Expr, _ hint: String, _ weight: Int = 5, _ kind: MistakeKind = .absoluteValue) {
            guard found == nil, budget.check(), Compare.values(wrong, new) == .equal, Compare.holdForAllSigns(wrong, new) else { return }
            found = Diagnosis(mistake: Mistake(kind, hint, weight: weight))
        }
        func walk(_ e: Expr, _ rebuild: @escaping (Expr) -> Expr) {
            if let inside = e.sizeOfSum {
                let isRoot = e.children.count > 1
                test(rebuild(inside), isRoot ? "\(e.inline) is $\\left|\(inside.latex)\\right|$, because \(inside.inline) may be negative." : "\(inside.inline) may be negative, and then the bars turn its sign around.", 4, isRoot ? .rootOfSquare : .absoluteValue)
                let sizes = inside.terms.map { Expr.function(.abs, $0.unsigned.1) }
                test(rebuild(.sum(sizes)), "The bars go around the whole sum: try values with different signs, such as $1$ and $-1$.")
                test(rebuild(.sum(zip(inside.terms, sizes).map { $0.unsigned.isNegative ? .negative($1) : $1 })), "The bars go around the whole difference: try values with different signs, such as $1$ and $-1$.")
            }
            let children = e.children
            for i in children.indices where !children[i].children.isEmpty {
                walk(children[i]) { new in
                    var all = children
                    all[i] = new
                    return rebuild(e.with(all))
                }
            }
        }
        walk(old) { $0 }
        return found
    }
}

extension Expr {
    var hasSizeOfSum: Bool { contains { $0.sizeOfSum != nil } }

    /// The sum `u` in `|u|` or `\sqrt{u^{2}}`.
    fileprivate var sizeOfSum: Expr? {
        switch self {
        case .function(.abs, let u) where u.terms.count > 1 && !u.variables.isEmpty && !u.isComplex: return u
        case .root(.power(let u, let n), let index) where n == index && n.int.map({ $0 % 2 == 0 }) == true && u.terms.count > 1 && !u.variables.isEmpty: return u
        default: return nil
        }
    }
}
