import Foundation

/// What has to hold so that a part of an expression has a value: `x-1 \geq 0` for `\sqrt{x-1}`.
struct Requirement: Equatable {
    var claim: Claim
    var part: Expr

    /// The denominator, if it is one that must not be zero.
    var denominator: Expr? {
        guard case .chain(let chain) = claim, chain.relations == [.unequal], chain.left?.expr == part else { return nil }
        return part
    }

    /// `$\sqrt{x-1}$ needs $x-1\geq 0$`
    var text: String {
        if let denominator { return "the denominator \(denominator.inline) must not be zero" }
        return "\(part.inline) needs $\(claim.chain?.latex ?? "")$"
    }
}

extension Expr {
    /// Everything that has to hold for `x`, inner parts first. `nil` if the gaps cannot be listed, as for `\tan x`.
    func requirements(on x: String) -> [Requirement]? {
        guard depends(on: x) else { return [] }
        var result: [Requirement] = []
        for child in children {
            guard let inner = child.requirements(on: x) else { return nil }
            result += inner.filter { !result.contains($0) }
        }
        func need(_ e: Expr, _ relation: Relation, _ part: Expr? = nil) {
            guard e.depends(on: x) else { return }
            let new = Requirement(claim: .chain(Chain(e, relation, .zero)), part: part ?? self)
            if !result.contains(new) { result.append(new) }
        }
        switch self {
        case .quotient(_, let b): need(b, .unequal, b)
        case .power(let a, let n):
            guard let n = n.rational else {
                need(a, .greater)
                break
            }
            let isEven = !n.isInteger && (n.bottom % 2).isZero
            if isEven { need(a, n.isNegative ? .greater : .greaterOrEqual) } else if n.isNegative { need(a, .unequal, a) }
        case .root(let a, let index): if index.int.map({ $0 % 2 == 0 }) ?? true { need(a, .greaterOrEqual) }
        case .function(let name, let a):
            switch name {
            case .ln, .log: need(a, .greater)
            case .arcsin, .arccos:
                if a.depends(on: x) { result.append(Requirement(claim: .chain(Chain([Side(.minusOne), Side(a), Side(.one)], [.lessOrEqual, .lessOrEqual])), part: self)) }
            case .tan, .sec, .csc, .cot, .floor, .ceil, .factorial, .arsinh, .arcosh, .artanh, .csch, .coth, .arcsec, .arccsc, .arccot: return nil
            default: break
            }
        case .log(let base, let a):
            guard !base.depends(on: x) else { return nil }
            need(a, .greater)
        case .piecewise, .series, .integral, .limit, .derivative, .evaluated, .list, .binomial, .matrix, .transpose, .determinant, .cross: return nil
        default: break
        }
        return result
    }

    /// Arguments of absolute values, whose sign makes two cases.
    func turns(on x: String) -> [Expr] {
        guard depends(on: x) else { return [] }
        let inner = children.flatMap { $0.turns(on: x) }
        if case .function(.abs, let a) = self { return inner + [a] }
        return inner
    }
}

extension Claim {
    /// What all its expressions need to have a value.
    func requirements(on x: String) -> [Requirement]? {
        var result: [Requirement] = []
        for e in exprs {
            guard let needs = e.requirements(on: x) else { return nil }
            result += needs.filter { !result.contains($0) }
        }
        return result
    }
}
