import Foundation

extension Expr {
    var isFactorial: Bool { if case .function(.factorial, _) = self { return true } else { return false } }

    /// `\frac{(n+1)!}{n!}` as `\frac{n!\,(n+1)}{n!}`: every factorial by the smallest one that differs from it by a whole number.
    func withSharedFactorials(_ algebra: Algebra) -> Expr {
        var inside: [Expr] = []
        visit { if case .function(.factorial, let u) = $0, !u.variables.isEmpty, !inside.contains(u) { inside.append(u) } }
        guard !inside.isEmpty, inside.count < 7 else { return self }
        var new: [Expr: Expr] = [:]
        for u in inside {
            // How far u is above the others.
            let steps = inside.compactMap { other in algebra.form(u - other)?.constant?.int.map { (other, $0) } }
            guard let (base, count) = steps.max(by: { $0.1 < $1.1 }), count > 0, count < 9 else { continue }
            new[u] = .multiply([.function(.factorial, base)] + (1...count).map { k in algebra.form(base + Expr(k)).map(algebra.expr) ?? base + Expr(k) })
        }
        guard !new.isEmpty else { return self }
        return map { node in if case .function(.factorial, let u) = node, let whole = new[u] { return whole } else { return node } }
    }
}

extension Limits {
    /// `\frac{2^{n}}{n!}` for large `n`: what one more step multiplies it by decides.
    func growth(_ e: Expr, depth: Int) -> Expr? {
        guard target == .infinity, depth < 4, e.contains(where: \.isFactorial), let f = algebra.form(e.withSharedFactorials(algebra)) else { return nil }
        let plain = algebra.expr(f)
        guard plain.contains(where: \.isFactorial) else { return value(of: plain, depth: depth + 1) }
        guard plain.terms.count == 1 else { return nil }
        let next = plain.replacing(x, with: .variable(x) + .one)
        guard let step = algebra.form(Expr.quotient(next, plain).withSharedFactorials(algebra)).map(algebra.expr), !step.contains(where: \.isFactorial), let rate = value(of: step, depth: depth + 1) else { return nil }
        if rate == .infinity { return plain.unsigned.isNegative ? .negative(.infinity) : .infinity }
        guard let size = number(rate), abs(size) != 1 else { return nil }
        if abs(size) < 1 { return .zero }
        return size < 0 ? nil : plain.unsigned.isNegative ? .negative(.infinity) : .infinity
    }
}
