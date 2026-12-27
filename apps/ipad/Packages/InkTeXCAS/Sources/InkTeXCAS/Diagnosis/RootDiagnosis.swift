import Foundation

/// What comes out of a root and what stays: `\sqrt{x^{5}} = x^{3}\sqrt{x}`, `\sqrt[3]{54} = 3\sqrt[3]{6}`.
struct RootDiagnosis {
    let algebra: Algebra

    func explain(_ old: Expr, _ new: Expr) -> (mistake: Mistake, right: Expr?)? {
        guard let (outside, u, index) = Self.parts(old), let k = index.int, k > 1, k < 10, let (_, v, other) = Self.parts(new), new.unsigned.1 != .root(v, index: other), let (power, rest, out) = split(u, k) else { return nil }
        let hint = "\(u.inline) is \(Expr.product([power, rest]).inline): only \(Expr.root(power, index: index).inline) comes out, the rest stays under the \(other == index ? "" : "same ")root."
        guard let out else { return (Mistake(.rootOfProduct, hint, weight: 5), nil) }
        let right = Expr.multiply(outside + [out, .root(rest, index: index)])
        return (Mistake(.rootOfProduct, hint, weight: 5), old.unsigned.isNegative ? .negative(right) : right)
    }

    /// The factors around the only root of a product.
    private static func parts(_ e: Expr) -> (outside: [Expr], inside: Expr, index: Expr)? {
        var outside = e.unsigned.1.factors
        guard let i = outside.firstIndex(where: { if case .root = $0 { return true } else { return false } }), case .root(let u, let index) = outside.remove(at: i), outside.allSatisfy(\.children.isEmpty) || outside.allSatisfy({ !$0.contains { if case .root = $0 { return true } else { return false } } && $0.terms.count == 1 && !$0.isFractional }) else { return nil }
        return (outside, u, index)
    }

    /// `8x^{3}` under a square root is `4x^{2}\cdot 2x`. `out`: what comes out, if it needs no absolute value.
    private func split(_ u: Expr, _ k: Int) -> (power: Expr, rest: Expr, out: Expr?)? {
        guard let f = algebra.form(u), f.isPolynomial, f.top.terms.count == 1, let (monomial, c) = f.top.terms.first, let n = Expr(c).int, n > 0, n < 1_000_000 else { return nil }
        var whole = 1, base = 1
        for b in 2...1000 {
            guard let size = Rational(b).raised(to: k).flatMap({ Expr($0).int }), size <= n else { break }
            if n % size == 0 { (whole, base) = (size, b) }
        }
        var power = whole == 1 ? [] : [Expr(whole)], rest = whole == n ? [] : [Expr(n / whole)], out: [Expr]? = base == 1 ? [] : [Expr(base)]
        for (atom, count) in monomial.powers {
            guard case let x = algebra.atoms[atom], x.name != nil else { return nil }
            if count >= k {
                power.append(.raise(x, Expr(count - count % k)))
                out?.append(.raise(x, Expr(count / k)))
            }
            if count % k > 0 { rest.append(.raise(x, Expr(count % k))) }
            if k % 2 == 0, count % 2 == 0, count / k % 2 == 1 { out = nil }
        }
        return power.isEmpty || rest.isEmpty ? nil : (.times(power), .times(rest), out.map(Expr.times))
    }
}
