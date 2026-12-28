import Foundation

/// `v = \begin{pmatrix}1\\1\end{pmatrix}` below a matrix and `\lambda = 3`, without `(A-3I)v = 0` between them.
extension Judge {
    func namedEigenvector(_ chain: Chain, _ before: Derivation) -> Finding? {
        guard before.matrices.count == 1, !before.eigen.isOpen, let name = chain.left?.expr.name, let last = chain.exprs.last, case .matrix(let v)? = try? algebra.value(before.scope.resolve(last)) else { return nil }
        let m = before.matrices[0].map { $0.compactMap { algebra.form($0)?.constant } }, entries = v.compactMap(\.[0].constant), base = Set(name.prefix { $0 != "_" }.components(separatedBy: CharacterSet(charactersIn: "\\{}")))
        guard m.allSatisfy({ $0.count == m.count }), v.count == m.count, v[0].count == 1, entries.count == v.count, let pivot = entries.firstIndex(where: { !$0.isZero }), !base.isDisjoint(with: ["v", "u", "x", "w", "e", "b"]), let (values, isSure) = eigenvalues(for: name, before) else { return nil }
        let equations = values.compactMap { k in VectorEquation(name, m.indices.map { i in m.indices.map { i == $0 ? m[i][$0] - k : m[i][$0] } }) }
        guard equations.count == values.count else { return nil }
        let image = m.map { zip($0, entries).reduce(Rational.zero) { $0 + $1.0 * $1.1 } }, own = image[pivot].divided(by: entries[pivot]).flatMap { k in zip(image, entries).allSatisfy { $0 == k * $1 } ? k : nil }
        if let own, values.contains(own) { return .correct() }
        // b and e may be other vectors, and with x a system may be solved.
        guard isSure, !base.isDisjoint(with: ["v", "u", "w"]) || name.contains("_") && base.contains("x") else { return nil }
        let title = before.scope.values.first { $0.value == .matrix(before.matrices[0]) }?.key ?? "A", vector = name.contains("_") ? "\\vec{v}" : name
        guard values.count == 1 else { return .wrong(Mistake(.matrixProduct, "$\(title)$ times this vector is $\(Expr.matrix(image.map { [Expr($0)] }).latex)$. That is no multiple of the vector, so it is no eigenvector.", weight: 7)) }
        let k = values[0], correction = equations[0].solution(like: entries).map { Chain(chain.exprs[0], .equal, .matrix($0.map { [Expr($0)] })).latex }
        if let own { return .wrong(Mistake(.matrixProduct, "This vector belongs to the eigenvalue $\(own)$, not to $\(k)$: $\(title)\(vector)=\(own.isOne ? "" : own == -.one ? "-" : "\(own)")\(vector)$.", weight: 7), correction: correction) }
        let i = image.indices.first { image[$0] != k * entries[$0] }!, row = Expr.total(zip(m[i], entries).filter { !$0.0.isZero && !$0.1.isZero }.map { .product([Expr($0), Expr($1)]) })
        return .wrong(Mistake(.matrixProduct, "Check with $\(title)\(vector)=\(k.isOne ? "" : k == -.one ? "-" : "\(k)")\(vector)$: row \(i + 1) gives $\(row.latex)=\(image[i])$, but it has to be $\(k * entries[i])$.", weight: 7), correction: correction)
    }

    /// `\lambda_{1}` for `v_{1}`, or the one that the page is at, or all of them. A vector next to its first eigenvalue in the same line may be given.
    private func eigenvalues(for name: String, _ before: Derivation) -> ([Rational], Bool)? {
        let all = state.eigen.values, isKnown = before.eigen.values == all || !conditions.isEmpty
        func one(_ e: Expr) -> ([Rational], Bool)? { algebra.form(e)?.constant.map { ([$0], isKnown) } }
        if let index = name.firstIndex(of: "_"), let value = all["\\lambda" + name[index...]] { return one(value) }
        if let place = state.eigen.place, place.name == "\\lambda", all["\\lambda"] == place.value || all.count == 1 || !conditions.isEmpty { return one(place.value) }
        let values = all.values.compactMap { algebra.form($0)?.constant }
        return values.isEmpty || values.count < all.count ? nil : (Array(Set(values)), isKnown)
    }
}
