import Foundation

/// Rules for letters with an arrow, which are checked by their shape because the numbers behind them are not known.
extension Judge {
    /// `\vec{a}\cdot\vec{b} = |\vec{a}||\vec{b}|` and `(\vec{a}\cdot\vec{b})\vec{c} = \vec{a}(\vec{b}\cdot\vec{c})`
    func vectorSlip(_ old: Expr, _ new: Expr) -> Mistake? {
        guard old.hasVectorLetters, new.hasVectorLetters else { return nil }
        for (a, b) in [(old, new), (new, old)] {
            let factors = a.unsigned.1.factors, sizes = b.unsigned.1.factors.compactMap { e -> Expr? in if case .function(.abs, let u) = e { return u } else { return nil } }
            if factors.count == 2, factors.allSatisfy(\.isVectorLetter), factors[0] != factors[1], sizes.count == 2, b.unsigned.1.factors.count == 2, Set(sizes) == Set(factors) {
                return Mistake(.vectors, "The angle is missing: $\(factors[0].latex)\\cdot \(factors[1].latex)=\(Expr.product(b.unsigned.1.factors).latex)\\cos\\varphi$.", weight: 5)
            }
        }
        if let (p, u) = old.scaledVector, let (q, v) = new.scaledVector, u != v, p.union([u]) == q.union([v]) {
            return Mistake(.vectors, "The brackets matter here: the left side points along \(u.inline), the right side along \(v.inline).", weight: 5)
        }
        return nil
    }

    /// `\vec{a}\times\vec{b} = -\vec{b}\times\vec{a}`, `|\vec{a}\times\vec{b}| = |\vec{a}||\vec{b}|\sin\theta`: rules for any vectors
    func vectorRule(_ left: Expr, _ right: Expr) -> Finding? {
        guard left.hasVectorLetters else { return nil }
        if let a = left.crossed, let b = right.crossed ?? (right.isZero || right.name == "\\vec{0}" ? (.zero, .zero, 1) : nil) {
            if a.0 == a.1 || b.0 == b.1 { return a.0 == a.1 && b.0 == b.1 ? .correct() : nil }
            guard a.0 == b.0, a.1 == b.1 else { return nil }
            if a.2 == b.2 { return left == right ? nil : .correct() }
            return .wrong(Mistake(.crossProduct, "Changing the order turns the sign around: $\\vec{a}\\times\\vec{b}=-\\vec{b}\\times\\vec{a}$.", weight: 7), correction: Printer.join(left.latex, "=" + right.negated.latex))
        }
        if let a = left.crossed, a.0 == a.1, !right.hasMatrix, !right.contains(where: { if case .cross = $0 { return true } else { return false } }) {
            return .wrong(Mistake(.crossProduct, "A vector is parallel to itself, so its cross product with itself is $\\vec{0}$.", weight: 7), correction: "\(left.latex)=\\vec{0}")
        }
        // \vec{a}\cdot\vec{b} = -\vec{b}\cdot\vec{a}
        if left.isDotProduct, right.unsigned.1.isDotProduct, left.unsigned.isNegative != right.unsigned.isNegative, Set(left.unsigned.1.factors) == Set(right.unsigned.1.factors) {
            return .wrong(Mistake(.dotProduct, "The order makes no difference in a dot product, so the sign stays. Only the cross product changes its sign.", weight: 7), correction: Printer.join(left.latex, "=" + right.negated.latex))
        }
        // |\vec{a}||\vec{b}|\cos\theta
        guard let (sizes, name) = right.sizesAndAngle else { return nil }
        if case .function(.abs, let u) = left, let a = u.crossed, Set([a.0, a.1]) == sizes {
            if name == .sin { return .correct() }
            return .wrong(Mistake(.crossProduct, "The length of the cross product goes with the sine, the dot product with the cosine.", weight: 7), correction: Printer.join(left.latex, "=" + right.latex.replacingOccurrences(of: "\\cos", with: "\\sin")))
        }
        if case .product(let all) = left, all.count == 2, Set(all) == sizes, all.allSatisfy(\.isVectorLetter) {
            if name == .cos { return .correct() }
            return .wrong(Mistake(.dotProduct, "The dot product goes with the cosine, the length of the cross product with the sine.", weight: 7), correction: Printer.join(left.latex, "=" + right.latex.replacingOccurrences(of: "\\sin", with: "\\cos")))
        }
        return nil
    }
}

extension Expr {
    /// The two vectors of a cross product in a fixed order, and the sign that goes with it.
    fileprivate var crossed: (Expr, Expr, Int)? {
        let (isNegative, size) = unsigned
        guard case .cross(let a, let b) = size, a.isVectorLetter, b.isVectorLetter else { return nil }
        let sign = isNegative ? -1 : 1
        return a.latex <= b.latex ? (a, b, sign) : (b, a, -sign)
    }

    fileprivate var isDotProduct: Bool { if case .product(let all) = self { return all.count == 2 && all.allSatisfy(\.isVectorLetter) } else { return false } }

    /// `|\vec{a}||\vec{b}|\sin\theta`
    fileprivate var sizesAndAngle: (Set<Expr>, MathFunction)? {
        var sizes: Set<Expr> = [], name: MathFunction?
        guard factors.count == 3 else { return nil }
        for factor in factors {
            guard case .function(let f, let u) = factor else { return nil }
            if f == .abs, u.isVectorLetter { sizes.insert(u) } else if f == .sin || f == .cos, u.name != nil { name = f } else { return nil }
        }
        return sizes.count == 2 ? name.map { (sizes, $0) } : nil
    }

    fileprivate var isVectorLetter: Bool { name.map { $0.hasPrefix("\\vec{") || $0.hasPrefix("\\mathbf{") } == true }

    /// `(\vec{a}\cdot\vec{b})\vec{c}`: the pair in brackets, and the vector that it stretches.
    fileprivate var scaledVector: (Set<Expr>, Expr)? {
        guard case .product(let all) = unsigned.1, all.count == 2 else { return nil }
        for (pair, vector) in [(all[0], all[1]), (all[1], all[0])] where vector.isVectorLetter {
            if case .product(let inner) = pair, inner.count == 2, inner.allSatisfy(\.isVectorLetter) { return (Set(inner), vector) }
        }
        return nil
    }
}
