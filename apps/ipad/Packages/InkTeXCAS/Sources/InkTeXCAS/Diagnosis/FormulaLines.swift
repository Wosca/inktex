import Foundation

/// The quadratic formula as it stands on the page, for `ax^{2}+bx+c = 0`: `x = -\frac{p}{2}\pm\sqrt{\left(\frac{p}{2}\right)^{2}-q}` or `x = \frac{-b\pm\sqrt{b^{2}-4ac}}{2a}`, both with letters or with numbers.
struct FormulaLines {
    let x: String, a: Expr, b: Expr, c: Expr
    let algebra: Algebra

    private var p: Expr { tidy(.quotient(b, a)) }
    private var q: Expr { tidy(.quotient(c, a)) }

    private func tidy(_ e: Expr) -> Expr { algebra.form(e).map(algebra.expr) ?? e }

    private func isSame(_ a: Expr, _ b: Expr) -> Bool {
        let result = Compare.values(a, b)
        return result == .equal || result == .equalAfterRounding && (a.hasDecimals || b.hasDecimals)
    }

    /// `u` and `d` of `u\pm\sqrt{d}`
    private static func parts(_ e: Expr) -> (start: Expr, under: Expr)? {
        let roots = e.terms.filter(\.hasPlusMinus)
        guard roots.count == 1, case .product(let all) = roots[0], all.count == 2, all[0] == .plusMinus, case .root(let d, .number(2)) = all[1] else { return nil }
        return (.total(e.terms.filter { !$0.hasPlusMinus }), d)
    }

    /// The student's own way to write a value, if there is one among `all`.
    private func own(_ value: Expr, _ all: [Expr]) -> Expr {
        if let e = all.first(where: { isSame($0, value) }) { return e }
        let plain = algebra.neat(value), (isNegative, size) = plain.unsigned
        // \frac{p}{2} rather than \frac{1}{2}p
        guard case .product(let all) = size, let c = all[0].rational, c.top.isOne, !c.isInteger, !all[0].hasDecimals else { return plain }
        let fraction = Expr.quotient(.times(Array(all.dropFirst())), Expr(Rational(c.bottom)))
        return isNegative ? .negative(fraction) : fraction
    }

    /// `9-5` like `9+5`, or 4 like 14
    private func radicand(_ square: Expr, _ rest: Expr, like under: Expr) -> Expr {
        rest.isZero || under.terms.count == 1 && under.variables.isEmpty ? algebra.neat(square + rest) : .sum([own(square, under.terms), own(rest, under.terms)])
    }

    private static func line(_ start: Expr, _ under: Expr) -> Expr { .sum(start.terms + [.product([.plusMinus, .sqrt(under)])]) }

    // MARK: With p and q

    /// What went wrong in `x = 3\pm\sqrt{9+5}`, and the right line.
    func short(_ value: Expr) -> (mistake: Mistake, right: Expr?)? {
        guard !b.isZero, let (start, under) = Self.parts(value) else { return nil }
        let half = tidy(.quotient(p, 2)), square = Expr.power(half, 2), d = square - q, isLetter = p.name == "p"
        let isStart = isSame(start, half.negated), isUnder = isSame(under, d)
        guard !(isStart && isUnder) else { return nil }
        let root = "$\\left(\\frac{p}{2}\\right)^{2}-q$", first = "$-\\frac{p}{2}$"
        let ofP = isLetter ? "" : " with $p=\(p.latex)$", ofBoth = isLetter ? "" : " with $p=\(p.latex)$ and $q=\(q.latex)$"
        let right = Self.line(own(half.negated, [start]), radicand(square, q.negated, like: under))
        func found(_ hint: String, _ weight: Int = 9) -> (Mistake, Expr?) { (Mistake(.quadraticFormula, hint, weight: weight), right) }
        if !a.isOne, let other = undivided(start, under) { return found(other) }
        if !isStart, !isUnder {
            guard isSame(start, p.negated), [square, .power(p, 2), .quotient(.power(p, 2), 2)].contains(where: { isSame(under, $0 - q) }) else { return nil }
            return found("Take half of $p\(isLetter ? "" : "=\(p.latex)")$, both in front of the root and under it.")
        }
        if !isStart {
            if isSame(start, half) { return found("The formula starts with \(first)\(isLetter ? ", with a minus." : ". Here $p=\(p.latex)$, so that is \(tidy(half.negated).inline).")") }
            if isSame(start, p.negated) || isSame(start, p) { return found("In front of the root stands \(first)\(ofP). Take half of it.") }
            return found("The root is right. Check the part in front of $\\pm$: it is \(first)\(ofP).", 7)
        }
        if isSame(under, square + q) {
            if isLetter || !q.variables.isEmpty { return found("Under the root stands \(root), with a minus.") }
            return found("Under the root stands \(root). Here $q=\(q.latex)$, so \(tidy(q.unsigned.1).inline) is \(q.unsigned.isNegative ? "added" : "subtracted").")
        }
        if isSame(under, q - square) { return found("The order under the root is \(root), not the other way round.") }
        if !a.isOne, isSame(under, square - c) { return found("Every term is divided by \(a.inline) for this formula, so $q$ is \(q.inline), not \(tidy(c).inline).") }
        for sign in [q.negated, q] {
            if isSame(under, .power(p, 2) + sign) { return found("Under the root stands \(root), so square half of $p\(isLetter ? "" : "=\(p.latex)")$, not all of it.") }
            if isSame(under, .quotient(.power(p, 2), 2) + sign) { return found("The square of $\\frac{p}{2}$ is $\\frac{p^{2}}{4}$: the denominator is squared as well.") }
            if [half, half.negated, p, p.negated].contains(where: { isSame(under, $0 + sign) }) { return found("Under the root stands \(root). The square of $\\frac{p}{2}$ is missing.") }
        }
        return found("The part in front of $\\pm$ is right. Check the root: it is $\\sqrt{\\left(\\frac{p}{2}\\right)^{2}-q}$\(ofBoth).", 7)
    }

    /// `2x^{2}-12x+10 = 0 \to x = 6\pm\sqrt{36-10}`
    private func undivided(_ start: Expr, _ under: Expr) -> String? {
        let half = Expr.quotient(b, 2)
        guard isSame(start, half.negated), isSame(under, .power(half, 2) - c) else { return nil }
        return "This formula is for $x^{2}+px+q=0$. Divide every term by \(a.inline) first, so that $x^{2}$ stands alone."
    }

    // MARK: With a, b and c

    /// What went wrong under the root of `\frac{3\pm\sqrt{9-16}}{4}`, if everything else is right.
    func underRoot(_ value: Expr) -> String? {
        guard case .quotient(let top, let bottom) = value, let (start, d) = Self.parts(top), isSame(start, b.negated), isSame(bottom, .multiply([2, a])), !isSame(d, .multiply([4, a, c]) - .power(b, 2)) else { return nil }
        return discriminantSlip(d)
    }

    /// Which part of `b^{2}-4ac` went wrong, if that can be seen.
    func discriminantSlip(_ value: Expr) -> String? {
        // The formula itself has no other names for its letters.
        let isGeneral = (a.latex, b.latex, c.latex) == ("a", "b", "c"), ofB = isGeneral ? "" : " with $b=\(b.latex)$"
        let names = isGeneral ? "" : " with $a=\(a.latex)$, $b=\(b.latex)$ and $c=\(c.latex)$", square = Expr.power(b, 2), product = tidy(.negative(.multiply([4, a, c])))
        func isLike(_ e: Expr) -> Bool { Compare.values(e, value).isEqual }
        if isLike(square - product) { return "Check the sign of $-4ac$\(names)" + (isGeneral ? "." : ": it is \(product.inline).") }
        if isLike((square + product).negated) { return "Mind the order: the discriminant is $b^{2}-4ac$" + (isGeneral ? "." : ", here \((tidy(square) + product).inline).") }
        if isLike(.negative(square) + product) { return isGeneral ? "There is no minus in front of $b^{2}$." : "The square of $b=\(b.latex)$ \(b.variables.isEmpty && !(EquationDiagnosis.number(square) > 0) ? "has another sign" : "is positive"): $b^{2}=\(tidy(square).latex)$." }
        if isLike(.multiply([2, b]) + product) { return "$b^{2}$ is $b\\cdot b$, not $2b$." + (isGeneral ? "" : " Here $b=\(b.latex)$.") }
        if isLike(square - .multiply([a, c])) || isLike(square + .multiply([a, c])) { return "The factor $4$ is missing in $b^{2}-4ac$." }
        if isLike(b + product) { return "The square is missing: the discriminant is $b^{2}-4ac$" + (isGeneral ? ", not $b-4ac$." : ", and $b=\(b.latex)$.") }
        if isLike(.sqrt(square + product)) { return "This is the root of $b^{2}-4ac$ already. The discriminant itself has no root in it." }
        // 9+8 with one right part
        guard case .sum(let terms) = value, terms.count == 2 else { return nil }
        if Compare.values(terms[0], square).isEqual { return "The square is right. Check $-4ac$\(names): it is not \(terms[1].inline)." }
        if Compare.values(terms[1], product).isEqual { return "$-4ac$ is right. Check $b^{2}$\(ofB): it is not \(terms[0].inline)." }
        return nil
    }

    /// `\frac{4\pm\sqrt{16+48}}{8}` like `\frac{4\pm\sqrt{16-48}}{8}`, or `\frac{4\pm 8}{8}` if there is no root on the page
    func long(like value: Expr) -> Expr? {
        guard let (top, bottom) = Self.fraction(value), top.hasPlusMinus, !bottom.hasPlusMinus else { return nil }
        let square = Expr.power(b, 2), rest = Expr.multiply([4, a, c]).negated, below = own(.multiply([2, a]), [bottom])
        let start = own(b.negated, [.total(top.terms.filter { !$0.hasPlusMinus })])
        if let (_, under) = Self.parts(top) { return .quotient(Self.line(start, radicand(square, rest, like: under)), below) }
        return .quotient(.sum(start.terms + [.product([.plusMinus, algebra.neat(.sqrt(square + rest))])]), below)
    }

    /// The numerator and the denominator of `\frac{4\pm\sqrt{12}}{2}`, or of `4\pm\frac{\sqrt{12}}{2}`, where it is only under a part
    private static func fraction(_ value: Expr) -> (Expr, Expr)? {
        if case .quotient(let top, let bottom) = value { return (top, bottom) }
        var terms = value.terms
        guard terms.count > 1, let k = terms.firstIndex(where: \.hasPlusMinus), case .product(let all) = terms[k], all.count == 2, all[0] == .plusMinus, case .quotient(let root, let bottom) = all[1] else { return nil }
        terms[k] = .product([.plusMinus, root])
        return (.sum(terms), bottom)
    }
}
