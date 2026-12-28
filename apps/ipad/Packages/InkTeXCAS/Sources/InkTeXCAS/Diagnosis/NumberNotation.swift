import Foundation

/// Mixed numbers and ratios.
extension Slips {
    /// `3\frac{2}{5}` on its own
    func mixed(_ e: Expr, _ whole: Expr, _ part: Expr, _ report: Report) {
        guard case .quotient(let top, let bottom) = part, let n = whole.rational, let right = e.rational.map({ Expr($0) }) else { return }
        report(whole * part, right, Mistake(.arithmetic, "\(e.inline) means $\(whole.latex)+\(part.latex)$: the fraction is added to \(whole.inline), not multiplied by it.", weight: 5))
        let scaled = Expr(n * (bottom.rational ?? .one))
        let hint = "Write \(whole.inline) with the denominator \(bottom.inline) first: it is $\\frac{\(scaled.latex)}{\(bottom.latex)}$, and \(part.inline) is added to that."
        report(.quotient(.add([whole, top]), bottom), right, Mistake(.fractionScaling, hint, weight: 5))
        report(.quotient(scaled, bottom), right, Mistake(.fractionScaling, hint, weight: 4))
        report(.quotient(.add([whole * top, bottom]), bottom), right, Mistake(.fractionScaling, hint, weight: 5))
    }

    /// `-2\frac{1}{3}` read as `-2+\frac{1}{3}`, also in `5-2\frac{1}{3}`
    func mixed(negative e: Expr, _ p: [Expr], _ report: Report) {
        guard let whole = p[0].rational, let part = p[1].rational else { return }
        report(Expr(part - whole), Expr(-part - whole), Mistake(.minusNotDistributed, "The minus holds for both parts of \(e.inline), the \(p[0].inline) and the \(p[1].inline).", weight: 6))
    }

    /// `6\frac{1}{4}-2\frac{3}{4}` and `1\frac{2}{3}+2\frac{2}{3}`, where a whole one is exchanged for a fraction.
    func mixed(terms all: [Expr], _ report: Report) {
        for (i, a) in all.enumerated() {
            // 3-1\frac{1}{4} = 2\frac{3}{4}
            if let n = a.rational, n.isInteger, n > .one {
                for (j, b) in all.enumerated() {
                    guard case .negative(.list(.mixed, let q)) = b, let y = q[0].rational, let g = q[1].rational, case .quotient(_, let bottom) = q[1] else { continue }
                    func with(_ value: Rational) -> Expr { .add(all.indices.filter { $0 != i && $0 != j }.map { all[$0] } + [Expr(value)]) }
                    let whole = Expr.list(.mixed, [Expr(n - .one), .quotient(bottom, bottom)])
                    report(with(n - y + .one - g), with(n - y - g), Mistake(.fractionScaling, "Exchange a whole one before you subtract \(q[1].inline): \(a.inline) is \(whole.inline).", weight: 7))
                }
            }
            guard case .list(.mixed, let p) = a, let x = p[0].rational, let f = p[1].rational else { continue }
            for (j, b) in all.enumerated() where j != i {
                let (isNegative, size) = b.unsigned
                guard case .list(.mixed, let q) = size, let y = q[0].rational, let g = q[1].rational else { continue }
                func note(_ wrong: Rational, _ right: Rational, _ hint: String) {
                    func with(_ value: Rational) -> Expr { .add(all.indices.filter { $0 != i && $0 != j }.map { all[$0] } + [Expr(value)]) }
                    report(with(wrong), with(right), Mistake(.fractionScaling, hint, weight: 6))
                }
                if !isNegative, j > i, f + g > .one {
                    note(x + y + f + g - .one, x + y + f + g, "The fractions add up to \(Expr(f + g).inline). That is one more whole to carry over.")
                } else if isNegative, g > f {
                    let hint = "\(q[1].inline) is more than \(p[1].inline), so exchange a whole one first: \(a.inline) is \(Expr.list(.mixed, [Expr(x - .one), exchanged(p[1])]).inline)."
                    note(x - y + g - f, x + f - y - g, hint)
                    note(x - y + f - g + .one, x + f - y - g, hint)
                }
            }
        }
    }

    /// `\frac{5}{4}` for `\frac{1}{4}`
    private func exchanged(_ part: Expr) -> Expr {
        guard case .quotient(let top, let bottom) = part, let a = top.rational, let b = bottom.rational else { return part }
        return .quotient(Expr(a + b), bottom)
    }

    /// `4\cdot 2\frac{1}{2}` and `2\frac{1}{2}\cdot 1\frac{1}{3}`, where whole numbers and fractions are taken apart.
    func mixed(_ all: [Expr], _ with: (Int, Int, Expr) -> Expr, _ report: Report) {
        for (i, a) in all.enumerated() {
            guard case .list(.mixed, let p) = a else { continue }
            for (j, b) in all.enumerated() where j != i {
                let right = with(i, j, .number((a.rational ?? .one) * (b.rational ?? .one)))
                if case .list(.mixed, let q) = b {
                    guard j > i else { continue }
                    report(with(i, j, p[0] * q[0] + p[1] * q[1]), right, Mistake(.partialDistribution, "Write mixed numbers as fractions before you multiply: \(a.inline) is \(Expr(a.rational ?? .one).inline), and \(b.inline) is \(Expr(b.rational ?? .one).inline).", weight: 6))
                } else if b.rational != nil {
                    report(with(i, j, p[0] * b + p[1]), right, Mistake(.partialDistribution, "\(b.inline) multiplies both parts of \(a.inline), the \(p[0].inline) and the \(p[1].inline).", weight: 6))
                }
            }
        }
    }

    /// `6\frac{1}{2}:2` and `6\frac{1}{2}:1\frac{1}{4}`
    func mixed(_ a: Expr, dividedBy b: Expr, _ report: Report) {
        guard let p = a.rational, let q = b.rational, let value = p.divided(by: q) else { return }
        let right = Expr(value)
        func improper(_ e: Expr) -> String { "\(e.inline) is \(Expr(e.rational ?? .one).inline)" }
        switch (a, b) {
        case (.list(.mixed, let x), .list(.mixed, let y)): report(x[0] / y[0] + x[1] / y[1], right, Mistake(.partialDistribution, "Write mixed numbers as fractions before you divide: \(improper(a)), and \(improper(b)).", weight: 6))
        case (.list(.mixed, let x), _): report(x[0] / b + x[1], right, Mistake(.partialDistribution, "Both parts of \(a.inline) are divided by \(b.inline), the \(x[0].inline) and the \(x[1].inline).", weight: 6))
        case (_, .list(.mixed, let y)): report(a / y[0] + y[1], right, Mistake(.partialDistribution, "Write the mixed number as a fraction before you divide: \(improper(b)).", weight: 6))
        default: break
        }
    }
}

extension Rational {
    /// `\frac{7}{2}` as `3\frac{1}{2}`
    var mixed: Expr {
        let size = self < .zero ? -self : self, whole = Rational(size.floor), rest = size - whole
        guard !whole.isZero, !rest.isZero else { return Expr(self) }
        let result = Expr.list(.mixed, [Expr(whole), Expr(rest)])
        return self < .zero ? .negative(result) : result
    }
}

extension Identity {
    /// `24:36:60 = 2:3:5`: every part is divided by the same number.
    func ratios(_ a: [Expr], _ b: [Expr], _ explains: Bool) -> Verdict {
        let pairs = zip(a, b).map { ($0, $1) }
        let verdicts = zip(pairs, pairs.dropFirst()).map { p, q in Compare.values(.product([p.0, q.1]), .product([q.0, p.1])) }
        if verdicts.allSatisfy(\.isEqual) { return .equal }
        // 100:5:2 = 20:2:1 may be divisions one after the other.
        if !verdicts.contains(.different) || Compare.values(Expr.list(.ratio, a).divided, Expr.list(.ratio, b).divided).isEqual { return .unknown }
        guard explains else { return .different(nil) }
        // The number that most parts are divided by.
        let scales = pairs.map { p in p.0.rational.flatMap { x in p.1.rational.flatMap { x.divided(by: $0) } } }
        guard let scale = scales.compactMap({ $0 }).max(by: { x, y in scales.filter { $0 == x }.count < scales.filter { $0 == y }.count }), scales.filter({ $0 == scale }).count > 1 || scales.count == 2,
              let odd = scales.firstIndex(where: { $0 != scale }), let one = scales.firstIndex(of: scale), !scale.isZero else {
            return .different(Diagnosis(mistake: Mistake(.fractionScaling, "In a ratio every part is multiplied or divided by the same number.", weight: 3)))
        }
        let isDown = scale > .one, factor = isDown ? scale : scale.inverse ?? scale
        let hint = "In a ratio every part is \(isDown ? "divided" : "multiplied") by the same number. From \(a[one].inline) to \(b[one].inline) that is \(Expr(factor).inline), but not from \(a[odd].inline) to \(b[odd].inline)."
        let right = Expr.list(.ratio, a.map { part in part.rational.flatMap { $0.divided(by: scale) }.map { Expr($0) } ?? part })
        return .different(Diagnosis(mistake: Mistake(.fractionScaling, hint, weight: 5), right: right))
    }
}

extension ExpressionDiagnosis {
    /// `200+19\% = 219`: the per cent are meant of the number in front.
    func addedPercent(_ old: Expr, _ new: Expr) -> Diagnosis? {
        guard old.variables.isEmpty, let whole = old.withAddedPercent else { return nil }
        guard old.terms.count == 2, let share = algebra.form(old.terms[0] * old.terms[1].unsigned.1)?.constant else {
            guard var found = explain(whole, new) else { return nil }
            found.right = found.right ?? algebra.form(whole).map(algebra.expr)
            return found
        }
        let (isNegative, size) = old.terms[1].unsigned, start = old.terms[0]
        let hint = "\(size.inline) of \(start.inline) is \(algebra.number(share).inline). \(isNegative ? "Take that away from" : "Add that to") \(start.inline)."
        return Diagnosis(mistake: Mistake(.percentage, hint, weight: 6), right: algebra.expr(algebra.form(whole) ?? Fraction(share)))
    }

    /// `17:5 = 3 R 1`, which is `3+\frac{1}{5}` here
    func remainder(_ old: Expr, _ new: Expr) -> Diagnosis? {
        guard case .quotient(let whole, let size) = old, case .sum(let parts) = new, parts.count == 2, case .quotient(let rest, size) = parts[1],
              let n = whole.int, let d = size.int, let q = parts[0].int, let r = rest.int, n > 0, d > 1, q >= 0, (0..<d).contains(r), abs(q) < 1_000_000 else { return nil }
        let hint = "Multiply back to check: $\(q)\\cdot \(d)+\(r)$ is $\(q * d + r)$, not $\(n)$."
        let right = algebra.style.hasRemainders ? "\(n / d)\\text{ R }\(n % d)" : Expr.add([Expr(n / d), .quotient(Expr(n % d), size)]).latex
        return Diagnosis(mistake: Mistake(.arithmetic, hint, weight: 6), correction: right)
    }
}
