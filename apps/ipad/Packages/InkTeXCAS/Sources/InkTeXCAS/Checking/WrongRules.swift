import Foundation

/// A rule or a calculation with a slip, all on one line: `\cos 2x = 2\sin^{2}x-1`, `x^{2}-5x+6 = (x-6)(x+1)`.
/// Some values of `x` fit into it, but nobody would pose it as an equation.
extension Judge {
    func isWrongRule(_ a: Expr, _ b: Expr, _ diagnosis: Diagnosis) -> Bool {
        let (kind, weight, count) = (diagnosis.mistake.kind, diagnosis.mistake.weight, a.variables.count)
        guard !a.usesCalculus, !b.usesCalculus, !a.hasOpenPart, !b.hasOpenPart, !a.hasMatrix, !b.hasMatrix else { return false }
        guard !b.variables.isEmpty else {
            // \cosh^{2}x+\sinh^{2}x = 1
            return kind == .trigIdentity && weight >= 6 && a.contains { if case .function(.cosh, _) = $0 { return true } else { return false } }
        }
        // Written out, and one number is wrong: only x = 0 fits, or nothing.
        if isWrittenOut(a, b) || isWrittenOut(b, a) {
            if count > 1 { return true }
            // x^{2}+5x+6 = (x+2)(x+4): one factor is right, so this was meant to be the factored form.
            if isWrittenOut(b, a), a.terms.count == 3, b.factors.contains(where: { factor in factor.terms.count == 2 && algebra.form(a / factor)?.bottom.isOne == true }) { return true }
            guard let f = algebra.form(a - b), let g = algebra.form(a), let h = algebra.form(b), f.bottom.isOne, g.top.terms.keys.contains(where: { $0.degree > 1 }) else { return false }
            if f.top.terms.count == 1 { return true }
            // (x+5)(x+2) = x^{2}+10x+7
            if diagnosis.isExplained, weight >= 6 { return true }
            // (x+2)^{3} = x^{3}+3x^{2}+6x+8: the first and the last term are right.
            let ends = [g, h].map { form in form.top.terms.sorted { $0.key.degree < $1.key.degree } }
            return ends[0].count > 2 && ends[0].first?.value == ends[1].first?.value && ends[0].last?.value == ends[1].last?.value
        }
        if isHalfFactored(a, b) || isPartlyFactored(a, b) || isWrongSquare(a, b) { return true }
        guard diagnosis.isExplained else { return false }
        // (x-2)^{2} = x^{2}-4 and x(x+1) = x^{2}+1 hold for one value, but whoever poses an equation hardly hits on just these terms.
        if count == 1, weight >= 5, [.powerOfSum, .partialDistribution].contains(kind), isTermwise(a, b) { return true }
        if a.terms.count == 1, b.terms.count == 1 {
            // 2x\cdot 5x = 10x
            let factors = a.factors, letters = factors.compactMap { factor -> String? in if case .power(let base, _) = factor { return base.name } else { return factor.name } }
            if factors.count == letters.count + factors.filter({ $0.rational != nil }).count, Set(letters).count < letters.count, let f = algebra.form(a), let g = algebra.form(b), g.bottom.isOne, g.top.terms.count == 1, f.top.terms.first?.value == g.top.terms.first?.value { return true }
            // x\cdot x = 2x
            if factors.count > 1, Set(factors).count == 1, factors[0].name != nil, b == .product([Expr(factors.count), factors[0]]) { return true }
        }
        // x^{2}+x^{3} = x^{5}
        if kind == .unlikeTerms, b.terms.count == 1, a.terms.count == 2, ([b] + a.terms).allSatisfy({ if case .power(let x, let n) = $0.unsigned.1 { return x.name != nil && n.rational != nil } else { return false } }) { return true }
        if count > 1 { return weight >= 4 && Self.rules.contains(kind) }
        // \ln(e^{x}+1) = x+1
        if kind == .logCancel, weight >= 6 { return true }
        guard kind == .trigIdentity, weight >= 3 || b.isOneFraction else { return false }
        // \sin(-x) = \sin x, \cos(\pi-x) = \cos x, but \sin\left(\frac{\pi}{2}-x\right) = \sin x may be an equation.
        if case .function(let name, let u) = a {
            if u.unsigned.isNegative { return true }
            if u.terms.count == 2, b.terms.count == 1, let turn = u.terms.first(where: { $0.variables.isEmpty }) { return algebra.form(turn / .constant(.pi))?.constant?.isInteger == true }
            // \tan x = \frac{\cos x}{\sin x}, \cos 2x = 1+2\sin^{2}x, but \sin 2x = \cos^{2}x-\sin^{2}x may be an equation.
            // \tan x = \frac{1}{\tan x}
            if case .quotient(.one, a) = b { return false }
            return b.isOneFraction || name != .sin && b.terms.count > 1
        }
        // 1-\cos^{2}x = \sin x may be an equation for \sin x.
        return a.terms.count > 1 && Compare.values(b * b, a) != .equal
    }

    /// `ab+ac = a(b+ac)`, `x^{2}+5x = x(x+5x)`: a factor in front of the brackets, and one term inside was not divided by it.
    private func isHalfFactored(_ a: Expr, _ b: Expr) -> Bool {
        guard a.terms.count > 1, b.terms.count == 1, !b.unsigned.isNegative, case let sums = b.factors.filter({ $0.terms.count > 1 }), sums.count == 1, sums[0].terms.count == a.terms.count, !b.isFractional else { return false }
        let front = Expr.times(b.factors.filter { $0.terms.count == 1 }), pairs = zip(a.terms, sums[0].terms)
        // 6x+9 = 3(2x+9) may be posed as an equation without a solution.
        guard !front.variables.isEmpty, a.terms.allSatisfy({ algebra.form($0)?.top.terms.count == 1 }) else { return false }
        let kept = pairs.filter { $0 == $1 }.count
        return kept > 0 && kept < a.terms.count && pairs.allSatisfy { $0 == $1 || algebra.form($0) == algebra.form(front * $1) }
    }

    /// `(x-2)^{2} = x^{2}-4`, `x(x+1) = x^{2}+1`: the first and the last term are there but for the sign, and the rest is missing.
    private func isTermwise(_ a: Expr, _ b: Expr) -> Bool {
        guard a.terms.count == 1, b.terms.count == 2, !b.contains(where: { if case .product(let all) = $0 { return all.contains { $0.terms.count > 1 } } else { return false } }) else { return false }
        if case .power(let base, let n) = a.unsigned.1 {
            guard base.terms.count == 2, let n = n.int, (2...4).contains(n), let f = algebra.form(a), let g = algebra.form(b), f.bottom.isOne, g.bottom.isOne else { return false }
            let ends = [f, g].map { form in form.top.terms.sorted { $0.key.degree < $1.key.degree }.map(\.value) }
            return ends[0].count == n + 1 && ends[1].count == 2 && ends[0].first?.magnitude == ends[1].first?.magnitude && ends[0].last == ends[1].last
        }
        let sums = a.factors.filter { $0.terms.count > 1 }
        return sums.count == 1 && sums[0].terms.count == 2 && a.factors.contains { !$0.variables.isEmpty && $0.terms.count == 1 }
    }

    /// `x^{2}-9 = (x-3)(x-3)`, `x^{2}-4 = (x-2)^{2}`: one factor is right, and the other one only has the wrong sign.
    private func isWrongSquare(_ a: Expr, _ b: Expr) -> Bool {
        guard a.variables.count == 1, a.terms.count == 2, b.terms.count == 1, let f = algebra.form(a), let g = algebra.form(b), f.bottom.isOne, g.bottom.isOne, f.top.terms.count == 2, g.top.terms.count == 3 else { return false }
        let factors = b.factors.flatMap { factor -> [Expr] in if case .power(let base, .two) = factor { return [base, base] } else { return [factor] } }
        guard factors.count == 2, factors.allSatisfy({ $0.terms.count == 2 }), factors.contains(where: { algebra.form(.quotient(a, $0))?.bottom.isOne == true }) else { return false }
        let ends = [f, g].map { form in form.top.terms.sorted { $0.key.degree < $1.key.degree }.map(\.value) }
        return ends[0].last == ends[1].last && ends[0].first?.magnitude == ends[1].first?.magnitude
    }

    /// `2x^{2}y-6xy^{2} = 2xy(x-3)`: one term in the brackets is right, and the others lack a letter or a number.
    /// `x^{3}-8 = (x-2)(x^{2}+4x+4)`: one factor is right, and the other one starts and ends as it should.
    private func isPartlyFactored(_ a: Expr, _ b: Expr) -> Bool {
        guard a.terms.count > 1, a.terms.count < 5, b.terms.count == 1, !b.isFractional, let whole = algebra.form(a), whole.bottom.isOne, whole.top.terms.count == a.terms.count else { return false }
        let sums = b.factors.filter { $0.terms.count > 1 }, front = Expr.times(b.factors.filter { $0.terms.count == 1 })
        if a.variables.count > 1, sums.count == 1, !front.variables.isEmpty, sums[0].terms.count == a.terms.count {
            let ratios = zip(a.terms, sums[0].terms).map { algebra.form(.quotient($0, front * $1)) }
            return ratios.contains { $0?.constant?.isOne == true } && ratios.allSatisfy { $0?.top.terms.count == 1 && $0?.bottom.terms.count == 1 }
        }
        // x^{3}-8 = (x-2)(x^{2}+x+4) may be an equation, but nobody poses one in which so much agrees by chance.
        guard a.terms.count == 2, sums.count == 2, a.variables == b.variables, let i = sums.firstIndex(where: { $0.terms.count == 2 && algebra.form(.quotient(a, front * $0))?.bottom.isOne == true }),
              let right = algebra.form(.quotient(a, front * sums[i])), right.top.terms.count > 2, let written = algebra.form(sums[1 - i]) else { return false }
        func ends(_ p: Poly) -> [Rational?] {
            let sorted = p.terms.sorted { $0.key.degree < $1.key.degree }
            return [sorted.first?.value, sorted.last?.value]
        }
        return a.variables.count == 1 && Set(written.top.terms.keys).isSubset(of: right.top.terms.keys) && ends(written.top) == ends(right.top) && written.top.leading.key == right.top.leading.key
    }

    /// `a` has brackets, and `b` has the same terms as `a` multiplied out, but for signs and numbers.
    private func isWrittenOut(_ a: Expr, _ b: Expr) -> Bool {
        let brackets = a.factors.reduce(0) { count, factor in
            if case .power(let base, let n) = factor { return count + (base.terms.count > 1 ? n.int ?? 0 : 0) }
            return count + (factor.terms.count > 1 ? 1 : 0)
        }
        guard a.terms.count == 1, b.terms.count > 1, brackets > 1, !b.contains(where: { if case .product(let all) = $0 { return all.contains { $0.terms.count > 1 } } else { return false } }),
              let f = algebra.form(a), let g = algebra.form(b), f.bottom.isOne, g.bottom.isOne else { return false }
        return Set(g.top.terms.keys) == Set(f.top.terms.keys)
    }

    private static let rules: Set<MistakeKind> = [
        .trigIdentity, .fractionScaling, .addedFractions, .negativeExponent, .multipliedExponents, .addedExponents, .powerOfProduct, .partialDistribution, .logOfProduct, .logOfSum, .logQuotient, .logOfPower, .logCancel, .counting,
    ]
}
