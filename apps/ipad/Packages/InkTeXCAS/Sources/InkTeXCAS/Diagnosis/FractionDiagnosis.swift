import Foundation

/// Fractions that got another denominator, but not the numerator that goes with it: `\frac{2}{5} = \frac{8}{10}`.
struct FractionDiagnosis {
    let algebra: Algebra

    func explain(_ old: Expr, _ new: Expr) -> Mistake? {
        // y = Ax+B and y = \frac{x-1}{2}: the constants were found meanwhile.
        guard old.variables == new.variables, !old.hasDecimals, !new.hasDecimals, !old.contains(where: { $0.percentage != nil }), !new.contains(where: { $0.percentage != nil }), !old.contains(where: { if case .function(.factorial, _) = $0 { return true } else { return false } }) else { return nil }
        if let a = parts(old), let b = parts(new), a.isNegative == b.isNegative, let mistake = scaled(a, b, old, new) { return mistake }
        if let mistake = oneRow(old, new) { return mistake }
        guard case .sum(let all) = old, all.count < 6 else { return nil }
        if let whole = parts(new) { return together(all, whole) ?? misplaced(old, all, whole) ?? numerator(all, whole) }
        guard case .sum(let others) = new, others.count == all.count else { return nil }
        for (a, b) in zip(all, others) where algebra.form(a) != algebra.form(b) { return explain(a, b) ?? asFraction(a, b) }
        return nil
    }

    /// `\frac{2}{5}\cdot\frac{3}{4} = \frac{5}{20}`: the denominator is right, and the numerator is not.
    private func oneRow(_ old: Expr, _ new: Expr) -> Mistake? {
        guard case .quotient(let top, let bottom) = new.unsigned.1, old.size(limit: 40) < 30 else { return nil }
        var isPlain = false
        let isProduct = { if case .product = old.unsigned.1 { return !old.variables.isEmpty } else { return false } }()
        if case .quotient(let above, let below) = old.unsigned.1, !above.hasFraction, !below.hasFraction {
            // \frac{3-\sqrt{9+7}}{2}: one part of the numerator says more.
            if old.variables.isEmpty, above.terms.count > 1 { return nil }
            isPlain = true
        }
        let terms = old.terms.map { (isNegative: $0.unsigned.isNegative, parts: Self.row($0.unsigned.1)) }, below = terms[0].parts.bottom
        guard !below.isOne, terms.allSatisfy({ $0.parts.bottom == below }) else { return nil }
        let above = Expr.total(terms.flatMap { $0.isNegative ? [$0.parts.top.negated] : $0.parts.top.terms })
        let isRight = (top: algebra.form(above) == algebra.form(new.unsigned.isNegative ? top.negated : top), bottom: algebra.form(below) == algebra.form(bottom))
        func text(_ name: String, _ sum: Expr, _ written: Expr) -> Mistake? {
            let isNegative = sum.terms.count == 1 && sum.unsigned.isNegative, sum = isNegative ? sum.unsigned.1 : sum, written = isNegative == (name == "numerator" && new.unsigned.isNegative) ? written : written.negated
            let right = short(sum)
            // -4\pm\sqrt{-36}: the root of a negative number has its own hint.
            guard sum.terms.count > 1 || sum.factors.count > 1, right != sum, right.isComplex == sum.isComplex else { return nil }
            return Mistake(.arithmetic, "The \(name) is $\(sum.latex)=\(right.latex)$, not \(short(written).inline).", weight: isProduct ? 4 : isPlain && !old.variables.isEmpty ? 2 : 3)
        }
        return isRight.bottom && !isRight.top ? text("numerator", above, top) : isRight.top && !isRight.bottom ? text("denominator", below, bottom) : nil
    }

    /// `2x\cdot x` over `3\cdot 5` for `\frac{2x}{3}\cdot\frac{x}{5}`, with the factors as they stand.
    private static func row(_ e: Expr) -> (top: Expr, bottom: Expr) {
        func times(_ all: [Expr]) -> Expr {
            let rest = all.filter { !$0.isOne }
            return rest.count > 1 ? .product(rest) : rest.first ?? .one
        }
        switch e {
        case .quotient(let a, let b):
            let (p, q) = a.inOneFraction, (r, s) = b.inOneFraction
            return (times([p, s]), times([q, r]))
        case .product(let all): return (times(all.map(\.inOneFraction.top)), times(all.map(\.inOneFraction.bottom)))
        default: return (e, .one)
        }
    }

    private typealias Parts = (isNegative: Bool, top: Expr, bottom: Expr)

    private func parts(_ e: Expr) -> Parts? {
        let (isNegative, size) = e.unsigned
        guard case .quotient(let a, let b) = size, !b.hasFraction else { return nil }
        // \frac{\frac{1}{x}\cdot x-\ln x}{x^{2}}
        let top = a.hasFraction ? short(a) : a
        return top.hasFraction ? nil : (isNegative, top, b)
    }

    /// `a/b` if it is a whole number or a polynomial with whole numbers.
    private func factor(_ a: Expr, over b: Expr) -> Expr? {
        if b.isOne, a.isPolynomialLike { return a }
        guard let f = algebra.form(.quotient(a, b)), f.isPolynomial, !f.isZero, f.top.content.isInteger else { return nil }
        return algebra.expr(f)
    }

    private func short(_ e: Expr) -> Expr { algebra.form(e).map(algebra.expr) ?? e }

    /// One fraction and the next.
    private func scaled(_ a: Parts, _ b: Parts, _ old: Expr, _ new: Expr) -> Mistake? {
        // \frac{ab+ac}{ad} = \frac{b+c}{ad}
        let isSame = short(a.bottom) == short(b.bottom), isOneSided = isSame && factor(a.top, over: b.top).map { !$0.isOne && factor(a.bottom, over: $0) != nil } == true
        // \frac{9^{2}}{3^{3}} = \frac{3^{2}}{3^{3}}: only the numerator was written in another way.
        if isSame, a.top.variables.isEmpty, a.top.rational == nil, !b.top.factors.allSatisfy(a.top.factors.contains) { return nil }
        // \frac{3-6}{s-4}: letters were crossed out.
        if b.top.terms.count > 1, b.top.variables.isEmpty, !a.top.variables.isEmpty { return nil }
        guard !isSame || isOneSided, !b.bottom.isOne, new.unsigned.1.percentage == nil, old.size(limit: 60) < 50, new.size(limit: 60) < 50 else { return nil }
        // \frac{1}{\tan x} = \frac{\sin x}{\cos x}: other functions, so nothing was multiplied.
        guard old.functions == new.functions else { return nil }
        let isShort = old.size(limit: 30) < 24 && new.size(limit: 30) < 24, start = isShort ? "From \(old.unsigned.1.inline) to \(new.unsigned.1.inline), the " : "The "
        func both(_ one: String, _ k: Expr, _ other: String, _ right: Expr, _ written: Expr, _ start: Expr, _ verb: String) -> Mistake {
            let isUntouched = short(start) == short(written), result = isUntouched ? "" : ": it becomes \(right.inline), not \(short(written).inline)"
            return Mistake(.fractionScaling, start_(one) + "\(verb) by \(k.inline), so the \(other) has to be \(verb) by \(k.inline) as well\(result).", weight: 4)
        }
        func start_(_ part: String) -> String { start + part + " is " }
        func different(_ p: Expr, _ q: Expr, _ verb: String) -> Mistake {
            Mistake(.fractionScaling, start + "numerator is \(verb) by \(p.inline) and the denominator by \(q.inline). Both need the same \(p.variables.isEmpty && q.variables.isEmpty ? "number" : "factor").", weight: 4)
        }
        // \frac{0+1}{0-2} = \frac{1}{2}: only the sign is wrong.
        if new.variables.isEmpty, factor(b.bottom, over: a.bottom) == -1 || factor(b.top, over: a.top) == -1 { return nil }
        // \frac{6}{\sqrt{3}} = \frac{6\sqrt{3}}{9}
        if a.bottom.variables.isEmpty, a.bottom.rational == nil, let m = factor(b.top, over: a.top), m.rational == nil {
            let isPlain = a.bottom.terms.count == 1 && m.terms.count == 1, product = isPlain ? a.bottom.latex + "\\cdot " + m.latex : Expr.product([a.bottom, m]).latex
            return Mistake(.fractionScaling, "The numerator is multiplied by \(m.inline), so the denominator becomes $\(product)=\(short(.product([a.bottom, m])).latex)$, not \(short(b.bottom).inline).", weight: 5)
        }
        if let k = factor(b.bottom, over: a.bottom), !k.isOne {
            if let m = factor(b.top, over: a.top), !m.isOne { return different(m, k, "multiplied") }
            return both("denominator", k, "numerator", short(a.top * k), b.top, a.top, "multiplied")
        }
        if let k = factor(a.bottom, over: b.bottom), !k.isOne {
            if let m = factor(a.top, over: b.top), !m.isOne { return different(m, k, "divided") }
            guard factor(a.top, over: k) != nil || algebra.form(a.top) == algebra.form(b.top) else { return nil }
            return both("denominator", k, "numerator", short(a.top / k), b.top, a.top, "divided")
        }
        if let k = factor(a.top, over: b.top), !k.isOne, factor(a.bottom, over: k) != nil { return both("numerator", k, "denominator", short(a.bottom / k), b.bottom, a.bottom, "divided") }
        if let k = factor(b.top, over: a.top), !k.isOne, isNearly(b.bottom, a.bottom, times: k) { return both("numerator", k, "denominator", short(a.bottom * k), b.bottom, a.bottom, "multiplied") }
        return nil
    }

    /// Whether `written` can be a try at `sum` times `k`: `b+3` or `3b+c` for `3(b+c)`. In `\frac{a}{1-q} = \frac{3a}{1+q}` nothing was multiplied, it is an equation for `q`.
    private func isNearly(_ written: Expr, _ sum: Expr, times k: Expr) -> Bool {
        // \frac{2}{3-x} = \frac{2(3+x)}{9+x^{2}}
        if !k.variables.isEmpty, let whole = algebra.form(sum * k), let own = algebra.form(written), whole.isPolynomial, own.isPolynomial, Set(whole.top.terms.keys) == Set(own.top.terms.keys) { return true }
        let before = sum.terms.map(short), after = written.terms.map(short)
        guard before.count > 1, after.count > 1, algebra.form(written) != algebra.form(sum + k) else { return true }
        return before.contains { after.contains(short($0 * k)) } || before.allSatisfy(after.contains)
    }

    /// `\frac{2}{3}+\frac{1}{4} = \frac{8+1}{12}`: the terms of the numerator belong to the fractions above.
    private func together(_ all: [Expr], _ whole: Parts) -> Mistake? {
        if let mistake = turned(all, whole) { return mistake }
        guard !whole.isNegative, whole.top.terms.count == all.count, whole.bottom.size(limit: 12) < 10 else { return nil }
        for (term, written) in zip(all, whole.top.terms) {
            let (isNegative, size) = term.unsigned
            var (top, bottom) = (size, Expr.one)
            if let parts = self.parts(size) { (top, bottom) = (parts.top, parts.bottom) } else if size.hasFraction { return nil }
            guard let k = factor(whole.bottom, over: bottom) else { return nil }
            let right = isNegative ? (top * k).negated : top * k
            if algebra.form(right) == algebra.form(written) { continue }
            // \frac{3}{x}-\frac{2}{x^{2}} = \frac{3x-2x}{x^{2}}
            if k.isOne, !bottom.isOne, factor(written, over: right) != nil, algebra.form(right) != algebra.form(written.negated) {
                return Mistake(.fractionScaling, "\(size.inline) already has the denominator \(whole.bottom.inline), so its numerator stays \(short(top).inline).", weight: 5)
            }
            guard algebra.form(right) != algebra.form(written.negated), !k.isOne else { return nil }
            // \frac{3}{x+1}+\frac{2}{x-1} = \frac{5x-3}{x^{2}-1}: the 5x comes from both of them.
            let result = Expr.quotient(top.isOne ? k : short(top * k), whole.bottom), isUntouched = short(top) == short(written.unsigned.1)
            guard isUntouched || written.isProductOfSums || short(right).terms.count == 1 else { return nil }
            let why = isUntouched ? ": multiply its numerator by \(k.inline) as well" : ", not \(Expr.quotient(short(written.unsigned.1), whole.bottom).inline)"
            return Mistake(.fractionScaling, "With the denominator \(whole.bottom.inline), \(size.inline) becomes \(result.inline)\(why).", weight: 5)
        }
        return nil
    }

    /// `\frac{a}{b}+\frac{c}{d} = \frac{ad+bc}{b+d}`: the numerator is right, but for another denominator.
    private func misplaced(_ old: Expr, _ all: [Expr], _ whole: Parts) -> Mistake? {
        var bottoms: [Expr] = []
        for bottom in all.compactMap({ parts($0.unsigned.1)?.bottom }) where !bottoms.contains(bottom) { bottoms.append(bottom) }
        guard bottoms.count > 1, let value = algebra.form(old), !value.isZero, let top = algebra.form(whole.isNegative ? whole.top.negated : whole.top), let needed = try? algebra.divide(top, value), needed != algebra.form(whole.bottom) else { return nil }
        // \frac{3}{4}-\frac{2}{3} = \frac{1}{7}: there the numerators were subtracted as they stand.
        let tops = all.map { term in parts(term.unsigned.1).map { term.unsigned.isNegative ? $0.top.negated : $0.top } ?? term }
        guard algebra.form(.sum(tops)) != top, let right = ([.times(bottoms)] + bottoms + [short(.list(.lcm, bottoms))]).first(where: { algebra.form($0) == needed }), bottoms.allSatisfy({ factor(right, over: $0) != nil }) else { return nil }
        return Mistake(.addedFractions, "The numerator \(whole.top.inline) belongs to the denominator \(right.rational == nil ? right.inline : short(right).inline), not to \(whole.bottom.inline).", weight: 5)
    }

    /// `x+\frac{1}{x} = \frac{x^{2}}{x}`: the denominator is right, and the numerator is not.
    private func numerator(_ all: [Expr], _ whole: Parts) -> Mistake? {
        guard whole.bottom.size(limit: 12) < 10, let tops = tops(all, over: whole.bottom) else { return nil }
        let sum = Expr.total(tops.flatMap { $0.unsigned.isNegative ? [$0] : $0.terms }), right = short(sum), written = whole.isNegative ? whole.top.negated : whole.top
        guard sum.size(limit: 30) < 24, algebra.form(sum) != algebra.form(written), !right.isZero else { return nil }
        let all = right.latex == sum.latex ? sum.latex : "\(sum.latex)=\(right.latex)"
        return Mistake(.fractionScaling, "With the denominator \(whole.bottom.inline), the numerator is $\(all)$, not \(written.inline).", weight: 2)
    }

    /// The numerators over one denominator, with their signs.
    private func tops(_ all: [Expr], over whole: Expr) -> [Expr]? {
        var tops: [Expr] = []
        for term in all {
            let (isNegative, size) = term.unsigned
            var (top, bottom) = (size, Expr.one)
            if let parts = self.parts(size) { (top, bottom) = (parts.top, parts.bottom) } else if size.hasFraction { return nil }
            guard let k = factor(whole, over: bottom) else { return nil }
            let product = short(top * k)
            tops.append(isNegative ? .negative(product) : product)
        }
        return tops
    }

    /// `\frac{1}{x}-\frac{1}{x+2} = \frac{x+2+x}{x(x+2)}`: one of the numerators got the wrong sign.
    private func turned(_ all: [Expr], _ whole: Parts) -> Mistake? {
        guard let written = algebra.form(whole.isNegative ? whole.top.negated : whole.top), let tops = tops(all, over: whole.bottom) else { return nil }
        guard let i = tops.indices.first(where: { i in all[i].unsigned.isNegative && algebra.form(.sum(tops.indices.map { $0 == i ? tops[$0].negated : tops[$0] })) == written }) else { return nil }
        let shown = Expr.total(tops.flatMap { $0.unsigned.isNegative ? [$0] : $0.terms })
        return Mistake(.wrongSign, "\(all[i].unsigned.1.inline) is subtracted, so the numerator is \(shown.inline).", weight: 6)
    }

    /// `2+\frac{1}{3} = \frac{2}{3}+\frac{1}{3}`
    private func asFraction(_ a: Expr, _ b: Expr) -> Mistake? {
        guard !a.hasFraction, let parts = self.parts(b), parts.isNegative == a.unsigned.isNegative, !a.variables.isEmpty || a.rational != nil else { return nil }
        let size = a.unsigned.1
        return Mistake(.fractionScaling, "With the denominator \(parts.bottom.inline), \(size.inline) is \(Expr.quotient(short(size * parts.bottom), parts.bottom).inline), not \(b.unsigned.1.inline).", weight: 4)
    }
}

extension Expr {
    var functions: Set<MathFunction> { children.reduce(into: { if case .function(let name, _) = self { return [name] } else { return [] } }()) { $0.formUnion($1.functions) } }
}

private extension Expr {
}

extension Expr {
    var hasFraction: Bool { contains { if case .quotient = $0 { return true } else { return $0.rational.map { !$0.isInteger } ?? false } } }
}
