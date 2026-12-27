import Foundation

/// Slips in working out a sum: `3\sum_{k=1}^{n}a`
struct SeriesDiagnosis {
    let algebra: Algebra
    let budget: Budget
    let old: Expr
    /// What stands in front of the sum.
    let front: Expr
    /// The term, its index, and the bounds.
    let a: Expr, k: String, from: Expr, to: Expr

    init?(_ old: Expr, algebra: Algebra, budget: Budget) {
        guard let (front, a, k, from, to) = old.series(), !old.hasIntegral else { return nil }
        (self.algebra, self.budget, self.old, self.front, self.a, self.k, self.from, self.to) = (algebra, budget, old, front, a, k, from, to)
    }

    func explain(_ new: Expr) -> Diagnosis? {
        if to == .infinity { return function(new) ?? geometric(new) ?? telescoped() }
        guard let start = from.int else { return nil }
        if let end = to.int, end >= start { return end - start < 60 ? listed(new, start, end) ?? split(new, Expr(end - start + 1)) : split(new, Expr(end - start + 1)) }
        return to.variables.isEmpty ? nil : split(new, tidy(to - from + .one)) ?? telescoped() ?? tried(new, start)
    }

    private func tidy(_ e: Expr) -> Expr { algebra.form(e).map(algebra.expr) ?? e }
    private func isSame(_ a: Expr, _ b: Expr) -> Bool { budget.check() && Compare.values(a, b).isEqual }
    private func sum(_ a: Expr) -> Expr { .series(a, by: k, from: from, to: to, isProduct: false) }
    private func term(_ i: Int) -> Expr { a.replacing(k, with: Expr(i)) }

    // MARK: Written terms

    /// `\sum(\frac{1}{k}-\frac{1}{k+1})`
    private func telescoped() -> Diagnosis? {
        guard a.terms.count == 2, a.terms[0].depends(on: k), [1, 2, -1, -2].contains(where: { isSame(a.terms[0].replacing(k, with: .variable(k) + Expr($0)), a.terms[1].negated) }) else { return nil }
        return Diagnosis(mistake: Mistake(.series, "Write out the first terms and the last ones: they cancel in pairs. Look at what is left at the start and at the end.", weight: 5))
    }

    /// `\sum_{k=1}^{3}k^{2} = 1+4+6`
    private func listed(_ new: Expr, _ start: Int, _ end: Int) -> Diagnosis? {
        guard k != Expr.dots else { return nil }
        let (isNegative, whole) = new.unsigned
        var own = new.terms
        // 3(1+4+6)
        if !front.isOne {
            guard whole.factors.count > 1, let bracket = whole.factors.first(where: { $0.terms.count > 1 }), isSame(.divide(isNegative ? new : whole, bracket), front) else { return nil }
            own = bracket.terms
        }
        guard own.count > 2 || own.count == 2 && end - start < 3, own.count < 14, !own.contains(where: \.usesCalculus) else { return nil }
        let right = (start...end).map(term), values = right.map(tidy), written = own.map(tidy)
        // 5+7+9 for 5+7+8, and 2\cdot 1+3+\cdots for the same in full
        let isWorkedOut = own.allSatisfy { $0.steps < 2 }
        func diagnosis(_ hint: String) -> Diagnosis {
            let list = Expr.total(isWorkedOut ? values : right.map(listing)), correct = front.isOne ? list : front * list
            return Diagnosis(mistake: Mistake(.series, hint, weight: 6), correction: right.count < 9 ? correct.latex : nil, right: correct)
        }
        // What is left once the terms that fit are gone
        var missing = Array(values.indices), extra = Array(written.indices)
        for i in written.indices {
            guard let match = missing.first(where: { values[$0] == written[i] }) else { continue }
            missing.removeAll { $0 == match }
            extra.removeAll { $0 == i }
        }
        guard missing.count + extra.count > 0, missing.count < values.count else { return nil }
        func value(_ i: Int) -> String { "$\(k)=\(start + i)$" }
        if extra.isEmpty, missing.count == 1 {
            let place = missing[0] == 0 ? "The sum starts at \(value(0)), so the first term is" : missing[0] == values.count - 1 ? "The sum goes up to \(value(missing[0])), so the last term is" : "The term for \(value(missing[0])) is missing:"
            return diagnosis("\(place) \(calculated(right[missing[0]], values[missing[0]])).")
        }
        if missing.isEmpty, extra.count == 1 {
            let isBefore = written[extra[0]] == tidy(term(start - 1)) && extra[0] == 0
            guard isBefore || written[extra[0]] == tidy(term(end + 1)) else { return diagnosis("The sum has \(values.count) terms, from $\(k)=\(start)$ to $\(k)=\(end)$. Here is one too many.") }
            return diagnosis(isBefore ? "The sum starts at \(value(0)), not at $\(k)=\(start - 1)$." : "The last term is the one for $\(k)=\(end)$, not for $\(k)=\(end + 1)$.")
        }
        // Every index is one too small or one too large.
        for shift in [-1, 1] where own.count == values.count && written.indices.allSatisfy({ written[$0] == tidy(term(start + $0 + shift)) }) { return diagnosis("The sum starts at \(value(0)), not at $\(k)=\(start + shift)$.") }
        guard own.count == values.count, let i = written.indices.first(where: { written[$0] != values[$0] }), extra.contains(i) || extra.count == 1 else { return nil }
        let place = extra.count == 1 && missing.count == 1 ? missing[0] : i, wrong = extra.count == 1 ? own[extra[0]] : own[i]
        return diagnosis("For \(value(place)) the term is \(calculated(right[place], values[place])), not \(wrong.inline).")
    }

    /// `2^{3}=8`
    private func calculated(_ e: Expr, _ value: Expr) -> String {
        e == value || e.steps == 0 || e.latex == value.latex ? value.inline : "$\(e.latex)=\(value.latex)$"
    }

    private func listing(_ e: Expr) -> Expr { e.steps < 2 ? tidy(e) : e }

    // MARK: Rules for sums

    /// `\sum k^{2} = (\sum k)^{2}`, `\sum(k+3) = \sum k+3`
    private func split(_ new: Expr, _ count: Expr) -> Diagnosis? {
        func diagnosis(_ hint: String) -> Diagnosis { Diagnosis(mistake: Mistake(.series, hint, weight: 5)) }
        func gives(_ wrong: Expr) -> Bool { isSame(front * wrong, new) }
        let shown = count.inline, isPlain = k != Expr.dots
        guard a.depends(on: k) else {
            if gives(a) { return diagnosis("Here \(a.inline) is added \(count.int.map { "\($0) times" } ?? "\(shown) times"), once for every $\(k)$.") }
            if gives(a * to), !count.isOne, count != to { return diagnosis("From $\(k)=\(from.latex)$ to $\(k)=\(to.latex)$ there are \(shown) terms, not \(to.inline).") }
            return nil
        }
        let parts = a.terms, constants = parts.filter { !$0.depends(on: k) }
        if !constants.isEmpty, constants.count < parts.count {
            let c = Expr.add(constants), rest = Expr.add(parts.filter { $0.depends(on: k) })
            if gives(sum(rest) + c) { return diagnosis("The \(tidy(c).inline) stands in every term, so it counts \(shown) times.") }
            if count != to, gives(sum(rest) + c * to) { return diagnosis("From $\(k)=\(from.latex)$ to $\(k)=\(to.latex)$ there are \(shown) terms, so the \(tidy(c).inline) counts \(shown) times.") }
            if gives(sum(rest)) { return diagnosis("The \(tidy(c).inline) in every term is missing. It counts \(shown) times.") }
        }
        if case .power(let base, let n) = a, n.int.map({ $0 > 1 }) == true, gives(.power(sum(base), n)) {
            return diagnosis("Take the power of every term first, then add: the sum of \(n == .two ? "squares" : "powers") is not the \(n == .two ? "square" : "power") of the sum.")
        }
        let factors = a.factors.filter { $0.depends(on: k) }
        if factors.count == 2, isPlain, gives(sum(factors[0]) * sum(factors[1]) * .multiply(a.factors.filter { !$0.depends(on: k) })) { return diagnosis("Multiply in every term first, then add: a sum of products is not the product of the sums.") }
        let fixed = a.factors.filter { !$0.depends(on: k) }
        if !fixed.isEmpty, isPlain, gives(sum(.multiply(factors))) { return diagnosis("The factor \(Expr.multiply(fixed).inline) is lost. It stays in front of the sum.") }
        return nil
    }

    /// A formula that is wrong for small n: `\sum_{k=1}^{n}k = \frac{n^{2}}{2}`
    private func tried(_ new: Expr, _ start: Int) -> Diagnosis? {
        guard case let names = to.variables, names.count == 1, let n = names.first, !new.usesCalculus else { return nil }
        func terms(for i: Int) -> [Expr]? {
            guard let end = algebra.form(to.replacing(n, with: Expr(i)))?.constant?.int, end >= start, end - start < 6 else { return nil }
            return (start...end).map { listing(term($0).replacing(n, with: Expr(i))) }
        }
        /// `\sum_{k=0}^{n-1}\cos^{2}\frac{2\pi k}{n} = \frac{n}{2}` is right from `n=3` on.
        func holds(for i: Int) -> Bool { terms(for: i).map { Compare.values(front.replacing(n, with: Expr(i)) * .add($0), new.replacing(n, with: Expr(i))).isEqual } == true }
        for i in 1...4 {
            guard let terms = terms(for: i) else { continue }
            let right = tidy(front * .add(terms)).replacing(n, with: Expr(i)), own = tidy(new.replacing(n, with: Expr(i)))
            guard !own.usesCalculus, !own.isInfinite, Compare.values(right, own) == .different else { continue }
            if (3...5).allSatisfy(holds) { return nil }
            let written = front.isOne ? Expr.total(terms) : front.replacing(n, with: Expr(i)) * .total(terms), isPlain = written == right || terms.count == 1 || !right.variables.isEmpty && right.terms.count >= terms.count
            return Diagnosis(mistake: Mistake(.series, "Try $\(n)=\(i)$: the sum is $\(terms.count == 1 ? right.latex : isPlain ? written.latex : written.latex + "=" + right.latex)$, but this gives \(own.inline).", weight: 5), correction: progression?.latex)
        }
        return nil
    }

    /// `\frac{1-q^{n+1}}{1-q}` for `\sum_{k=0}^{n}q^{k}`
    private var progression: Expr? {
        guard front.isOne, let f = algebra.form(.divide(a.replacing(k, with: .variable(k) + .one), a)), case let r = algebra.expr(f), !r.depends(on: k), !r.isOne else { return nil }
        let first = a.replacing(k, with: from).neat, next = a.replacing(k, with: tidy(to + .one)).neat
        return r == .two ? next - first : .quotient((first - next).neat, (.one - r).neat)
    }

    // MARK: Infinite sums

    private func geometric(_ new: Expr) -> Diagnosis? {
        guard let first = algebra.form(front * a.replacing(k, with: from)), let f = algebra.form(.divide(a.replacing(k, with: .variable(k) + .one), a)), case let r = algebra.expr(f), !r.depends(on: k), !r.isOne else { return nil }
        let start = algebra.expr(first), value = Expr.quotient(start, .one - r), right = tidy(value)
        if isSame(right, new) { return nil }
        func diagnosis(_ hint: String, _ weight: Int) -> Diagnosis { Diagnosis(mistake: Mistake(.series, hint, weight: weight), correction: right.variables.isEmpty ? nil : value.neat.latex, right: right.variables.isEmpty ? right : value.neat) }
        if !start.isOne, isSame(.divide(front, .one - r), new) { return diagnosis("The first term, for $\(k)=\(from.latex)$, is \(start.inline), not \(tidy(front).inline). The sum is $\\frac{a}{1-r}$ with the first term $a$.", 6) }
        if isSame(.divide(start * r, .one - r), new) { return diagnosis("The first term, for $\(k)=\(from.latex)$, is missing: it is \(start.inline).", 6) }
        if isSame(.divide(start, .one + r), new) { return diagnosis("The ratio is \(r.inline), and the sum is $\\frac{a}{1-r}$ with a minus sign.", 6) }
        if isSame(.divide(start, r - .one), new) { return diagnosis("The sum is $\\frac{a}{1-r}$, not $\\frac{a}{r-1}$.", 6) }
        return diagnosis("This is a geometric series with the first term \(start.inline) and the ratio \(r.inline). Its sum is $\\frac{a}{1-r}$.", 5)
    }

    /// `\sum_{n=0}^{\infty}\frac{x^{n}}{n!} = \sin x`: the series is given, and it has another function.
    private func function(_ new: Expr) -> Diagnosis? {
        guard case let names = old.variables, names.count == 1, let x = names.first, new.variables == names, !new.usesCalculus, !new.hasOpenPart, let center = Self.center(a, x), case let point = Complex(center.number()),
              let own = old.powerSeries(in: x, around: point, count: 14)?.c, let other = new.powerSeries(in: x, around: point, count: 14)?.c, let gap = CoefficientDiagnosis(f: new, x: x, center: center, right: other).gap(own, upTo: 11) else { return nil }
        // 1+x+x^{2} stops, and the series goes on.
        if gap > 1, other[gap...].allSatisfy({ $0.size < 1e-14 }) { return Self.function(new, series: old, a, k, from, x, algebra) }
        let base = center.isZero ? .variable(x) : (.variable(x) - center).neat, known = KnownSeries(own, base)
        func diagnosis(_ mistake: Mistake) -> Diagnosis { Diagnosis(mistake: mistake, correction: known?.function.latex, right: known?.function) }
        if own.indices.prefix(12).filter({ !CoefficientDiagnosis.isSame(own[$0], other[$0]) }).count == 1, let start = from.int {
            func term(_ c: Complex) -> String { Expr.multiply([CoefficientDiagnosis.written(c), Expr.raise(base, Expr(gap))]).neat.inline }
            if own[gap].size < 1e-14, start > 0 { return diagnosis(Mistake(.series, "This sum starts at $\(k)=\(start)$, so the first term \(term(other[gap])) of the series of \(new.inline) is not in it.", weight: 6)) }
            if other[gap].size < 1e-14 { return diagnosis(Mistake(.series, "This sum starts with \(term(own[gap])) for $\(k)=\(start)$, but the series of \(new.inline) has no such term.", weight: 6)) }
        }
        if let known {
            let named = known.kind == .geometric && known.onlySigns(new, other) == nil ? geometric(new) : nil
            return diagnosis(named?.mistake ?? known.mistake(new, other))
        }
        let power = gap == 0 ? "first term" : "coefficient of " + Expr.raise(base, Expr(gap)).inline
        return Diagnosis(mistake: Mistake(.series, "This is not the series of \(new.inline): its \(power) would be \(CoefficientDiagnosis.written(other[gap]).inline), and here it is \(CoefficientDiagnosis.written(own[gap]).inline).", weight: 5), isOpen: true)
    }

    /// The function `f` next to a power series that it does not have.
    static func function(_ f: Expr, series: Expr, _ a: Expr, _ k: String, _ from: Expr, _ x: String, _ algebra: Algebra) -> Diagnosis? {
        guard !f.usesCalculus, !f.hasOpenPart, let start = from.int, let center = center(a, x), case let point = Complex(center.number()), let own = series.powerSeries(in: x, around: point, count: 14)?.c, let right = f.powerSeries(in: x, around: point, count: 14)?.c else { return nil }
        let check = CoefficientDiagnosis(f: f, x: x, center: center, right: right)
        guard let gap = check.gap(own, upTo: 11) else { return nil }
        func shown(_ e: Expr) -> String { (algebra.form(e).map(algebra.expr) ?? e.neat).inline }
        func diagnosis(_ mistake: Mistake) -> Diagnosis {
            let last = right.indices.filter { right[$0].size > 1e-14 }.prefix(4).last ?? 0
            return Diagnosis(mistake: mistake, correction: check.corrected(upTo: last, likeFactorials: true, ending: "\\cdots"), right: f)
        }
        // 1+x+x^{2} stops, and the series goes on.
        if gap > 1, right[gap...].allSatisfy({ $0.size < 1e-14 }) {
            let power = Expr.power(center.isZero ? .variable(x) : (.variable(x) - center).neat, Expr(gap)).inline
            return Diagnosis(mistake: Mistake(.series, "The series does not stop here: the term with \(power) and all the terms after it are missing.", weight: 6), correction: CoefficientDiagnosis(f: series, x: x, center: center, right: own).corrected(upTo: gap, likeFactorials: true, ending: "\\cdots"), right: f)
        }
        // One term too many or too few at the start
        let differing = own.indices.prefix(12).filter { !CoefficientDiagnosis.isSame(own[$0], right[$0]) }
        if differing.count == 1 {
            func isGap(_ term: Expr, _ sign: Double) -> Bool {
                guard let c = term.powerSeries(in: x, around: point, count: 14)?.c else { return false }
                return c.indices.allSatisfy { CoefficientDiagnosis.isSame(own[$0] + c[$0] * Complex(sign), right[$0]) || $0 > 11 }
            }
            let before = a.replacing(k, with: Expr(start - 1)), first = a.replacing(k, with: from)
            if start > 0, isGap(before, 1) { return diagnosis(Mistake(.series, "The sum has to start at $\(k)=\(start - 1)$: the term \(shown(before)) is missing.", weight: 6)) }
            if isGap(first, -1) { return diagnosis(Mistake(.series, "This sum starts at $\(k)=\(start)$ with the term \(shown(first)), but the series of \(f.inline) starts with \(shown(a.replacing(k, with: Expr(start + 1)))).", weight: 6)) }
        }
        let sizes = own.indices.prefix(12).filter { right[$0].size > 1e-14 }
        if sizes.allSatisfy({ CoefficientDiagnosis.isSame(Complex(own[$0].size), Complex(right[$0].size)) }) {
            if check.isAlternating { return diagnosis(Mistake(.wrongSign, "The signs alternate in the series of \(f.inline). Check the power of $-1$.", weight: 6)) }
            if sizes.allSatisfy({ right[$0].re > 0 }) { return diagnosis(Mistake(.wrongSign, "All terms in the series of \(f.inline) are positive: there is no power of $-1$.", weight: 6)) }
        }
        return diagnosis(check.mistake(own[gap], gap))
    }

    /// The c in `(x-c)^{n}`
    private static func center(_ a: Expr, _ x: String) -> Expr? {
        var found: Expr?
        a.visit { node in
            guard found == nil, case .power(let base, _) = node, base.depends(on: x), case .sum(let all) = base, all.count == 2, all.contains(.variable(x)) else { return }
            let c = (Expr.variable(x) - base).neat
            if c.variables.isEmpty { found = c }
        }
        return found ?? .zero
    }
}

extension Judge {
    /// Whether `a = b` claims what a sum is, and is no equation to solve: `\sum_{k=1}^{n}k = \frac{n^{2}}{2}`, `e^{x} = \sum_{n=0}^{\infty}\frac{x^{n}}{n}`
    func isSeriesClaim(_ a: Expr, _ b: Expr, _ diagnosis: Diagnosis) -> Bool {
        guard diagnosis.isExplained, diagnosis.mistake.kind == .series || diagnosis.mistake.kind == .wrongSign, a.variables == b.variables, let sum = a.series() ?? b.series(), case let other = a.series() == nil ? a : b, !other.usesCalculus else { return false }
        if sum.to == .infinity {
            // \sum_{n=0}^{\infty}x^{n} = 2x can be solved.
            return other.variables.isEmpty || diagnosis.mistake.weight >= 5 && other.contains { node in
                switch node {
                case .function, .quotient, .root: return node.depends(on: other.variables.first ?? "")
                case .power(_, let n): return !n.variables.isEmpty
                default: return false
                }
            }
        }
        guard sum.to.variables.count == 1, let n = sum.to.variables.first, other.depends(on: n) else { return false }
        if a.variables.count > 1 { return diagnosis.mistake.weight >= 3 }
        // Both sides grow alike.
        let ratio = b.number([n: 400]) / a.number([n: 400])
        return ratio > 0.15 && ratio < 7
    }
}
