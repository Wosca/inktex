import Foundation

/// Facts such as `\int_{0}^{4}f(x)\,dx = 6` about functions without a formula. An integral of f from a to b is `F(b)-F(a)`, so all of them are linear equations.
struct KnownAreas: Equatable {
    /// `F(4)-F(0)-6`
    struct Sum: Equatable {
        /// The factors of `F(4)`, `F(0)` and other values
        var parts: [String: Rational] = [:]
        /// Everything that is known
        var rest = Expr.zero

        mutating func add(_ other: Sum, times c: Rational) {
            for (name, factor) in other.parts {
                let sum = (parts[name] ?? .zero) + c * factor
                parts[name] = sum.isZero ? nil : sum
            }
            if !other.rest.isZero { rest = .total((rest.isZero ? [] : rest.terms) + [.multiply([Expr(c), other.rest])]) }
        }
    }

    /// `side = value`; there is no side if the function stands on the left and on the right.
    struct Fact: Equatable {
        var side: Expr?
        var value: Expr
        var sum: Sum
        /// The side has no known part, as `\int_{0}^{3}(f(x)+2)\,dx` has.
        var isPlain: Bool
    }

    /// A fact solved for one of its parts, and what it is made of.
    private struct Row: Equatable {
        var pivot: String
        var sum: Sum
        var mix: [Int: Rational]
    }

    private(set) var facts: [Fact] = []
    private var rows: [Row] = []
    /// Later values may rest on a wrong one.
    var hasSlip = false
    /// `3+2k = 9` with the line that says it as `\int_{0}^{2}(f(x)+kx)\,dx = 9`
    var equation: (chain: Chain, line: Int)?

    static func == (a: KnownAreas, b: KnownAreas) -> Bool { a.facts == b.facts && a.rows == b.rows && a.hasSlip == b.hasSlip && a.equation?.chain == b.equation?.chain && a.equation?.line == b.equation?.line }

    /// Puts the facts in: what is left, and how often each fact was used.
    func reduced(_ sum: Sum, _ algebra: Algebra) -> (sum: Sum, mix: [Int: Rational]) {
        var sum = sum, mix: [Int: Rational] = [:]
        for row in rows {
            guard let c = sum.parts[row.pivot] else { continue }
            sum.add(row.sum, times: -c)
            for (i, m) in row.mix { mix[i] = (mix[i] ?? .zero) + c * m }
        }
        sum.rest = algebra.form(sum.rest).map(algebra.expr) ?? sum.rest
        return (sum, mix.filter { !$0.value.isZero })
    }

    /// `sum = 0` is a fact from now on. A new value for something that had one begins a new exercise.
    mutating func add(_ fact: Fact, _ algebra: Algebra) {
        if let old = facts.first(where: { $0.side != nil && $0.sum.parts == fact.sum.parts }) {
            if Compare.values(old.sum.rest, fact.sum.rest) != .different { return }
            self = KnownAreas()
        }
        guard facts.count < 16 else { return }
        var (sum, mix) = reduced(fact.sum, algebra)
        let index = facts.count
        facts.append(fact)
        guard let (pivot, c) = sum.parts.min(by: { $0.key < $1.key }) else { return }
        let scale = Rational.one.divided(by: c)!
        mix = mix.mapValues { -$0 * scale }
        mix[index] = scale
        var scaled = Sum()
        scaled.add(sum, times: scale)
        for i in rows.indices {
            guard let factor = rows[i].sum.parts[pivot] else { continue }
            rows[i].sum.add(scaled, times: -factor)
            for (j, m) in mix { rows[i].mix[j] = (rows[i].mix[j] ?? .zero) - factor * m }
        }
        rows.append(Row(pivot: pivot, sum: scaled, mix: mix))
    }
}

extension Derivation {
    /// An integral of a function without a formula stands on the page.
    var hasUnknownAreas: Bool { expression?.written.hasUnknownArea == true || areas.facts.contains { $0.side?.hasUnknownArea == true } }
}

extension Judge {
    /// What the known areas have to say about a line.
    struct FromAreas {
        var finding: Finding?
        /// `3+2k = 9` for `\int_{0}^{2}(f(x)+kx)\,dx = 9`
        var equation: Chain?
    }

    /// `\int_{1}^{4}f(x)\,dx = 8.4` after `\int_{1}^{5}f(x)\,dx = 12` and `\int_{4}^{5}f(x)\,dx = 3.6`. `nil` if the facts do not settle it.
    func fromKnownAreas(_ claim: Claim) -> FromAreas? {
        guard case .chain(let chain) = claim, chain.modulus == nil, chain.relations.allSatisfy({ $0 == .equal || $0 == .approximately }) else { return nil }
        var sides = chain.exprs.map(state.scope.resolve)
        if chain.left == nil {
            guard let old = state.expression, old.fault == nil else { return nil }
            sides.insert(old.written, at: 0)
        }
        let hasArea = sides.contains(where: \.hasUnknownArea)
        if !hasArea, let finding = putIn(chain) { return FromAreas(finding: finding) }
        guard sides.count > 1, hasArea || state.hasUnknownAreas && sides.contains(where: \.hasUnknownFunction) else { return nil }
        var isSettled = false
        for (a, b) in zip(sides, sides.dropFirst()) {
            guard a.hasUnknownFunction || b.hasUnknownFunction else {
                guard Compare.values(a, b, rough: algebra.rough).isEqual else { return nil }
                continue
            }
            guard let l = areaSum(a), let r = areaSum(b) else { return nil }
            var gap = l
            gap.add(r, times: -.one)
            let (left, mix) = state.areas.reduced(gap, algebra)
            guard left.parts.isEmpty else { return (l.parts.isEmpty || !a.hasUnknownArea ? nil : reversed(a, b, l, r) ?? oneSign(b, l)).map { FromAreas(finding: $0) } }
            // f(3) = 9 only follows if there is an integral among the facts.
            guard hasArea || mix.keys.contains(where: { state.areas.facts[$0].side?.hasUnknownArea == true }) else { return nil }
            if left.rest.isZero { isSettled = true; continue }
            guard !left.rest.usesCalculus else { return nil }
            guard left.rest.variables.isEmpty else {
                guard chain.isEquation else { return nil }
                if r.parts.isEmpty { return FromAreas(equation: Chain(tidy(.sum([left.rest, r.rest])), .equal, b)) }
                return l.parts.isEmpty ? FromAreas(equation: Chain(a, .equal, tidy(.sum([l.rest, left.rest.negated])))) : nil
            }
            // Another value for the same integral is a new exercise.
            guard !state.areas.hasSlip, !(l.rest.isZero && r.parts.isEmpty && state.areas.facts.contains { $0.isPlain && $0.sum.parts == gap.parts }) else { return nil }
            let value = r.parts.isEmpty ? algebra.form(.sum([left.rest, r.rest])).map(algebra.expr) : nil
            switch Compare.values(value ?? left.rest, value == nil ? .zero : r.rest, rough: algebra.rough) {
            case .equal, .equalAfterRounding: isSettled = true
            case .different: return FromAreas(finding: reversed(a, b, l, r) ?? oneSign(b, l) ?? unlike(b, l, r) ?? misfit(a, value, r.parts.isEmpty ? mix : state.areas.reduced(l, algebra).mix, l))
            default: return nil
            }
        }
        return isSettled ? FromAreas(finding: .correct()) : nil
    }

    /// Keeps what a line says about functions without a formula. `found` is what the facts so far have to say about it.
    mutating func noteAreas(_ claim: Claim, _ found: FromAreas?, _ finding: Finding) -> Finding {
        if finding.isAccepted, let wrong = found?.finding, !wrong.isAccepted {
            state.areas.hasSlip = true
            return wrong
        }
        if !finding.isAccepted, let own = found?.finding, !own.isAccepted, state.areas.equation?.line == line - 1 { return own }
        if finding.isAccepted { note(claim) }
        if let equation = found?.equation, finding == .silent {
            state.claim = Strand(written: .chain(equation), line: line)
            state.areas.equation = (equation, line)
        }
        return finding == .silent ? found?.finding ?? .silent : finding
    }

    /// `9 = 3+4k` below `\int_{0}^{2}(f(x)+kx)\,dx = 9`, where one term is not what the known values and the bounds give.
    private func putIn(_ new: Chain) -> Finding? {
        guard let (old, above) = state.areas.equation, above == line - 1, new.isEquation, new.exprs.count == 2, new.variables == old.variables, let i = new.exprs.firstIndex(where: \.variables.isEmpty), let j = old.exprs.firstIndex(where: \.variables.isEmpty),
              case let terms = new.exprs[1 - i].terms, case let right = tidy(old.exprs[1 - j]).terms, terms.count == right.count, terms.count > 1, Compare.values(new.exprs[i], old.exprs[j]).isEqual else { return nil }
        var open = right, others: [Expr] = []
        for term in terms { if let k = open.firstIndex(where: { Compare.values($0, term).isEqual }) { open.remove(at: k) } else { others.append(term) } }
        guard open.count == 1, others.count == 1, open[0].variables == others[0].variables, Compare.values(open[0], others[0]) == .different else { return nil }
        let hint = open[0].variables.isEmpty ? "Put the values from above in again: \(others[0].inline) does not fit." : "Integrate the part without the unknown function again. Between these bounds it gives \(open[0].inline)."
        let side = Expr.total(terms.map { $0 == others[0] ? open[0] : $0 }).latex, value = new.exprs[i].latex
        return .wrong(Mistake(.integral, hint, weight: 5), correction: i == 0 ? value + "=" + side : side + "=" + value)
    }

    private mutating func note(_ claim: Claim) {
        for chain in claim.chains where chain.modulus == nil {
            let sides = chain.exprs.map(state.scope.resolve)
            guard sides.contains(where: \.hasUnknownFunction) else { continue }
            for (i, (a, b)) in zip(sides, sides.dropFirst()).enumerated() where chain.sides[0] != nil || i > 0 {
                guard chain.relations[i] == .equal, var sum = areaSum(a), let right = areaSum(b), !sum.parts.isEmpty || !right.parts.isEmpty else { continue }
                let side = right.parts.isEmpty ? a : sum.parts.isEmpty ? b : nil, isPlain = side != nil && (side == a ? sum : right).rest.isZero
                sum.add(right, times: -.one)
                state.areas.add(.init(side: side, value: right.parts.isEmpty ? b : a, sum: sum, isPlain: isPlain), algebra)
            }
        }
    }

    /// `\int_{a}^{b}f(x)\,dx = F(a)-F(b)`
    private func reversed(_ a: Expr, _ b: Expr, _ l: KnownAreas.Sum, _ r: KnownAreas.Sum) -> Finding? {
        guard l.rest.isZero, r.rest.isZero, !r.parts.isEmpty, l.parts == r.parts.mapValues({ -$0 }) else { return nil }
        if b.hasUnknownArea {
            let right = b.map { node -> Expr in if case .integral(let f, let x, let p?, let q?) = node { return .integral(f, by: x, from: q, to: p) } else { return node } }
            return .wrong(Mistake(.boundsSwapped, "Swapping the bounds changes the sign of an integral.", weight: 6), correction: right.latex)
        }
        return .wrong(Mistake(.boundsSwapped, "The value at the upper bound comes first, and the one at the lower bound is taken away.", weight: 6), correction: tidy(b.negated).latex)
    }

    /// `\int_{2}^{5}f(x)\,dx = \int_{0}^{5}f(x)\,dx+\int_{0}^{2}f(x)\,dx`: right with another sign
    private func oneSign(_ b: Expr, _ sum: KnownAreas.Sum) -> Finding? {
        let terms = b.terms
        guard terms.count > 1, terms.count < 5, !sum.parts.isEmpty else { return nil }
        for (i, term) in terms.enumerated() where term.hasUnknownFunction {
            var other = terms
            other[i] = term.negated
            let right = Expr.total(other), part = term.unsigned.1
            guard var gap = areaSum(right) else { continue }
            gap.add(sum, times: -.one)
            guard gap.parts.isEmpty, tidy(gap.rest).isZero else { continue }
            let hint = part.hasUnknownArea ? "The bounds do not fit together like this. Check the sign of \(part.inline)." : "The sign of \(part.inline) is wrong. Put the bounds in with brackets first, then work out the signs."
            return .wrong(Mistake(.integral, hint, weight: 6), correction: right.latex)
        }
        return nil
    }

    /// `\int_{0}^{3}(f(x)+2)\,dx = \int_{0}^{3}f(x)\,dx+2`
    private func unlike(_ b: Expr, _ l: KnownAreas.Sum, _ r: KnownAreas.Sum) -> Finding? {
        guard !l.parts.isEmpty, l.parts == r.parts, case let rest = tidy(l.rest), !rest.isZero else { return nil }
        let right = Expr.total(b.terms.filter(\.hasUnknownFunction) + rest.terms)
        return .wrong(Mistake(.integral, "The part without the unknown function has to be integrated as well. Between these bounds it gives \(rest.inline).", weight: 6), correction: right.latex)
    }

    /// The value does not fit the facts: says how the integral is made of the known ones.
    private func misfit(_ a: Expr, _ value: Expr?, _ mix: [Int: Rational], _ sum: KnownAreas.Sum) -> Finding {
        let used = mix.sorted { ($0.value.isNegative ? 1 : 0, $0.key) < ($1.value.isNegative ? 1 : 0, $1.key) }.map { (state.areas.facts[$0.key], $0.value) }
        func total(_ part: (KnownAreas.Fact) -> Expr?) -> Expr? {
            var terms: [Expr] = []
            for (fact, m) in used {
                guard let part = part(fact) else { return nil }
                let term = m.magnitude.isOne ? part : Expr.product([Expr(m.magnitude), part])
                terms.append(m.isNegative ? .negative(term) : term)
            }
            let rest = tidy(sum.rest)
            if !rest.isZero { terms.insert(contentsOf: rest.terms, at: used.first?.1.isNegative == true ? 0 : terms.count) }
            return .total(terms)
        }
        let hint: String
        let whole = total(\.side)
        if used.count < 4, let whole, let values = total(\.value) {
            hint = whole == a ? "Put the values from above in: \(values.inline)." : "Put it together from what is known: $\(a.latex)=\(whole.latex)$."
        } else { hint = "This does not fit the values above." }
        let hasDecimals = used.contains { $0.0.value.hasDecimals }
        return .wrong(Mistake(.integral, hint, weight: 5), correction: (value.map { hasDecimals ? $0.rational.map(Expr.written) ?? $0 : $0 } ?? whole)?.latex)
    }

    /// `\frac{1}{2}\int_{0}^{4}f(x)\,dx+3` as a sum of values of F
    private func areaSum(_ e: Expr) -> KnownAreas.Sum? {
        var sum = KnownAreas.Sum()
        return add(e, .one, to: &sum) ? sum : nil
    }

    private func add(_ e: Expr, _ c: Rational, to sum: inout KnownAreas.Sum) -> Bool {
        guard e.hasUnknownFunction else {
            sum.add(.init(rest: e), times: c)
            return true
        }
        switch e {
        case .sum(let all): return all.allSatisfy { add($0, c, to: &sum) }
        case .negative(let a): return add(a, -c, to: &sum)
        case .product, .quotient:
            guard let (k, a) = e.withoutNumber, a != e else { return false }
            return add(a, c * k, to: &sum)
        case .apply(let name, let primes, let all):
            guard all.count == 1, !all[0].hasUnknownFunction else { return false }
            sum.add(.init(parts: [name + String(repeating: "'", count: primes) + "@" + tidy(all[0]).latex: .one]), times: c)
            return true
        case .evaluated(let a, let x, let p?, let q): return add(a.replacing(x, with: q), c, to: &sum) && add(a.replacing(x, with: p), -c, to: &sum)
        case .integral(let a, let x, let p?, let q?): return add(a, x, p, q, c, to: &sum)
        default: return false
        }
    }

    /// `c\int_{p}^{q}a\,dx`
    private func add(_ a: Expr, _ x: String, _ p: Expr, _ q: Expr, _ c: Rational, to sum: inout KnownAreas.Sum) -> Bool {
        guard a.hasUnknownFunction else {
            guard let value = algebra.form(.integral(a, by: x, from: p, to: q)).map(algebra.expr), !value.usesCalculus else { return false }
            sum.add(.init(rest: value), times: c)
            return true
        }
        switch a {
        case .sum(let all): return all.allSatisfy { add($0, x, p, q, c, to: &sum) }
        case .negative(let b): return add(b, x, p, q, -c, to: &sum)
        default: break
        }
        if let (k, b) = a.withoutNumber, !k.isOne { return add(b, x, p, q, c * k, to: &sum) }
        // xf(x^{2}) is \frac{1}{2}f(u)u' with u = x^{2}.
        var calls: [Expr] = [], others: Expr
        if case .quotient(let top, let bottom) = a {
            guard !bottom.hasUnknownFunction else { return false }
            calls = top.factors.filter(\.hasUnknownFunction)
            others = .quotient(.multiply(top.factors.filter { !$0.hasUnknownFunction }), bottom)
        } else {
            calls = a.factors.filter(\.hasUnknownFunction)
            others = .multiply(a.factors.filter { !$0.hasUnknownFunction })
        }
        guard calls.count == 1, case .apply(let name, let primes, let all) = calls[0], all.count == 1, let u = all.first, !u.hasUnknownFunction, u.depends(on: x) else { return false }
        guard let ratio = algebra.form(.quotient(others, u.differentiated(by: x)))?.constant, !ratio.isZero, u == .variable(x) || !p.isInfinite && !q.isInfinite else { return false }
        let outer = primes == 0 ? name.uppercased() : name + String(repeating: "'", count: primes - 1)
        for (bound, sign) in [(q, Rational.one), (p, -Rational.one)] {
            sum.add(.init(parts: [outer + "@" + tidy(u.replacing(x, with: bound)).latex: .one]), times: c * ratio * sign)
        }
        return true
    }
}

extension Expr {
    /// `\int_{0}^{3}f(x)\,dx` where nobody knows f
    fileprivate var hasUnknownArea: Bool { contains { if case .integral(let a, _, _?, _?) = $0 { return a.hasUnknownFunction } else { return false } } }

    /// `\frac{3}{4}` and `a` for `\frac{3a}{4}`; `nil` if more than one factor is left.
    fileprivate var withoutNumber: (Rational, Expr)? {
        var value = Rational.one, left: [Expr] = []
        var above = [self]
        while let node = above.popLast() {
            switch node {
            case .product(let all): above += all
            case .negative(let a):
                value = -value
                above.append(a)
            case .quotient(let a, let b):
                guard let d = b.rational, !d.isZero else { left.append(node); continue }
                value = value.divided(by: d)!
                above.append(a)
            default:
                if let c = node.rational { value = value * c } else { left.append(node) }
            }
        }
        guard !left.isEmpty else { return nil }
        return left.count == 1 ? (value, left[0]) : (value, .product(left.reversed()))
    }
}
