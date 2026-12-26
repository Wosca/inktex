import Foundation

/// Stops long searches. A page has to be checked while the pen is still moving.
final class Budget {
    private let end: UInt64
    private var count = 0
    private(set) var isSpent = false

    init(milliseconds: Double) { end = Deadline.now + UInt64(milliseconds * 1e6) }

    func check() -> Bool {
        count += 1
        if count & 3 == 0, Deadline.now > end { isSpent = true }
        return !isSpent
    }
}

/// Common slips in rewriting an expression. Each is a rule that is wrong, applied to one part.
struct Slips {
    let algebra: Algebra

    typealias Report = (_ wrong: Expr, _ right: Expr?, _ mistake: Mistake) -> Void

    /// Calls `report` for every slip at every part of `e`, with the whole expression rebuilt around it.
    func visit(_ e: Expr, isWanted: () -> Bool = { true }, _ report: @escaping Report) {
        walk(e, { $0 }, isWanted, report, 0)
    }

    private func walk(_ e: Expr, _ rebuild: @escaping (Expr) -> Expr, _ isWanted: () -> Bool, _ report: @escaping Report, _ depth: Int) {
        guard depth < 12, isWanted() else { return }
        rules(e) { wrong, right, mistake in report(rebuild(wrong), right.map(rebuild), mistake) }
        let children = e.children
        for i in children.indices where !children[i].children.isEmpty {
            walk(children[i], { new in
                var all = children
                all[i] = new
                return rebuild(e.with(all))
            }, isWanted, report, depth + 1)
        }
    }

    private func tidy(_ e: Expr) -> Expr { algebra.form(e).map(algebra.expr) ?? e }

    // MARK: Rules by kind of expression

    private func rules(_ e: Expr, _ report: Report) {
        switch e {
        case .sum(let all): sum(e, all, report)
        case .product(let all): product(e, all, report)
        case .negative(let a): negative(e, a, report)
        case .quotient(let a, let b): quotient(e, a, b, report)
        case .power(let a, let n): power(e, a, n, report)
        case .root(let a, let index): root(e, a, index, report)
        case .function(let name, let a): function(e, name, a, report)
        case .log(let base, let a): logarithm(e, base, a, report)
        case .binomial(let n, let k):
            report(n / k, tidy(e), Mistake(.counting, "$\\binom{n}{k}$ is $\\frac{n!}{k!\\,(n-k)!}$, not a fraction."))
            report(.function(.factorial, n) / .function(.factorial, n - k), tidy(e), Mistake(.counting, "$\\binom{n}{k}$ is $\\frac{n!}{k!\\,(n-k)!}$: divide by \(Expr.function(.factorial, k).inline) as well."))
        default: break
        }
    }

    private func sum(_ e: Expr, _ all: [Expr], _ report: Report) {
        // Fractions
        let parts = all.enumerated().compactMap { i, term -> (at: Int, isNegative: Bool, top: Expr, bottom: Expr)? in
            let (isNegative, size) = term.unsigned
            if case .quotient(let a, let b) = size { return (i, isNegative, a, b) }
            // \frac{1}{2}x
            if case .product(let factors) = size, let k = factors.firstIndex(where: { if case .quotient = $0 { return true } else { return false } }), case .quotient(let a, let b) = factors[k] {
                var rest = factors
                rest.remove(at: k)
                return (i, isNegative, .multiply([a] + rest), b)
            }
            return nil
        }
        func signed(_ e: Expr, _ isNegative: Bool) -> Expr { isNegative ? .negative(e) : e }
        func without(_ indices: [Int], adding new: Expr) -> Expr { .add(all.indices.filter { !indices.contains($0) }.map { all[$0] } + [new]) }
        for (k, p) in parts.enumerated() {
            for q in parts.dropFirst(k + 1) {
                let top = Expr.add([signed(p.top, p.isNegative), signed(q.top, q.isNegative)]), pair = [all[p.at], all[q.at]]
                let right = without([p.at, q.at], adding: tidy(.sum(pair)))
                let hint = "Fractions need a common denominator before you add them: \(Expr.sum(pair).inline)."
                report(without([p.at, q.at], adding: .quotient(top, .add([p.bottom, q.bottom]))), right, Mistake(.addedFractions, hint + " Do not add the denominators.", weight: 5))
                report(without([p.at, q.at], adding: .quotient(top, .add([p.bottom, signed(q.bottom, q.isNegative)]))), right, Mistake(.addedFractions, hint + " Do not subtract the denominators.", weight: 4))
                if p.bottom != q.bottom {
                    report(without([p.at, q.at], adding: .quotient(top, .multiply([p.bottom, q.bottom]))), right, Mistake(.fractionScaling, hint + " When the denominator changes, the numerator changes too.", weight: 5))
                    report(without([p.at, q.at], adding: .quotient(top, tidy(.list(.lcm, [p.bottom, q.bottom])))), right, Mistake(.fractionScaling, hint + " When the denominator changes, the numerator changes too.", weight: 5))
                    for bottom in [p.bottom, q.bottom] { report(without([p.at, q.at], adding: .quotient(top, bottom)), right, Mistake(.fractionScaling, hint, weight: 2)) }
                }
            }
            // 2+\frac{1}{3} = \frac{3}{3}
            for i in all.indices where i != p.at && !parts.contains(where: { $0.at == i }) {
                let top = Expr.add([all[i], signed(p.top, p.isNegative)])
                report(without([i, p.at], adding: .quotient(top, p.bottom)), without([i, p.at], adding: tidy(.sum([all[i], all[p.at]]))),
                       Mistake(.fractionScaling, "Write \(all[i].unsigned.1.inline) with the denominator \(p.bottom.inline) first, then add.", weight: 3))
            }
        }

        // Terms that do not go together
        for i in all.indices {
            for j in all.indices where j > i {
                let (na, a) = all[i].unsigned, (nb, b) = all[j].unsigned
                guard !a.isZero, !b.isZero else { continue }
                let (ca, ra) = coefficient(a), (cb, rb) = coefficient(b)
                let total = (na ? -ca : ca) + (nb ? -cb : cb)
                let pair = Expr.sum([all[i], all[j]])
                func with(_ new: Expr) -> Expr { without([i, j], adding: new) }
                if ra != rb {
                    let hint = "\(a.inline) and \(b.inline) are not like terms, so they cannot be put together."
                    // 2x+3y = 5xy can hardly be meant as an equation, but a+b = 2ab can.
                    let plain = ca.isOne || cb.isOne ? 3 : 5
                    if ra == .one || rb == .one {
                        report(with(.multiply([Expr(total), ra == .one ? rb : ra])), nil, Mistake(.unlikeTerms, hint, weight: 3))
                    } else {
                        report(with(.multiply([Expr(total), ra, rb])), nil, Mistake(.unlikeTerms, hint, weight: plain))
                        if let (x, n) = powerOf(ra), let (y, m) = powerOf(rb), x == y, !n.isZero, !m.isZero {
                            report(with(.multiply([Expr(total), .power(x, tidy(n + m))])), nil, Mistake(.unlikeTerms, hint + " Exponents are only added when you multiply.", weight: max(4, plain)))
                            report(with(.multiply([Expr(ca * cb), .power(x, tidy(n + m))])), nil, Mistake(.unlikeTerms, hint + " Exponents are only added when you multiply.", weight: 4))
                            report(with(.multiply([Expr(total), ra])), nil, Mistake(.unlikeTerms, hint, weight: 2))
                            report(with(.multiply([Expr(total), rb])), nil, Mistake(.unlikeTerms, hint, weight: 2))
                        }
                    }
                } else if ra != .one, let (x, n) = powerOf(ra) {
                    let right = Expr.multiply([Expr(total), ra])
                    let hint = "Adding like terms keeps the power: \(pair.inline) counts how many \(ra.inline) there are."
                    report(with(.multiply([Expr(total), .power(x, tidy(n + n))])), with(right), Mistake(.unlikeTerms, hint, weight: ca.isOne || cb.isOne ? 4 : 5))
                    report(with(.multiply([Expr(ca * cb), .power(x, tidy(n + n))])), with(right), Mistake(.unlikeTerms, hint, weight: 2))
                    if ca.isOne || cb.isOne, na != nb { report(with(Expr((ca.isOne ? cb : ca) * (na && !ca.isOne || nb && !cb.isOne ? -1 : 1))), with(right), Mistake(.unlikeTerms, "\(ra.inline) on its own counts as $1\(ra.latex)$, so \(pair.inline) is \(right.inline).", weight: 4)) }
                }
                logarithms(a, na, b, nb, pair, with, report)
                // \sqrt{a}+\sqrt{b}
                if case .root(let u, let n) = a, case .root(let v, let m) = b, n == m, u != v, !na {
                    let hint = "\(a.inline) and \(b.inline) cannot be put under one root. That only works for products."
                    report(with(.root(nb ? u - v : u + v, index: n)), nil, Mistake(.rootOfSum, hint, weight: 4))
                }
                // \sin^{2}x - \cos^{2}x and friends
                if case .power(.function(let f, let u), let n) = a, case .power(.function(let g, let v), let m) = b, u == v, n == m, n.int == 2, na != nb, Set([f, g]) == [.sin, .cos] {
                    let double = Expr.function(.cos, .multiply([2, u]))
                    report(with(na ? .minusOne : .one), with((na ? g : f) == .cos ? double : double.negated), Mistake(.trigIdentity, "$\\sin^{2}x+\\cos^{2}x=1$, but here there is a minus.", weight: 4))
                }
            }
        }
        // 1-\sin^{2}x and 1+\tan^{2}x
        if all.count == 2 {
            for (one, other) in [(all[0], all[1]), (all[1], all[0])] {
                let (isNegative, size) = other.unsigned
                guard one.unsigned.1.isOne, case .power(.function(let f, let u), let n) = size, n.int == 2 else { continue }
                func square(_ name: MathFunction) -> Expr { .power(.function(name, u), .two) }
                let facts: [MathFunction: (Expr, Expr, String)] = [
                    .sin: (square(.cos), square(.cos).negated, "$\\sin^{2}x+\\cos^{2}x=1$"), .cos: (square(.sin), square(.sin).negated, "$\\sin^{2}x+\\cos^{2}x=1$"),
                    .tan: (square(.sec), square(.sec).negated, "$1+\\tan^{2}x=\\sec^{2}x$"), .sec: (square(.tan), square(.tan).negated, "$1+\\tan^{2}x=\\sec^{2}x$"),
                    .cot: (square(.csc), square(.csc).negated, "$1+\\cot^{2}x=\\csc^{2}x$"), .csc: (square(.cot), square(.cot).negated, "$1+\\cot^{2}x=\\csc^{2}x$"),
                ]
                guard let (plus, minus, identity) = facts[f] else { continue }
                for wrong in [plus, minus] { report(wrong, nil, Mistake(.trigIdentity, "Check the identity: \(identity). It does not fit \(e.inline) with these signs.", weight: isNegative ? 3 : 4)) }
                report(.power(one.unsigned.isNegative == isNegative ? one + .function(f, u) : one - .function(f, u), .two), nil, Mistake(.trigIdentity, "\(e.inline) is not the square of a difference. Use \(identity).", weight: 2))
            }
        }
        // a + b \cdot c worked from left to right
        for i in all.indices.dropFirst() {
            let (isNegative, size) = all[i].unsigned
            guard case .product(let factors) = size, factors.count >= 2, factors[0].rational != nil, all[i - 1].rational != nil else { continue }
            let first = isNegative ? all[i - 1] - factors[0] : all[i - 1] + factors[0]
            var rest = all
            rest.replaceSubrange((i - 1)...i, with: [.multiply([first] + factors.dropFirst())])
            report(.total(rest), tidy(e), Mistake(.orderOfOperations, "Multiply before you add: first \(size.inline), then the rest.", weight: 3))
        }
        // a - b + c taken as a - (b + c)
        if all.count >= 3 {
            for i in all.indices.dropFirst().dropLast() where all[i].unsigned.isNegative && !all[i + 1].unsigned.isNegative {
                var rest = all
                rest[i + 1] = .negative(all[i + 1])
                report(.sum(rest), tidy(e), Mistake(.orderOfOperations, "Work from left to right: \(all[i + 1].inline) is added, not subtracted.", weight: 1))
            }
        }
        // One sign
        for i in all.indices where !all[i].isZero {
            var rest = all
            rest[i] = all[i].negated
            report(.sum(rest), tidy(e), Mistake(.wrongSign, "Check the sign of \(all[i].unsigned.1.inline).", weight: -2))
        }
    }

    /// Rules that turn a sum of logarithms into one.
    private func logarithms(_ a: Expr, _ na: Bool, _ b: Expr, _ nb: Bool, _ pair: Expr, _ with: (Expr) -> Expr, _ report: Report) {
        guard let (u, make) = logOf(a), let (v, other) = logOf(b), make(.variable("x")) == other(.variable("x")), !na else { return }
        if nb {
            let right = with(make(.quotient(u, v))), hint = "Subtracting logarithms divides what is inside: $\\ln a-\\ln b=\\ln\\frac{a}{b}$."
            report(with(make(u - v)), right, Mistake(.logOfSum, hint, weight: 5))
            report(with(.quotient(a, b)), right, Mistake(.logQuotient, hint, weight: 5))
            report(with(make(.product([u, v]))), right, Mistake(.logQuotient, hint, weight: 4))
        } else {
            let right = with(make(.multiply([u, v]))), hint = "Adding logarithms multiplies what is inside: $\\ln a+\\ln b=\\ln(ab)$."
            report(with(make(u + v)), right, Mistake(.logOfSum, hint, weight: 5))
            report(with(.product([a, b])), right, Mistake(.logOfProduct, hint, weight: 4))
            report(with(make(.quotient(u, v))), right, Mistake(.logQuotient, hint, weight: 3))
        }
    }

    private func logOf(_ e: Expr) -> (Expr, (Expr) -> Expr)? {
        switch e {
        case .function(let name, let u) where name == .ln || name == .log: return (u, { .function(name, $0) })
        case .log(let base, let u): return (u, { .log(base: base, $0) })
        default: return nil
        }
    }

    /// Number in front and the rest.
    private func coefficient(_ e: Expr) -> (Rational, Expr) {
        if let value = e.rational { return (value, .one) }
        guard case .product(let all) = e else { return (.one, e) }
        let numbers = all.compactMap(\.rational)
        return (numbers.reduce(.one, *), .times(all.filter { $0.rational == nil }))
    }

    private func powerOf(_ e: Expr) -> (Expr, Expr)? {
        switch e {
        case .variable, .apply: return (e, .one)
        case .power(let a, let n) where n.rational != nil: return (a, n)
        default: return nil
        }
    }

    private func negative(_ e: Expr, _ a: Expr, _ report: Report) {
        if case .sum(let all) = a {
            let right = Expr.sum(all.map(\.negated)), first = all.dropFirst().first ?? all[0]
            let hint = "The minus in front of the brackets changes every sign inside: \(first.unsigned.isNegative ? "" : "$+$")\(first.inline) becomes \(first.negated.inline)."
            report(.sum([all[0].negated] + all.dropFirst()), right, Mistake(.minusNotDistributed, hint, weight: 6))
            if all.count > 2 {
                for i in all.indices {
                    var some = all.map(\.negated)
                    some[i] = all[i]
                    report(.sum(some), right, Mistake(.minusNotDistributed, "The minus in front of the brackets changes every sign inside, also that of \(all[i].unsigned.1.inline).", weight: 5))
                }
            }
        }
        if case .quotient(.sum(let all), let b) = a {
            let right = Expr.quotient(.sum(all.map(\.negated)), b)
            report(.quotient(.sum([all[0].negated] + all.dropFirst()), b), right, Mistake(.minusNotDistributed, "The minus in front of the fraction belongs to the whole numerator: put it in brackets.", weight: 6))
        }
        if case .product(let factors) = a, let k = factors.firstIndex(where: { $0.terms.count > 1 }), case .sum(let all) = factors[k] {
            var rest = factors
            rest.remove(at: k)
            let front = Expr.times(rest), right = Expr.sum(all.map { .multiply([.negative(front), $0]) })
            for i in all.indices.dropFirst() {
                var terms = all.map { Expr.multiply([.negative(front), $0]) }
                terms[i] = .multiply([front, all[i]])
                let isDouble = all[i].unsigned.isNegative
                report(.sum(terms), right, Mistake(.minusNotDistributed, "\(Expr.negative(front).inline) times \(all[i].inline) is \(tidy(.multiply([.negative(front), all[i]])).inline)\(isDouble ? ": minus times minus is plus" : "").", weight: 6))
            }
        }
        if case .power(let base, let n) = a, n.int.map({ $0 % 2 == 0 }) == true {
            report(.power(.negative(base), n), tidy(e), Mistake(.wrongSign, "The power comes before the minus: \(e.inline) is $-\\left(\(a.latex)\\right)$.", weight: 4))
        }
    }

    private func product(_ e: Expr, _ all: [Expr], _ report: Report) {
        // a(b+c)
        for (k, factor) in all.enumerated() {
            guard case .sum(let terms) = factor else { continue }
            var others = all
            others.remove(at: k)
            let front = Expr.times(others), isPlain = !others.contains { $0.terms.count > 1 }
            if isPlain {
                let right = Expr.sum(terms.map { .multiply([front, $0]) })
                for i in terms.indices {
                    // Only one term multiplied, or one forgotten.
                    let missed = terms.count == 2 ? terms[1 - i] : terms[i]
                    let hint = "Multiply every term in the brackets by \(front.inline), also \(missed.unsigned.1.inline)."
                    report(.sum(terms.indices.map { $0 == i ? .multiply([front, terms[$0]]) : terms[$0] }), right, Mistake(.partialDistribution, hint, weight: 6))
                    if terms.count > 2 { report(.sum(terms.indices.map { $0 == i ? terms[$0] : .multiply([front, terms[$0]]) }), right, Mistake(.partialDistribution, "Multiply every term in the brackets by \(front.inline), also \(terms[i].unsigned.1.inline).", weight: 6)) }
                    // Wrong sign of one product
                    var signs = terms.map { Expr.multiply([front, $0]) }
                    signs[i] = signs[i].negated
                    let product = tidy(.multiply([front, terms[i]]))
                    report(.sum(signs), right, Mistake(.wrongSign, "Check the sign: \(front.inline) times \(terms[i].inline) is \(product.inline).", weight: 3))
                    // a + b instead of a \cdot b
                    if let a = front.rational, let b = terms[i].rational {
                        var added = terms.map { Expr.multiply([front, $0]) }
                        added[i] = Expr(a + b)
                        report(.sum(added), right, Mistake(.arithmetic, "Check $\(front.latex)\\cdot \(terms[i].latex.hasPrefix("-") ? "(\(terms[i].latex))" : terms[i].latex)$: multiply, do not add.", weight: 4))
                    }
                }
            }
        }
        // (a+b)(c+d) = ac+bd
        let sums = all.filter { $0.terms.count > 1 }
        if sums.count == 2, sums[0].terms.count == 2, sums[1].terms.count == 2 {
            let rest = Expr.times(all.filter { $0.terms.count <= 1 }), (p, q) = (sums[0].terms, sums[1].terms), right = tidy(e)
            func with(_ e: Expr) -> Expr { rest.isOne ? e : .multiply([rest, e]) }
            let middle = tidy(p[0] * q[1] + p[1] * q[0])
            let hint = "Multiply each term with each term. \(middle.isZero ? "" : "The middle part \(middle.inline) is missing.")"
            if !middle.isZero { report(with(p[0] * q[0] + p[1] * q[1]), right, Mistake(.crossTerm, hint, weight: 6)) }
            let products = [p[0] * q[0], p[0] * q[1], p[1] * q[0], p[1] * q[1]]
            for i in 0..<4 {
                var some = products
                some[i] = products[i].negated
                report(with(.sum(some)), right, Mistake(.wrongSign, "Check the sign of \([p[0], p[0], p[1], p[1]][i].inline) times \([q[0], q[1], q[0], q[1]][i].inline).", weight: 3))
                some.remove(at: i)
                report(with(.sum(some)), right, Mistake(.crossTerm, "Multiply each term with each term. \([p[0], p[0], p[1], p[1]][i].inline) times \([q[0], q[1], q[0], q[1]][i].inline) is missing.", weight: 4))
            }
        }
        // Powers of one base
        for i in all.indices {
            for j in all.indices where j > i {
                var rest = all
                rest.remove(at: j)
                rest.remove(at: i)
                func with(_ new: Expr) -> Expr { rest.isEmpty ? new : .multiply(rest + [new]) }
                if let (x, n) = base(all[i]), let (y, m) = base(all[j]) {
                    if x == y, !(n.isOne && m.isOne) || x.rational == nil {
                        let right = with(.power(x, tidy(n + m))), hint = "Multiplying powers of the same base adds the exponents: $a^{m}\\cdot a^{n}=a^{m+n}$."
                        if !(n.isOne && m.isOne) {
                            report(with(.power(x, .multiply([n, m]))), right, Mistake(.multipliedExponents, hint, weight: 5))
                            if x.rational != nil { report(with(.power(x * x, n + m)), right, Mistake(.multipliedExponents, "The base stays \(x.inline) when you multiply powers: only the exponents are added.", weight: 5)) }
                        } else {
                            report(with(.multiply([2, x])), right, Mistake(.multipliedExponents, "\(x.inline) times \(x.inline) is $\(x.latex)^{2}$, not $2\(x.latex)$.", weight: 4))
                            report(with(x), right, Mistake(.multipliedExponents, "\(x.inline) times \(x.inline) is $\(x.latex)^{2}$.", weight: 3))
                        }
                    } else if x != y, n == m, !n.isOne, x.rational != nil, y.rational != nil {
                        report(with(.power(x * y, n + m)), with(.power(x * y, n)), Mistake(.multipliedExponents, "The bases differ and the exponents are equal, so multiply the bases: $a^{n}b^{n}=(ab)^{n}$.", weight: 4))
                    }
                }
                // \sqrt{a}\sqrt{b}, \ln a\ln b, \frac{a}{b}\cdot\frac{c}{d}
                if case .root(let u, let n) = all[i], case .root(let v, let m) = all[j], n == m { report(with(.root(u + v, index: n)), with(.root(u * v, index: n)), Mistake(.rootOfProduct, "Multiplying roots multiplies what is inside: $\\sqrt{a}\\sqrt{b}=\\sqrt{ab}$.", weight: 4)) }
                if let (u, make) = logOf(all[i]), let (v, _) = logOf(all[j]) {
                    let hint = "A product of logarithms cannot be joined. Only a sum can: $\\ln a+\\ln b=\\ln(ab)$."
                    report(with(make(u + v)), nil, Mistake(.logOfProduct, hint, weight: 4))
                    report(with(make(u * v)), nil, Mistake(.logOfProduct, hint, weight: 4))
                }
                for (a, b) in [(all[i], all[j]), (all[j], all[i])] {
                    // n \ln a = \ln(na)
                    if let (u, make) = logOf(b), a.rational != nil || a.name != nil {
                        let right = with(make(.power(u, a)))
                        report(with(make(a * u)), right, Mistake(.logOfPower, "A factor in front of a logarithm becomes an exponent: $n\\ln a=\\ln a^{n}$.", weight: 5))
                    }
                    // a \sin b = \sin(ab)
                    if case .function(let name, let u) = b, name.isTrigonometric, a.rational != nil {
                        report(with(.function(name, a * u)), nil, Mistake(.functionIsNotFactor, "The factor \(a.inline) in front of \(Expr.function(name, u).inline) cannot move inside.", weight: 4))
                    }
                    // a \cdot \frac{b}{c} = \frac{ab}{ac}
                    if case .quotient(let p, let q) = b, a.terms.count == 1 {
                        if case .quotient = a { continue }
                        report(with(.quotient(a * p, a * q)), with(.quotient(a * p, q)), Mistake(.fractionScaling, "\(a.inline) only multiplies the numerator of \(b.inline).", weight: 4))
                        report(with(.quotient(p, a * q)), with(.quotient(a * p, q)), Mistake(.fractionScaling, "\(a.inline) multiplies the numerator of \(b.inline), not the denominator.", weight: 3))
                    }
                    if case .quotient(let p, let q) = a, case .quotient(let r, let s) = b {
                        report(with(.quotient(p * s, q * r)), with(.quotient(p * r, q * s)), Mistake(.invertedWrongFraction, "Multiplying fractions goes straight across: $\\frac{a}{b}\\cdot\\frac{c}{d}=\\frac{ac}{bd}$. Only a division turns one over.", weight: 4))
                        report(with(.quotient(p + r, q + s)), with(.quotient(p * r, q * s)), Mistake(.arithmetic, "Multiply the numerators and the denominators, do not add them.", weight: 3))
                    }
                }
            }
        }
        // 2x \cdot 3x with added numbers
        let numbers = all.compactMap(\.rational)
        if numbers.count == 2, all.count > 2 {
            report(.multiply([Expr(numbers[0] + numbers[1])] + all.filter { $0.rational == nil }), tidy(e), Mistake(.coefficient, "Multiply the numbers in front, \(Expr(numbers[0]).inline) and \(Expr(numbers[1]).inline), do not add them.", weight: 4))
        }
        // i \cdot i
        if all.filter({ $0 == .i }).count == 2 { report(.times(all.filter { $0 != .i }), tidy(e), Mistake(.imaginarySquare, "$i\\cdot i=i^{2}=-1$, not $1$.", weight: 5)) }
        // (2x)^{2} for 2x^{2}
        if case .power(let x, let n)? = all.last, n.rational != nil, all.count >= 2, all.dropLast().allSatisfy({ $0.rational != nil || $0.name != nil }) {
            report(.power(.times(all.dropLast() + [x]), n), tidy(e), Mistake(.powerOfProduct, "The exponent \(n.inline) only belongs to \(x.inline) here, not to \(Expr.times(Array(all.dropLast())).inline).", weight: 3))
        }
    }

    /// Base and exponent, also of a lone letter or number.
    private func base(_ e: Expr) -> (Expr, Expr)? {
        switch e {
        case .variable, .number, .constant(.e), .constant(.pi): return (e, .one)
        case .power(let a, let n): return (a, n)
        default: return nil
        }
    }

    private func quotient(_ e: Expr, _ a: Expr, _ b: Expr, _ report: Report) {
        // A fraction in a fraction
        if case .quotient(let p, let q) = a, case .quotient(let r, let s) = b {
            let right = Expr.quotient(p * s, q * r), hint = "Dividing by a fraction multiplies by its reciprocal: $\\frac{a}{b}:\\frac{c}{d}=\\frac{a}{b}\\cdot\\frac{d}{c}$."
            report(.quotient(q * r, p * s), right, Mistake(.invertedWrongFraction, hint + " Turn the second fraction over, not the first.", weight: 6))
            report(.quotient(p * r, q * s), right, Mistake(.invertedWrongFraction, hint + " The second fraction has to be turned over.", weight: 6))
        } else if case .quotient(let r, let s) = b {
            let right = Expr.quotient(a * s, r), hint = "Dividing by a fraction multiplies by its reciprocal: \(e.inline) is \(Expr.product([a, .quotient(s, r)]).inline)."
            report(.quotient(a * r, s), right, Mistake(.invertedWrongFraction, hint, weight: 5))
            report(.quotient(a, r * s), right, Mistake(.invertedWrongFraction, hint, weight: 4))
            report(.quotient(r, a * s), right, Mistake(.invertedWrongFraction, hint, weight: 3))
        } else if case .quotient(let p, let q) = a {
            let right = Expr.quotient(p, q * b)
            report(.quotient(p * b, q), right, Mistake(.invertedWrongFraction, "Dividing \(a.inline) by \(b.inline) multiplies the denominator by it.", weight: 5))
        }
        let below = b.factors, tops = a.terms
        if tops.count > 1 {
            // (a+b)/c = a/c + b
            let right = Expr.sum(tops.map { tidy(.quotient($0, b)) })
            for i in tops.indices {
                report(.sum(tops.indices.map { $0 == i ? .quotient(tops[$0], b) : tops[$0] }), right, Mistake(.illegalCancel, "Every term of the numerator is divided by \(b.inline), not only \(tops[i].unsigned.1.inline).", weight: 6))
                // (x+3)/x = 3
                if b.terms.count == 1, let q = algebra.form(.quotient(tops[i], b)), q.isPolynomial, !q.top.isZero {
                    let rest = Expr.total(tops.indices.filter { $0 != i }.map { tops[$0] })
                    report(rest, right, Mistake(.illegalCancel, "\(b.inline) is not a factor of the whole numerator \(a.inline), so it cannot be cancelled.", weight: 5))
                    // One factor of the denominator cancelled against one term
                    for (k, factor) in below.enumerated() where below.count > 1 {
                        guard let part = algebra.form(.quotient(tops[i], factor)), part.isPolynomial else { continue }
                        var others = below
                        others.remove(at: k)
                        report(.quotient(.sum(tops.indices.map { $0 == i ? algebra.expr(part) : tops[$0] }), .times(others)), right, Mistake(.illegalCancel, "\(factor.inline) has to divide every term of \(a.inline) before it cancels.", weight: 5))
                    }
                }
            }
        }
        if b.terms.count > 1 {
            let bottoms = b.terms
            // a/(b+c) = a/b + a/c
            report(.sum(bottoms.map { term in term.unsigned.isNegative ? .negative(.quotient(a, term.unsigned.1)) : .quotient(a, term) }), nil, Mistake(.addedFractions, "A sum in the denominator cannot be split: $\\frac{a}{b+c}$ is not $\\frac{a}{b}+\\frac{a}{c}$.", weight: 5))
            // (a+c)/(b+c) = a/b
            for (i, top) in tops.enumerated() {
                for (j, bottom) in bottoms.enumerated() where tops.count > 1 || bottoms.count > 1 {
                    guard let ratio = algebra.form(.quotient(top, bottom)), let c = ratio.constant, !c.isZero else { continue }
                    var (p, q) = (tops, bottoms)
                    p.remove(at: i)
                    q.remove(at: j)
                    let hint = "Only factors cancel, not terms: \(top.unsigned.1.inline) is part of a sum."
                    if c.isOne { report(.quotient(p.isEmpty ? .one : .total(p), .total(q)), nil, Mistake(.illegalCancel, hint, weight: 6)) }
                    let (n, m) = (Expr(Rational(c.top)), Expr(Rational(c.bottom)))
                    report(.quotient(.add(p + [n]), .add(q + [m])), nil, Mistake(.illegalCancel, hint, weight: 5))
                }
            }
        }
        // (x^{2}-9)/(x-3) = x-3
        if tops.count > 1, tops.count == b.terms.count, let right = algebra.form(e), right.isPolynomial {
            for sign in [1, -1] {
                let parts = zip(tops, b.terms).enumerated().map { i, pair in Expr.multiply([i == 0 ? .one : Expr(sign), .quotient(pair.0, pair.1)]) }
                report(.add(parts), algebra.expr(right), Mistake(.illegalCancel, "A fraction cannot be divided term by term. Factorise \(a.inline) first, then cancel the common factor.", weight: 6))
            }
        }
        // x/x = 0
        if let f = algebra.form(e), f.constant?.isOne == true { report(.zero, .one, Mistake(.illegalCancel, "\(a.inline) divided by itself is $1$, not $0$.", weight: 4)) }
        // Upside down
        report(.quotient(b, a), nil, Mistake(.invertedWrongFraction, "The fraction is upside down: \(a.inline) goes above and \(b.inline) below.", weight: 1))
        // x^{a}/x^{b}
        for p in a.factors {
            for q in below {
                guard let (x, n) = base(p), let (y, m) = base(q), x == y, !(n.isOne && m.isOne) else { continue }
                let rest = Expr.divide(.times(without(p, in: a.factors)), .times(without(q, in: below)))
                func with(_ new: Expr) -> Expr { rest.isOne ? new : .multiply([rest, new]) }
                let right = with(.raise(x, tidy(n - m))), hint = "Dividing powers of the same base subtracts the exponents: $\\frac{a^{m}}{a^{n}}=a^{m-n}$."
                report(with(.power(x, .quotient(n, m))), right, Mistake(.multipliedExponents, hint, weight: 5))
                report(with(.power(x, tidy(n + m))), right, Mistake(.multipliedExponents, hint, weight: 4))
                report(with(.power(x, tidy(m - n))), right, Mistake(.multipliedExponents, hint + " Here that is \((n - m).inline).", weight: 4))
                if x.rational != nil { report(with(.power(.one, tidy(n - m))), right, Mistake(.multipliedExponents, "The base stays \(x.inline) when you divide powers.", weight: 4)) }
            }
        }
        // \ln a / \ln b
        if let (u, make) = logOf(a), let (v, _) = logOf(b) {
            let hint = "A quotient of logarithms is not the logarithm of a quotient: $\\ln\\frac{a}{b}=\\ln a-\\ln b$."
            report(make(.quotient(u, v)), nil, Mistake(.logQuotient, hint, weight: 5))
            report(make(u) - make(v), nil, Mistake(.logQuotient, hint, weight: 5))
            report(.quotient(u, v), nil, Mistake(.logCancel, "The logarithms do not cancel: $\\frac{\\ln a}{\\ln b}$ is not $\\frac{a}{b}$.", weight: 5))
        }
        // \sin(2x)/2, \sin x / x
        if case .function(let name, let u) = a, name.isTrigonometric || name == .ln || name == .log {
            report(.function(name, tidy(.quotient(u, b))), nil, Mistake(.functionIsNotFactor, "The \(b.inline) below cannot cancel something inside \(a.inline).", weight: 5))
            if case .function(let other, let v) = b, u == v || name == other {
                let ratio = u == v ? nil : Expr.quotient(u, v)
                if let ratio { report(ratio, nil, Mistake(.functionIsNotFactor, "$\\\(name.rawValue)$ is a function, not a factor, so it does not cancel.", weight: 5)) }
            }
        }
        // \sin x/\cos x
        if case .function(let f, let u) = a, case .function(let g, let v) = b, u == v {
            if f == .sin, g == .cos { report(.function(.cot, u), .function(.tan, u), Mistake(.trigIdentity, "$\\frac{\\sin x}{\\cos x}=\\tan x$.", weight: 5)) }
            if f == .cos, g == .sin { report(.function(.tan, u), .function(.cot, u), Mistake(.trigIdentity, "$\\frac{\\cos x}{\\sin x}=\\cot x$.", weight: 5)) }
        }
        if a.isOne, case .function(let f, let u) = b {
            let pairs: [MathFunction: (MathFunction, [MathFunction])] = [.cos: (.sec, [.csc, .sin]), .sin: (.csc, [.sec, .cos]), .tan: (.cot, [])]
            if let (right, wrong) = pairs[f] { for name in wrong { report(.function(name, u), .function(right, u), Mistake(.trigIdentity, "$\\frac{1}{\\\(f.rawValue) x}=\\\(right.rawValue) x$.", weight: 4)) } }
        }
        // a/b \cdot c read as a/(bc)
        if case .function(.factorial, let n) = a, case .function(.factorial, let m) = b { report(.function(.factorial, tidy(.quotient(n, m))), tidy(e), Mistake(.counting, "Factorials do not cancel like that: write out \(a.inline) and \(b.inline).", weight: 5)) }
    }

    private func without(_ e: Expr, in all: [Expr]) -> [Expr] {
        var all = all
        if let i = all.firstIndex(of: e) { all.remove(at: i) }
        return all
    }

    private func power(_ e: Expr, _ a: Expr, _ n: Expr, _ report: Report) {
        let whole = n.int
        if case .sum(let terms) = a, let whole, whole >= 2, whole <= 6 {
            let right = tidy(e)
            let powers = Expr.sum(terms.map { term in term.unsigned.isNegative && whole % 2 == 0 ? .power(term.unsigned.1, n) : term.unsigned.isNegative ? .negative(.power(term.unsigned.1, n)) : .power(term, n) })
            let kept = Expr.sum(terms.map { term in term.unsigned.isNegative ? .negative(.power(term.unsigned.1, n)) : .power(term, n) })
            if terms.count == 2, whole == 2 {
                let (p, q) = (terms[0], terms[1]), middle = tidy(.multiply([2, p, q]))
                let rule = q.unsigned.isNegative ? "$(a-b)^{2}=a^{2}-2ab+b^{2}$" : "$(a+b)^{2}=a^{2}+2ab+b^{2}$"
                let hint = "\(rule), so the middle term \(middle.inline) is missing."
                report(powers, right, Mistake(.powerOfSum, hint, weight: 7))
                report(kept, right, Mistake(.powerOfSum, hint, weight: 7))
                let (pp, qq) = (Expr.power(p, 2), Expr.power(q, 2))
                report(.sum([pp, p * q, qq]), right, Mistake(.powerOfSum, "\(rule): the middle term is doubled, \(middle.inline).", weight: 6))
                report(.sum([pp, .multiply([2, p, q]), qq.negated]), right, Mistake(.powerOfSum, "\(rule): the last term is positive.", weight: 5))
                report(.sum([pp, .multiply([-2, p, q]), qq]), right, Mistake(.powerOfSum, "\(rule): check the sign of the middle term.", weight: 5))
                report(.sum([pp, .multiply([2, p, q]), q]), right, Mistake(.powerOfSum, "\(rule): the last term is squared as well.", weight: 4))
                report(.sum([pp, .multiply([2, p]), qq]), right, Mistake(.powerOfSum, "\(rule): the middle term is \(middle.inline).", weight: 4))
                report(.sum([pp, .multiply([2, q]), qq]), right, Mistake(.powerOfSum, "\(rule): the middle term is \(middle.inline).", weight: 4))
                // (2x+3)^{2} = 2x^{2}+12x+9
                if case .product(let factors) = p, let c = factors.first?.rational { report(.sum([.multiply([Expr(c), .power(.times(Array(factors.dropFirst())), 2)]), .multiply([2, p, q]), qq]), right, Mistake(.powerOfProduct, "\(p.inline) is squared as a whole: \(tidy(pp).inline).", weight: 5)) }
            } else {
                report(powers, right, Mistake(.powerOfSum, "A power of a sum is not the sum of the powers. Multiply the brackets out.", weight: 7))
                report(kept, right, Mistake(.powerOfSum, "A power of a sum is not the sum of the powers. Multiply the brackets out.", weight: 7))
            }
            report(.multiply([n, a]), right, Mistake(.powerOfSum, "\(e.inline) is \(a.inline) multiplied by itself, not \(n.inline) times \(a.inline).", weight: 4))
        }
        if case .product(let factors) = a {
            let right = Expr.product(factors.map { .power($0, n) })
            for i in factors.indices {
                report(.multiply(factors.indices.map { $0 == i ? factors[$0] : .power(factors[$0], n) }), right, Mistake(.powerOfProduct, "The exponent belongs to every factor, also to \(factors[i].inline): $(ab)^{n}=a^{n}b^{n}$.", weight: 6))
                if let c = factors[i].rational, let k = n.rational { report(.multiply(factors.indices.map { $0 == i ? Expr(c * k) : .power(factors[$0], n) }), right, Mistake(.powerOfProduct, "\(Expr.power(factors[i], n).inline) means \(factors[i].inline) times itself, not times \(n.inline).", weight: 5)) }
            }
        }
        if case .quotient(let p, let q) = a {
            let right = Expr.quotient(.power(p, n), .power(q, n)), hint = "The exponent belongs to numerator and denominator: $\\left(\\frac{a}{b}\\right)^{n}=\\frac{a^{n}}{b^{n}}$."
            report(.quotient(.power(p, n), q), right, Mistake(.powerOfProduct, hint, weight: 6))
            report(.quotient(p, .power(q, n)), right, Mistake(.powerOfProduct, hint, weight: 6))
        }
        if case .power(let x, let m) = a {
            let right = Expr.power(x, tidy(m * n)), hint = "A power of a power multiplies the exponents: $\\left(a^{m}\\right)^{n}=a^{mn}$."
            report(.power(x, tidy(m + n)), right, Mistake(.addedExponents, hint, weight: 6))
            report(.power(x, .power(m, n)), right, Mistake(.addedExponents, hint, weight: 5))
        }
        if case .negative(let u) = a, let whole {
            if whole % 2 == 0 { report(.negative(.power(u, n)), .power(u, n), Mistake(.wrongSign, "\(e.inline) is positive: an even power removes the minus.", weight: 5)) }
            else { report(.power(u, n), .negative(.power(u, n)), Mistake(.wrongSign, "\(e.inline) is negative: an odd power keeps the minus.", weight: 5)) }
        }
        if let value = n.rational {
            if value.isNegative {
                let size = Expr(-value), right = Expr.quotient(.one, .raise(a, size)), hint = "A negative exponent means one over: $a^{-n}=\\frac{1}{a^{n}}$."
                report(.negative(.raise(a, size)), right, Mistake(.negativeExponent, hint, weight: 6))
                report(.negative(right), right, Mistake(.negativeExponent, hint + " It does not make the number negative.", weight: 5))
                report(.raise(a, size), right, Mistake(.negativeExponent, hint, weight: 5))
                if a.rational != nil { report(.multiply([a, n]), right, Mistake(.negativeExponent, hint, weight: 4)) }
            }
            if value.isZero {
                report(.zero, .one, Mistake(.zeroExponent, "Anything to the power of $0$ is $1$, not $0$.", weight: 6))
                report(a, .one, Mistake(.zeroExponent, "Anything to the power of $0$ is $1$.", weight: 5))
            }
            if !value.isInteger, let q = value.bottom.int, let p = value.top.magnitude.int {
                let root = Expr.root(.raise(a, Expr(p)), index: Expr(q)), right = value.isNegative ? .quotient(.one, root) : root
                let hint = "A fraction as exponent is a root: $a^{\\frac{m}{n}}=\\sqrt[n]{a^{m}}$."
                report(.multiply([n, a]), right, Mistake(.fractionalExponent, hint, weight: 5))
                report(.quotient(.one, .power(a, Expr(q))), right, Mistake(.fractionalExponent, hint, weight: 4))
                if p > 1 { report(.root(.power(a, Expr(q)), index: Expr(p)), right, Mistake(.fractionalExponent, hint + " The denominator is the root.", weight: 5)) }
            }
            if let whole, whole > 1, let base = a.rational {
                report(Expr(base * Rational(whole)), tidy(e), Mistake(.arithmetic, "\(e.inline) means \(Expr.product(Array(repeating: a, count: min(whole, 4))).inline)\(whole > 4 ? " and so on" : ""), not $\(a.latex)\\cdot \(n.latex)$.", weight: 6))
                report(Expr(base + Rational(whole)), tidy(e), Mistake(.arithmetic, "\(e.inline) means \(a.inline) multiplied by itself \(whole) times.", weight: 3))
            }
            // i^{2}
            if a == .i, let whole, whole > 1 {
                let hint = whole == 2 ? "$i^{2}=-1$." : "$i^{2}=-1$, so the powers of $i$ go $i,-1,-i,1$ and start again."
                for wrong in [Expr.one, .minusOne, .i, .negative(.i)] { report(wrong, tidy(e), Mistake(.imaginarySquare, hint, weight: 5)) }
            }
        }
        if case .sum(let terms) = n, terms.count == 2 {
            let right = Expr.product(terms.map { $0.unsigned.isNegative ? .quotient(.one, .raise(a, $0.unsigned.1)) : .raise(a, $0) })
            let minus = terms[1].unsigned.isNegative
            report(minus ? .power(a, terms[0]) - .raise(a, terms[1].unsigned.1) : .raise(a, terms[0]) + .raise(a, terms[1]), right,
                   Mistake(.addedExponents, minus ? "A difference in the exponent is a quotient: $a^{m-n}=\\frac{a^{m}}{a^{n}}$." : "A sum in the exponent is a product: $a^{m+n}=a^{m}\\cdot a^{n}$.", weight: 6))
        }
        if a == .e {
            // e^{2\ln x} = 2x
            if case .product(let factors) = n, let log = factors.first(where: { logOf($0) != nil }), let (u, _) = logOf(log) {
                let rest = Expr.times(without(log, in: factors))
                report(.multiply([rest, u]), .power(u, rest), Mistake(.logCancel, "The factor \(rest.inline) becomes an exponent: $e^{n\\ln a}=a^{n}$.", weight: 6))
            }
            if case .sum(let terms) = n {
                for (i, term) in terms.enumerated() {
                    guard let (u, _) = logOf(term), terms.count == 2 else { continue }
                    let other = terms[1 - i]
                    report(u + .power(.e, other), .product([u, .power(.e, other)]), Mistake(.logCancel, "$e^{a+\\ln b}=b\\,e^{a}$: a sum in the exponent is a product.", weight: 6))
                    report(u + other, .product([u, .power(.e, other)]), Mistake(.logCancel, "$e^{a+\\ln b}=b\\,e^{a}$: only the logarithm goes away.", weight: 5))
                }
            }
        }
        // \sin^{2}x = \sin x^{2}
        if case .function(let name, let u) = a, name.isTrigonometric || name == .ln || name == .log {
            report(.function(name, .power(u, n)), nil, Mistake(name.isTrigonometric ? .functionIsNotFactor : .logOfPower, "The power belongs to the whole \(a.inline), not to what is inside.", weight: 5))
            if name == .ln || name == .log { report(.multiply([n, a]), nil, Mistake(.logOfPower, "$\\ln a^{n}=n\\ln a$ works for a power inside, not for \(e.inline).", weight: 5)) }
            if whole == 2 {
                func square(_ f: MathFunction) -> Expr { .power(.function(f, u), .two) }
                let wrong: [MathFunction: ([Expr], Expr, String)] = [
                    .sin: ([.one + square(.cos), square(.cos) - .one, .one - .function(.cos, u)], .one - square(.cos), "$\\sin^{2}x=1-\\cos^{2}x$"),
                    .cos: ([.one + square(.sin), square(.sin) - .one, .one - .function(.sin, u)], .one - square(.sin), "$\\cos^{2}x=1-\\sin^{2}x$"),
                    .tan: ([.one + square(.sec), .one - square(.sec)], square(.sec) - .one, "$\\tan^{2}x=\\sec^{2}x-1$"),
                    .sec: ([square(.tan) - .one, .one - square(.tan)], square(.tan) + .one, "$\\sec^{2}x=1+\\tan^{2}x$"),
                ]
                if let (all, right, fact) = wrong[name] { for e in all { report(e, right, Mistake(.trigIdentity, "Check the identity: \(fact).", weight: 5)) } }
            }
        }
    }

    private func root(_ e: Expr, _ a: Expr, _ index: Expr, _ report: Report) {
        if case .sum(let terms) = a {
            let hint = "A root of a sum is not the sum of the roots."
            report(.sum(terms.map { term in term.unsigned.isNegative ? .negative(.root(term.unsigned.1, index: index)) : .root(term, index: index) }), nil, Mistake(.rootOfSum, hint, weight: 7))
            // \sqrt{9+16} = 3+4 is found above; \sqrt{x^{2}+9} = x+3 needs the absolute value gone.
            report(.sum(terms.map { term in
                let size = term.unsigned.1
                let root = size.factors.map { factor -> Expr in if case .power(let x, let n) = factor, n == index { return x } else { return .root(factor, index: index) } }
                return term.unsigned.isNegative ? .negative(.times(root)) : .times(root)
            }), nil, Mistake(.rootOfSum, hint, weight: 7))
        }
        if case .product(let factors) = a, factors.count > 1 {
            let right = Expr.product(factors.map { .root($0, index: index) })
            for i in factors.indices { report(.product(factors.indices.map { $0 == i ? factors[$0] : .root(factors[$0], index: index) }), right, Mistake(.rootOfProduct, "The root belongs to every factor: $\\sqrt{ab}=\\sqrt{a}\\sqrt{b}$.", weight: 5)) }
        }
        if case .quotient(let p, let q) = a {
            let right = Expr.quotient(.root(p, index: index), .root(q, index: index))
            report(.quotient(.root(p, index: index), q), right, Mistake(.rootOfProduct, "The root belongs to numerator and denominator.", weight: 5))
            report(.quotient(p, .root(q, index: index)), right, Mistake(.rootOfProduct, "The root belongs to numerator and denominator.", weight: 5))
        }
        if let value = a.rational, index == .two {
            if value.isNegative { report(.negative(.root(Expr(-value), index: index)), tidy(e), Mistake(.complexNumber, "The root of a negative number is not real: $\\sqrt{-a}=i\\sqrt{a}$.", weight: 5)) }
            if let n = value.int, n > 3 {
                report(.quotient(a, .two), tidy(e), Mistake(.rootOfProduct, "A square root is not a half: which number times itself gives \(a.inline)?", weight: 4))
                // \sqrt{50} = 25\sqrt{2}
                for k in 2...max(2, Int(Double(min(n, 10_000)).squareRoot())) where n % (k * k) == 0 && n > k * k {
                    let rest = Expr.sqrt(Expr(n / (k * k)))
                    report(.product([Expr(k * k), rest]), .product([Expr(k), rest]), Mistake(.rootOfProduct, "$\\sqrt{\(k * k)}$ comes out of the root as $\(k)$.", weight: 5))
                    report(.product([Expr(n / (k * k)), .sqrt(Expr(k))]), .product([Expr(k), rest]), Mistake(.rootOfProduct, "$\\sqrt{\(n)}=\\sqrt{\(k * k)}\\cdot\\sqrt{\(n / (k * k))}$: the square comes out, the rest stays.", weight: 4))
                }
            }
        }
        if case .power(let x, let n) = a, let n = n.int, let k = index.int, n % k == 0, n != k {
            report(.power(x, Expr(n - k)), .power(x, Expr(n / k)), Mistake(.fractionalExponent, "Taking a root divides the exponent: $\\sqrt[n]{a^{m}}=a^{\\frac{m}{n}}$.", weight: 4))
            if let root = Expr(n).rational?.root(2), k == 2 { report(.power(x, Expr(root)), .power(x, Expr(n / k)), Mistake(.fractionalExponent, "Taking a square root halves the exponent \(Expr(n).inline).", weight: 5)) }
        }
    }

    private func function(_ e: Expr, _ name: MathFunction, _ a: Expr, _ report: Report) {
        let u = a
        switch name {
        case .ln, .log: logarithm(e, name == .ln ? .e : 10, a, report)
        case .abs:
            if let value = tidy(a).rational, value.isNegative { report(Expr(value), Expr(-value), Mistake(.absoluteValue, "An absolute value is never negative.", weight: 6)) }
            if case .sum(let terms) = a {
                report(.sum(terms.map { term in .function(.abs, term.unsigned.1) }), nil, Mistake(.absoluteValue, "$|a+b|$ is not $|a|+|b|$. Work out the inside first.", weight: 5))
                report(.sum(terms.map { $0.unsigned.1 }), nil, Mistake(.absoluteValue, "The bars do not just turn the minus inside into a plus. Work out the inside first.", weight: 4))
            }
        case .exp: power(.power(.e, a), .e, a, report)
        case .factorial:
            if case .product(let factors) = a, let c = factors.first { report(.multiply([c, .function(.factorial, .times(Array(factors.dropFirst())))]), nil, Mistake(.counting, "\(e.inline) is the factorial of all of \(a.inline).", weight: 4)) }
            if case .sum(let terms) = a { report(.sum(terms.map { .function(.factorial, $0) }), nil, Mistake(.counting, "A factorial of a sum is not the sum of the factorials.", weight: 4)) }
            if let n = a.int, n > 2, n < 20 { report(Expr(n * (n - 1)), tidy(e), Mistake(.counting, "\(e.inline) goes on down to $1$: \(Expr.product((1...min(n, 6)).reversed().map { Expr($0) }).inline)\(n > 6 ? " and so on" : "").", weight: 3)) }
            if a.isZero { report(.zero, .one, Mistake(.counting, "$0!=1$.", weight: 6)) }
        default: break
        }
        guard name.isTrigonometric || name.isInverseTrigonometric || [.sinh, .cosh, .tanh].contains(name) else { return }
        if case .sum(let terms) = u, terms.count > 1 {
            let (p, q) = (terms[0], Expr.total(Array(terms.dropFirst()))), minus = q.unsigned.isNegative
            func f(_ name: MathFunction, _ e: Expr) -> Expr { .function(name, e) }
            let rules: [MathFunction: String] = [.sin: "\\sin(a+b)=\\sin a\\cos b+\\cos a\\sin b", .cos: "\\cos(a+b)=\\cos a\\cos b-\\sin a\\sin b", .tan: "\\tan(a+b)=\\frac{\\tan a+\\tan b}{1-\\tan a\\tan b}"]
            let hint = "$\\\(name.rawValue)$ is a function, not a factor, so it does not spread over a sum." + (rules[name].map { " $\($0)$" } ?? "")
            report(minus ? f(name, p) - f(name, q.unsigned.1) : f(name, p) + f(name, q), nil, Mistake(.functionOfSum, hint, weight: 7))
            let size = q.unsigned.1, sign: (Expr) -> Expr = { minus ? $0.negated : $0 }
            if name == .sin {
                let right = f(.sin, p) * f(.cos, size) + sign(f(.cos, p) * f(.sin, size)), rule = "$\\sin(a\\pm b)=\\sin a\\cos b\\pm\\cos a\\sin b$"
                report(f(.sin, p) * f(.cos, size) + sign(f(.cos, p) * f(.sin, size)).negated, right, Mistake(.trigIdentity, "Check the sign: \(rule).", weight: 6))
                report(f(.sin, p) * f(.sin, size) + sign(f(.cos, p) * f(.cos, size)), right, Mistake(.trigIdentity, rule + ".", weight: 5))
            }
            if name == .cos {
                let right = f(.cos, p) * f(.cos, size) + sign(f(.sin, p) * f(.sin, size)).negated, rule = "$\\cos(a\\pm b)=\\cos a\\cos b\\mp\\sin a\\sin b$"
                report(f(.cos, p) * f(.cos, size) + sign(f(.sin, p) * f(.sin, size)), right, Mistake(.trigIdentity, "Check the sign: \(rule).", weight: 6))
                report(f(.sin, p) * f(.cos, size) + sign(f(.cos, p) * f(.sin, size)), right, Mistake(.trigIdentity, rule + ".", weight: 5))
            }
        }
        // \sin 2x
        if case .product(let factors) = u, let c = factors.first(where: { $0.rational != nil }) {
            let x = Expr.times(without(c, in: factors))
            func f(_ name: MathFunction, _ n: Int = 1) -> Expr { .raise(.function(name, x), Expr(n)) }
            var right: Expr?, rule = ""
            if c.int == 2 {
                switch name {
                case .sin: (right, rule) = (.product([2, f(.sin), f(.cos)]), "\\sin 2x=2\\sin x\\cos x")
                case .cos: (right, rule) = (f(.cos, 2) - f(.sin, 2), "\\cos 2x=\\cos^{2}x-\\sin^{2}x=2\\cos^{2}x-1=1-2\\sin^{2}x")
                case .tan: (right, rule) = (.quotient(.multiply([2, f(.tan)]), .one - f(.tan, 2)), "\\tan 2x=\\frac{2\\tan x}{1-\\tan^{2}x}")
                default: break
                }
                if name == .sin { report(.product([f(.sin), f(.cos)]), right, Mistake(.trigIdentity, "The factor $2$ is missing: $\(rule)$.", weight: 6)) }
                if name == .cos {
                    let two = Expr.two
                    for wrong in [f(.cos, 2) + f(.sin, 2), f(.sin, 2) - f(.cos, 2), two * f(.sin, 2) - .one, .one - two * f(.cos, 2), two * f(.cos, 2) + .one, .one + two * f(.sin, 2), .one - f(.sin, 2), f(.cos, 2) - .one, .product([two, f(.cos), f(.sin)])] {
                        report(wrong, right, Mistake(.trigIdentity, "Check the identity: $\(rule)$.", weight: 5))
                    }
                }
                if name == .tan { report(.quotient(.multiply([2, f(.tan)]), .one + f(.tan, 2)), right, Mistake(.trigIdentity, "Check the sign: $\(rule)$.", weight: 5)) }
            }
            report(.multiply([c, f(name)]), right, Mistake(.functionIsNotFactor, "The \(c.inline) is inside \(e.inline) and cannot come out in front." + (rule.isEmpty ? "" : " $\(rule)$"), weight: 6))
        }
        if u.unsigned.isNegative {
            let plain = Expr.function(name, u.unsigned.1), isEven = name == .cos || name == .sec || name == .cosh
            report(isEven ? plain.negated : plain, isEven ? plain : plain.negated, Mistake(.trigIdentity, isEven ? "$\\\(name.rawValue)(-x)=\\\(name.rawValue) x$: the minus disappears." : "$\\\(name.rawValue)(-x)=-\\\(name.rawValue) x$: the minus comes out in front.", weight: 6))
        }
        // Values
        guard u.variables.isEmpty, name.isTrigonometric else { return }
        let value = tidy(e), hint = "Check the value of \(e.inline)."
        if value != e {
            let partner: [MathFunction: MathFunction] = [.sin: .cos, .cos: .sin, .tan: .cot, .cot: .tan, .sec: .csc, .csc: .sec]
            if let other = partner[name] { report(.function(other, u), value, Mistake(.trigValue, hint + " This is \(Expr.function(other, u).inline).", weight: 5)) }
            report(.negative(e), value, Mistake(.trigValue, hint + " The sign depends on the quadrant.", weight: 5))
            for wrong in [Expr.zero, .one, .minusOne, .quotient(1, 2), .quotient(.sqrt(2), 2), .quotient(.sqrt(3), 2), .sqrt(3), .quotient(.sqrt(3), 3), .quotient(.one, .sqrt(2))] { report(wrong, value, Mistake(.trigValue, hint, weight: 3)) }
        }
        if let number = u.rational, !number.isZero {
            report(.function(name, .degrees(u)), nil, Mistake(.degreesOrRadians, "Without a degree sign the angle \(u.inline) is in radians. Write \(Expr.degrees(u).inline) if you mean degrees.", weight: 5, isNotation: true))
        }
        if case .degrees(let inner) = u { report(.function(name, inner), value, Mistake(.degreesOrRadians, "\(u.inline) is an angle in degrees. This result belongs to \(inner.inline) radians.", weight: 5)) }
    }

    private func logarithm(_ e: Expr, _ base: Expr, _ a: Expr, _ report: Report) {
        func log(_ u: Expr) -> Expr { if case .function(let name, _) = e { return .function(name, u) } else { return .log(base: base, u) } }
        if case .sum(let terms) = a, terms.count > 1 {
            let (p, q) = (terms[0], Expr.total(Array(terms.dropFirst())))
            let hint = "The logarithm of a sum cannot be split. Only a product can: $\\ln(ab)=\\ln a+\\ln b$."
            report(q.unsigned.isNegative ? log(p) - log(q.unsigned.1) : log(p) + log(q), nil, Mistake(.logOfSum, hint, weight: 7))
            report(q.unsigned.isNegative ? .quotient(log(p), log(q.unsigned.1)) : .product([log(p), log(q)]), nil, Mistake(.logOfSum, hint, weight: 5))
        }
        if case .product(let factors) = a, factors.count > 1 {
            let (p, q) = (factors[0], Expr.times(Array(factors.dropFirst()))), right = log(p) + log(q)
            report(.product([log(p), log(q)]), right, Mistake(.logOfProduct, "The logarithm of a product is a sum: $\\ln(ab)=\\ln a+\\ln b$.", weight: 7))
            report(.product([p, log(q)]), right, Mistake(.logOfProduct, "A factor inside does not come out in front: $\\ln(ab)=\\ln a+\\ln b$.", weight: 6))
            report(log(p) - log(q), right, Mistake(.logOfProduct, "The logarithm of a product is a sum: $\\ln(ab)=\\ln a+\\ln b$.", weight: 5))
        }
        if case .quotient(let p, let q) = a {
            let right = log(p) - log(q), hint = "The logarithm of a quotient is a difference: $\\ln\\frac{a}{b}=\\ln a-\\ln b$."
            report(.quotient(log(p), log(q)), right, Mistake(.logQuotient, hint, weight: 7))
            report(log(p) + log(q), right, Mistake(.logQuotient, hint, weight: 5))
            report(log(q) - log(p), right, Mistake(.logQuotient, hint + " The denominator is subtracted.", weight: 5))
            report(.quotient(log(p), q), right, Mistake(.logQuotient, hint, weight: 5))
        }
        if case .power(let x, let n) = a {
            let right = Expr.multiply([n, log(x)]), hint = "An exponent inside a logarithm comes to the front: $\\ln a^{n}=n\\ln a$."
            report(.power(log(x), n), right, Mistake(.logOfPower, hint, weight: 6))
            report(.multiply([n, x]), right, Mistake(.logCancel, hint, weight: 4))
            if x == base { report(.multiply([n, x]), n, Mistake(.logCancel, "$\\ln e^{a}=a$: logarithm and power undo each other.", weight: 5)) }
        }
        if a.isOne { report(.one, .zero, Mistake(.logBase, "The logarithm of $1$ is $0$, because $a^{0}=1$.", weight: 6)) }
        if a == base { report(.zero, .one, Mistake(.logBase, "The logarithm of the base itself is $1$.", weight: 6)) }
        if base != .e, let b = base.rational, a.rational != nil, !b.isZero {
            let hint = "\(e.inline) asks: \(base.inline) to which power is \(a.inline)?"
            report(.quotient(a, base), tidy(e), Mistake(.logBase, hint + " It is not a division.", weight: 6))
            report(.log(base: a, base), tidy(e), Mistake(.logBase, hint + " The base is \(base.inline).", weight: 5))
            if let n = b.int, abs(n) < 60 { report(.power(a, base), tidy(e), Mistake(.logBase, hint, weight: 3)) }
        }
        if base != .e {
            report(.quotient(.function(.ln, base), .function(.ln, a)), .quotient(.function(.ln, a), .function(.ln, base)), Mistake(.logBase, "Changing the base puts it below: $\\log_{b}a=\\frac{\\ln a}{\\ln b}$.", weight: 5))
            if base == 10 { report(.function(.ln, a), nil, Mistake(.logBase, "$\\log$ has base $10$ and $\\ln$ has base $e$.", weight: 2)) }
        }
    }
}
