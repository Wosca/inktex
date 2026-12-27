import Foundation

/// Stops long searches. A page has to be checked while the pen is still moving.
final class Budget {
    private let end: UInt64
    private var count = 0
    private(set) var isSpent = false

    /// No time at all: it only counts whether a line is right, so nothing has to look for a slip.
    let isTrial: Bool

    init(milliseconds: Double) { (end, isTrial) = (Deadline.now + UInt64(milliseconds * 1e6), milliseconds <= 0) }

    func check() -> Bool {
        count += 1
        if count & 3 == 0, Deadline.now > end { isSpent = true }
        return !isSpent
    }
}

/// Common slips in rewriting an expression. Each is a rule that is wrong, applied to one part.
struct Slips {
    let algebra: Algebra
    let budget: Budget

    typealias Report = (_ wrong: Expr, _ right: Expr?, _ mistake: Mistake) -> Void

    /// Calls `report` for every slip at every part of `e`, with the whole expression rebuilt around it.
    func visit(_ e: Expr, _ report: @escaping Report) {
        walk(e, { $0 }, report, 0)
        powersOfSums(e, report)
        negativeExponents(e, report)
        zeroExponents(e, report)
        lostExponents(e, report)
        carried(e, report)
    }

    /// `\frac{a^{-2}}{b^{-3}} = \frac{a^{2}}{b^{3}}`: the minus signs are left out in every exponent.
    private func negativeExponents(_ e: Expr, _ report: Report) {
        var bases = Set<Expr>()
        func turned(_ change: (Expr, Rational) -> Expr) -> Expr {
            e.map { node in
                guard case .power(let a, let n) = node, let value = n.rational, value.isNegative else { return node }
                bases.insert(a)
                return change(a, -value)
            }
        }
        let wrong = turned { .raise($0, Expr($1)) }
        guard bases.count > 1 else { return }
        report(wrong, tidy(e), Mistake(.negativeExponent, "A negative exponent means one over: $a^{-n}=\\frac{1}{a^{n}}$. The minus only goes away when the power moves across the fraction bar.", weight: 6))
        // 2^{-1}+3^{-1} = -5
        for wrong in [turned { .negative(.raise($0, Expr($1))) }, turned { .multiply([Expr(-$1), $0]) }] { report(wrong, tidy(e), Mistake(.negativeExponent, "A negative exponent means one over: $a^{-n}=\\frac{1}{a^{n}}$.", weight: 6)) }
    }

    /// `2^{0}+3^{0} = 0` or `5`
    private func zeroExponents(_ e: Expr, _ report: Report) {
        var count = 0
        func turned(_ change: (Expr) -> Expr) -> Expr {
            e.map { node in
                guard case .power(let a, let n) = node, n.isZero else { return node }
                count += 1
                return change(a)
            }
        }
        let wrong = [turned { _ in .zero }, turned { $0 }]
        guard count > 2 else { return }
        report(wrong[0], tidy(e), Mistake(.zeroExponent, "Anything to the power of $0$ is $1$, not $0$.", weight: 6))
        report(wrong[1], tidy(e), Mistake(.zeroExponent, "Anything to the power of $0$ is $1$, not the number itself.", weight: 6))
    }

    /// `\sqrt{3+4}` for `\sqrt{3^{2}+4^{2}}`
    private func lostExponents(_ e: Expr, _ report: Report) {
        var powers: [Expr] = []
        let wrong = e.map { node in
            guard case .power(let a, let n) = node, let n = n.int, n > 1, a.variables.isEmpty else { return node }
            powers.append(node)
            return a
        }
        guard powers.count > 1, powers.count < 5 else { return }
        let name = powers.allSatisfy { if case .power(_, 2) = $0 { return true } else { return false } } ? "squares" : "exponents"
        // For (-1)^{3}-3(-1)^{2} = 2, the square was taken as negative.
        let isOne = powers.contains { if case .power(let a, _) = $0 { return a.rational == -.one } else { return false } }
        report(wrong, e, Mistake(.powerOfProduct, "The \(name) are missing: it is \(powers.dropLast().map(\.inline).joined(separator: ", ")) and \(powers.last!.inline).", weight: isOne ? 4 : 7))
    }

    /// `(n+1)^{3}-(n-1)^{3} = 2`: who takes the powers one by one does so in every bracket.
    private func powersOfSums(_ e: Expr, _ report: Report) {
        var count = 0
        let wrong = e.map { node in
            guard case .power(.sum(let terms), let n) = node, let n = n.int, n > 1, n < 7 else { return node }
            count += 1
            return .sum(terms.map { term in term.unsigned.isNegative && n % 2 == 1 ? .negative(.power(term.unsigned.1, Expr(n))) : .power(term.unsigned.1, Expr(n)) })
        }
        if count > 1 { report(wrong, tidy(e), Mistake(.powerOfSum, "A power of a sum is not the sum of the powers. Multiply the brackets out.", weight: 7)) }
    }

    /// `3(x-1)-2(x+2)` as `3x-1-2x-2`: every bracket opened in the same wrong way.
    /// - Parameter turnsSigns: Whether a minus in front still changed the signs. Else it is `3x-1-2x+2`.
    func everyBracket(_ e: Expr, atLeast least: Int = 2, turnsSigns: Bool = true) -> (wrong: Expr, right: Expr, mistake: Mistake)? {
        var hint: String?, count = 0
        let wrong = Expr.sum(e.terms.flatMap { term -> [Expr] in
            let (isNegative, size) = term.unsigned
            guard case .product(let all) = size, let k = all.firstIndex(where: { $0.terms.count > 1 }), all.filter({ $0.terms.count > 1 }).count == 1 else { return [term] }
            let front = Expr.times(all.enumerated().filter { $0.offset != k }.map(\.element)), terms = all[k].terms
            count += 1
            hint = hint ?? "The \(front.rational == nil ? "factor" : "number") in front multiplies every term in the brackets: \(size.inline) is \(tidy(size).inline)."
            return [Expr.multiply([isNegative ? front.negated : front, terms[0]])] + terms.dropFirst().map { isNegative && turnsSigns ? $0.negated : $0 }
        })
        guard count >= least, let hint else { return nil }
        return (wrong, .sum(e.openedTerms.map(tidy)), Mistake(.partialDistribution, hint, weight: 7))
    }

    private func walk(_ e: Expr, isUnderMinus: Bool = false, _ rebuild: @escaping (Expr) -> Expr, _ report: @escaping Report, _ depth: Int) {
        guard depth < 12, budget.check() else { return }
        // 15\% is kept with a 10^{2} that nobody has written.
        if let share = e.percentage { return report(rebuild(share), nil, Mistake(.arithmetic, "\(e.inline) means \(share.inline) divided by $100$.", weight: 3)) }
        rules(e, isUnderMinus: isUnderMinus) { wrong, right, mistake in if budget.check() { report(rebuild(wrong), right.map(rebuild), mistake) } }
        let isMinus: Bool
        if case .negative = e { isMinus = true } else { isMinus = false }
        let children = e.children
        for i in children.indices where !children[i].children.isEmpty {
            walk(children[i], isUnderMinus: isMinus, { new in
                var all = children
                all[i] = new
                return rebuild(e.with(all))
            }, report, depth + 1)
        }
    }

    /// `3x-1-2x+2` and `3x-3-2x+4` have the same value, but nobody who wrote the second one was after the first.
    func isAnotherSum(_ wrong: Expr, than written: Expr) -> Bool {
        guard wrong.terms.count > 2, wrong.terms.count == written.terms.count, !wrong.variables.isEmpty else { return false }
        func parts(_ e: Expr) -> [Fraction] { e.terms.compactMap { term in algebra.form(term).flatMap { $0.isPolynomial && $0.top.terms.count == 1 ? $0 : nil } } }
        var rest = parts(written)
        let own = parts(wrong)
        guard rest.count == written.terms.count, own.count == rest.count else { return false }
        for part in own { if let k = rest.firstIndex(of: part) { rest.remove(at: k) } }
        return !rest.isEmpty
    }

    private func tidy(_ e: Expr) -> Expr { algebra.form(e).map(algebra.expr) ?? e }

    // MARK: Rules by kind of expression

    /// `isUnderMinus`: a minus stands in front, so signs are looked at together with it.
    private func rules(_ e: Expr, isUnderMinus: Bool, _ report: Report) {
        switch e {
        case .sum(let all):
            sum(e, all, report)
            for turnsSigns in [true, false] {
                guard var found = everyBracket(e, turnsSigns: turnsSigns) else { break }
                found.mistake.weight = 5
                report(found.wrong, found.right, found.mistake)
            }
            order(e, all, report)
        case .product(let all):
            if !isUnderMinus {
                distribution(e, all, isNegative: false, report)
                intoEveryBracket(all, isNegative: false, report)
            }
            product(e, all, report)
        case .negative(let a):
            negative(e, a, report)
            if case .product(let all) = a {
                distribution(e, all, isNegative: true, report)
                intoEveryBracket(all, isNegative: true, report)
            }
        case .quotient(let a, let b): quotient(e, a, b, report)
        case .power(let a, let n): power(e, a, n, report)
        case .root(let a, let index): root(e, a, index, report)
        case .function(let name, let a): function(e, name, a, report)
        case .log(let base, let a): logarithm(e, base, a, report)
        case .list(.mixed, let all): mixed(e, all[0], all[1], report)
        case .binomial(let n, let k):
            // \binom{6}{3} = \frac{6\cdot 5\cdot 4}{3}
            if let n = n.int, let k = k.int, k > 1, k <= n, k < 12, n < 60 {
                let top = Expr.times((0..<k).map { Expr(n - $0) }), below = (1...k).reversed().map(String.init).joined(separator: "\\cdot ")
                report(Expr(n * k), tidy(e), Mistake(.counting, "\(e.inline) is \(Expr.quotient(.product((0..<k).map { Expr(n - $0) }), .function(.factorial, Expr(k))).inline), not $\(n)\\cdot \(k)$.", weight: 6))
                for wrong in [top, top / Expr(k)] { report(wrong, tidy(e), Mistake(.counting, "The denominator is $\(k)!=\(below)$\(wrong == top ? "" : ", not only $\(k)$").", weight: 5)) }
            }
            // \binom{n}{2} = \frac{n(n+1)}{2}
            if n.int == nil, let k = k.int, (2...4).contains(k) {
                func product(_ step: Int) -> Expr { .multiply((0..<k).map { tidy(n + Expr(step * $0)) }) }
                let below = Expr.function(.factorial, Expr(k)), right = tidy(e), next = tidy(n - 1).inline
                report(product(-1), right, Mistake(.counting, "The product is right, but \(e.inline) also has \(below.inline) in the denominator.", weight: 6))
                for step in [0, 1] { report(product(step) / below, right, Mistake(.counting, "In \(e.inline), every factor above is one less than the one before: after \(n.inline) comes \(next).", weight: 6)) }
            }
            report(n / k, tidy(e), Mistake(.counting, "\(e.inline) is not the fraction $\(Expr.quotient(n, k).latex)$, but $\\frac{n!}{k!\\,(n-k)!}$ with $n=\(n.latex)$ and $k=\(k.latex)$.", weight: 5))
            report(.function(.factorial, n) / .function(.factorial, k), tidy(e), Mistake(.counting, "$\\binom{n}{k}$ is $\\frac{n!}{k!\\,(n-k)!}$: divide by \(Expr.function(.factorial, tidy(n - k)).inline) as well.", weight: 6))
            report(.function(.factorial, n) / .function(.factorial, n - k), tidy(e), Mistake(.counting, "$\\binom{n}{k}$ is $\\frac{n!}{k!\\,(n-k)!}$: divide by \(Expr.function(.factorial, k).inline) as well.", weight: 6))
        default: break
        }
    }

    /// `x(x+2)+3(x+2) = (x+2)\cdot 3x` and `x(x-2)+3(2-x) = (x-2)(x+3)`
    private func commonBracket(_ first: Expr, _ second: Expr, _ with: (Expr) -> Expr, _ report: Report) {
        let (a, b) = (first.unsigned.1.factors, second.unsigned.1.factors)
        func isBracket(_ e: Expr) -> Bool { e.terms.count > 1 || e.name.map(Bracket.letters.contains) == true }
        guard a.count + b.count > 2, a.count < 5, b.count < 5, let i = a.firstIndex(where: isBracket), let j = b.firstIndex(where: isBracket), let p = algebra.form(a[i]), let q = algebra.form(b[j]), p == q || p == -q else { return }
        func rest(_ all: [Expr], _ k: Int, _ isNegative: Bool) -> Expr {
            let left = Expr.times(all.indices.filter { $0 != k }.map { all[$0] })
            return isNegative ? .negative(left) : left
        }
        let own = rest(a, i, first.unsigned.isNegative), other = rest(b, j, second.unsigned.isNegative), common = a[i]
        func times(_ x: Expr) -> Expr { with(.multiply([common, x])) }
        guard p == q else {
            return report(times(own + other), times(own - other), Mistake(.wrongSign, "\(b[j].inline) is \(Expr.negative(common).inline), so the sign in front of \(other.unsigned.1.inline) changes.", weight: 6))
        }
        // x(x+2)+(x+2) = x(x+2) has lost a term.
        if !own.unsigned.1.isOne, !other.unsigned.1.isOne {
            let isSum = own.unsigned.isNegative == other.unsigned.isNegative
            report(times(.multiply([own, other])), times(own + other), Mistake(.factoring, "Without \(common.inline), \(own.unsigned.1.inline) and \(other.unsigned.1.inline) are left. They are still \(isSum ? "added" : "subtracted"), not multiplied.", weight: 8))
        }
        report(with(.multiply([.power(common, .two), own + other])), times(own + other), Mistake(.factoring, "\(common.inline) is in both terms, but it is taken out only once.", weight: 6))
    }

    private func sum(_ e: Expr, _ all: [Expr], _ report: Report) {
        if all.contains(where: \.unsigned.1.isMixedNumber) { mixed(terms: all, report) }
        // (x+3)^{2}+(x-3)^{2} = 12x
        for (i, term) in all.enumerated().dropFirst() where term.isProductOfSums && !term.unsigned.isNegative {
            report(.sum(all.enumerated().map { $0 == i ? $1.negated : $1 }), e, Mistake(.wrongSign, "There is a plus in front of \(term.inline), not a minus.", weight: 4))
        }
        // (x+3)^{2}-(x-3)^{2} = (x+3-x-3)(x+3+x-3)
        if all.count == 2, case .power(let u, .two) = all[0], case .negative(.power(let v, .two)) = all[1], case .sum(let terms) = v {
            let difference = Expr.sum([u, .negative(v)]), right = Expr.sum(u.terms + terms.map(\.negated)), sum = Expr.sum(u.terms + terms)
            report(.product([.sum(u.terms + [terms[0].negated] + terms.dropFirst()), sum]), .product([right, sum]), Mistake(.minusNotDistributed, "The minus holds for the whole bracket: \(difference.inline) is \(right.inline).", weight: 8, isLiteral: true))
        }
        if let squares = OpenedSquares(e, algebra), squares.count > 1 { for wrong in squares.results { report(wrong, tidy(e), squares.mistake) } }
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
        // 3!+4! = 7!
        if all.count == 2, case .function(.factorial, let n) = all[0], case .function(.factorial, let m) = all[1], n.int != nil, m.int != nil {
            report(.function(.factorial, tidy(n + m)), tidy(e), Mistake(.counting, "Factorials are not added like that. Work out each of them first: \(all[0].inline) is \(tidy(all[0]).inline) and \(all[1].inline) is \(tidy(all[1]).inline).", weight: 5))
        }
        // x+x+x = x^{3}
        if all.count > 1, all[0].factors.count == 1, !all[0].isFractional, !all[0].unsigned.isNegative, all[0].rational == nil, all.allSatisfy({ $0 == all[0] }) {
            let right = Expr.multiply([Expr(all.count), all[0]])
            report(.power(all[0], Expr(all.count)), right, Mistake(.unlikeTerms, "\(e.inline) counts how many \(all[0].inline) there are: \(right.inline). Only multiplying gives \(Expr.power(all[0], Expr(all.count)).inline).", weight: 6))
        }
        func without(_ indices: [Int], adding new: Expr) -> Expr { .add(all.indices.filter { !indices.contains($0) }.map { all[$0] } + [new]) }
        // \frac{1}{2}+\frac{1}{3}+\frac{1}{4} = \frac{3}{9}
        if parts.count > 2, parts.count == all.count, Set(parts.map(\.bottom)).count > 1 {
            report(.quotient(.add(parts.map { signed($0.top, $0.isNegative) }), .add(parts.map(\.bottom))), tidy(e), Mistake(.addedFractions, "Fractions need a common denominator before you add them. Do not add the denominators.", weight: 7))
        }
        for (k, p) in parts.enumerated() {
            for q in parts.dropFirst(k + 1) where budget.check() {
                let top = Expr.add([signed(p.top, p.isNegative), signed(q.top, q.isNegative)]), pair = [all[p.at], all[q.at]]
                let right = without([p.at, q.at], adding: tidy(.sum(pair)))
                let isSame = p.bottom == q.bottom, isMinus = p.isNegative != q.isNegative
                let hint = isSame ? "The denominator \(p.bottom.inline) stays. Only the numerators are \(isMinus ? "subtracted" : "added")." : "Fractions need a common denominator before you \(isMinus ? "subtract" : "add") them: \(Expr.sum(pair).inline)."
                if isSame { for bottom in [Expr.add([p.bottom, q.bottom]), .multiply([p.bottom, q.bottom])] { report(without([p.at, q.at], adding: .quotient(top, bottom)), right, Mistake(.addedFractions, hint, weight: 6)) } }
                report(without([p.at, q.at], adding: .quotient(top, .add([p.bottom, q.bottom]))), right, Mistake(.addedFractions, hint + " Do not add the denominators.", weight: 5))
                report(without([p.at, q.at], adding: .quotient(top, .add([p.bottom, signed(q.bottom, q.isNegative)]))), right, Mistake(.addedFractions, hint + " Do not subtract the denominators.", weight: 4))
                // \frac{1}{4}+\frac{1}{6} = \frac{1}{10}
                // \frac{1}{x}-\frac{1}{x+h} = \frac{1}{h}
                if p.top == q.top, isMinus, !isSame { for bottom in [p.bottom - q.bottom, q.bottom - p.bottom] { report(without([p.at, q.at], adding: .quotient(p.top, tidy(bottom))), right, Mistake(.addedFractions, hint + " Do not subtract the denominators.", weight: 5)) } }
                if p.top == q.top, p.isNegative == q.isNegative { report(without([p.at, q.at], adding: signed(.quotient(p.top, .add([p.bottom, q.bottom])), p.isNegative)), right, Mistake(.addedFractions, hint + " Do not add the denominators.", weight: 5)) }
                if p.bottom != q.bottom {
                    report(without([p.at, q.at], adding: .quotient(top, .multiply([p.bottom, q.bottom]))), right, Mistake(.fractionScaling, hint + " When the denominator changes, the numerator changes too.", weight: 5))
                    report(without([p.at, q.at], adding: .quotient(top, tidy(.list(.lcm, [p.bottom, q.bottom])))), right, Mistake(.fractionScaling, hint + " When the denominator changes, the numerator changes too.", weight: 5))
                    for bottom in [p.bottom, q.bottom] { report(without([p.at, q.at], adding: .quotient(top, bottom)), right, Mistake(.fractionScaling, hint, weight: 2)) }
                    let own = Expr.add([signed(.multiply([p.top, p.bottom]), p.isNegative), signed(.multiply([q.top, q.bottom]), q.isNegative)])
                    let crossed = Expr.add([signed(.multiply([p.top, q.bottom]), p.isNegative), signed(.multiply([q.top, p.bottom]), q.isNegative)])
                    // \frac{1}{x}-\frac{1}{y} = \frac{x-y}{xy}
                    let hint = p.top == q.top && p.isNegative != q.isNegative ? "Over one denominator, the numerator is \(crossed.inline), not \(tidy(own).inline): each numerator is multiplied by the other denominator."
                        : "Each numerator is multiplied by the other denominator, not by its own: \(p.top.inline) by \(q.bottom.inline) and \(q.top.inline) by \(p.bottom.inline)."
                    report(without([p.at, q.at], adding: .quotient(own, .multiply([p.bottom, q.bottom]))), right, Mistake(.fractionScaling, hint, weight: p.isNegative == q.isNegative ? 7 : 6))
                    // \frac{a}{a-b}+\frac{b}{b-a} = \frac{a+b}{a-b}
                    if q.bottom.terms.count > 1, algebra.form(p.bottom) == algebra.form(q.bottom.negated) {
                        let turned = signed(.quotient(q.top, p.bottom), !q.isNegative)
                        let hint = "\(q.bottom.inline) is \(Expr.negative(p.bottom).inline), so \(all[q.at].inline) is \(turned.inline)."
                        for bottom in [p.bottom, q.bottom] { report(without([p.at, q.at], adding: .quotient(top, bottom)), right, Mistake(.wrongSign, hint, weight: 7)) }
                    }
                }
            }
            // 2+\frac{1}{3} = \frac{3}{3}
            for i in all.indices where i != p.at && budget.check() && !parts.contains(where: { $0.at == i }) && !algebra.divisions.contains(all[p.at].unsigned.1) {
                let top = Expr.add([all[i], signed(p.top, p.isNegative)])
                report(without([i, p.at], adding: .quotient(top, p.bottom)), without([i, p.at], adding: tidy(.sum([all[i], all[p.at]]))),
                       Mistake(.fractionScaling, "Write \(all[i].unsigned.1.inline) with the denominator \(p.bottom.inline) first, then \(p.isNegative || all[i].unsigned.isNegative ? "subtract" : "add").", weight: 3))
            }
        }

        if !parts.isEmpty { withoutBrackets(all, parts.map(\.bottom), report) }
        // \sqrt{50}-\sqrt{18}+\sqrt{8} = \sqrt{40}
        let inside = all.compactMap { term -> Expr? in if case .root(let u, .two) = term.unsigned.1 { return signed(u, term.unsigned.isNegative) } else { return nil } }
        if all.count > 2, inside.count == all.count { report(.root(.add(inside), index: .two), nil, Mistake(.rootOfSum, "A sum of roots cannot be put under one root. Simplify each root first, then count equal ones.", weight: 5)) }

        // Terms that do not go together
        for i in all.indices {
            for j in all.indices where j > i && budget.check() {
                let (na, a) = all[i].unsigned, (nb, b) = all[j].unsigned
                guard !a.isZero, !b.isZero else { continue }
                let (ca, ra) = coefficient(a), (cb, rb) = coefficient(b)
                let total = (na ? -ca : ca) + (nb ? -cb : cb)
                let pair = Expr.sum([all[i], all[j]])
                func with(_ new: Expr) -> Expr { without([i, j], adding: new) }
                // \sqrt{16}+9 = \sqrt{16+9}. With letters it may be an equation.
                for (root, count, term, isMinus) in [(ra, ca, all[j], na), (rb, cb, all[i], nb)] {
                    guard !isMinus, case .root(let u, let n) = root, term.unsigned.1.terms.count == 1, !term.contains(where: isRoot) else { continue }
                    let known = tidy(root)
                    report(with(.multiply([Expr(count), .root(u + term, index: n)])), nil, Mistake(.rootOfSum, "Only \(u.inline) is under the root\(known.rational != nil ? ": \(root.inline) is \(known.inline)" : ", \(term.unsigned.1.inline) is not").", weight: pair.variables.isEmpty ? 5 : 2))
                }
                if ra != rb {
                    powersOfTen(a, b, total, isMinus: na != nb, with, report)
                    // 5^{2}-3^{2} = 2^{2}
                    if case .power(let x, let n) = a, case .power(let y, let m) = b, n == m, let k = n.int, k != 0, k != 1, abs(k) < 6, !na, x.rational != nil, y.rational != nil {
                        report(with(.power(nb ? x - y : x + y, n)), with(tidy(pair)), Mistake(.powerOfSum, "Powers come before \(nb ? "minus" : "plus"): work out \(a.inline) and \(b.inline) first, then \(nb ? "subtract" : "add").", weight: 5))
                    }
                    // Any rule fits powers of -1.
                    if let (x, _) = powerOf(ra), let (y, _) = powerOf(rb), x == y, x.rational?.magnitude == .one { continue }
                    // \frac{x+1}{2}-\frac{x-1}{3} can be put together.
                    if [a, b].contains(where: { if case .quotient(let top, _) = $0 { return top.terms.count > 1 } else { return false } }) { continue }
                    let same = sameKind(a, b, isMinus: na != nb), kind: MistakeKind = same != nil && (a.isFractional || b.isFractional) ? .addedFractions : .unlikeTerms
                    let hint = values(a, b, isMinus: na != nb) ?? same ?? "\(a.inline) and \(b.inline) are not like terms, so they cannot be put together."
                    // 2x+3y = 5xy can hardly be meant as an equation, but a+b = 2ab can.
                    let plain = ca.isOne || cb.isOne ? 3 : 5
                    if ra == .one || rb == .one {
                        guard algebra.form(ra == .one ? rb : ra)?.constant == nil else { continue }
                        let isPlainNumber = pair.variables.isEmpty
                        report(with(.multiply([Expr(total), ra == .one ? rb : ra])), nil, Mistake(kind, hint, weight: isPlainNumber && pair.functions.isEmpty ? 6 : 3))
                        // 5+x = 5x. As an equation it has a solution.
                        if !na, !nb, !(ra == .one ? ca : cb).isOne { report(with(.multiply([Expr(ca * cb), ra == .one ? rb : ra])), nil, Mistake(kind, hint, weight: isPlainNumber ? 5 : 2)) }
                    } else {
                        report(with(.multiply([Expr(total), ra, rb])), nil, Mistake(kind, hint, weight: plain))
                        // mg+ma = mga
                        if !ra.variables.isDisjoint(with: rb.variables), let all = commonMultiple(ra, rb) {
                            report(with(.multiply([Expr(total), all])), nil, Mistake(kind, hint, weight: plain))
                            for whole in [all, .multiply([ra, rb])] { for count in na == nb ? [ca * cb] : [ca * cb, -ca * cb] { report(with(.multiply([Expr(count), whole])), nil, Mistake(kind, hint, weight: 3)) } }
                        }
                        // 5xy-2x = 3y
                        if nb, !na, !ra.variables.isDisjoint(with: rb.variables), powerOf(ra)?.0 != powerOf(rb)?.0 || powerOf(ra) == nil, let f = algebra.form(ra / rb), f.isPolynomial, f.constant == nil {
                            report(with(.multiply([Expr(total), algebra.expr(f)])), nil, Mistake(kind, hint, weight: 3))
                        }
                        if let (x, n) = powerOf(ra), let (y, m) = powerOf(rb), x == y, !n.isZero, !m.isZero {
                            report(with(.multiply([Expr(total), .power(x, tidy(n + m))])), nil, Mistake(kind, hint + " Exponents are only added when you multiply.", weight: max(4, plain)))
                            report(with(.multiply([Expr(ca * cb), .power(x, tidy(n + m))])), nil, Mistake(kind, hint + " Exponents are only added when you multiply.", weight: 4))
                            report(with(.multiply([Expr(total), ra])), nil, Mistake(kind, hint, weight: 2))
                            report(with(.multiply([Expr(total), rb])), nil, Mistake(kind, hint, weight: 2))
                            // x^{5}-x^{2} = x^{3}
                            if nb, !na, let k = algebra.form(n - m), !k.isZero { report(with(.multiply([Expr(total), .raise(x, algebra.expr(k))])), nil, Mistake(kind, hint, weight: 2)) }
                            if na != nb, let k = algebra.form(na ? m - n : n - m), !k.isZero { report(with(.multiply([Expr(ca * cb), .raise(x, algebra.expr(k))])), nil, Mistake(kind, hint + " Exponents are only subtracted when you divide.", weight: 4)) }
                        }
                    }
                } else if ra != .one {
                    let right = Expr.multiply([Expr(total), ra])
                    if let (x, n) = powerOf(ra) {
                        let hint = "Adding like terms keeps the power: \(pair.inline) counts how many \(ra.inline) there are."
                        report(with(.multiply([Expr(total), .power(x, tidy(n + n))])), with(right), Mistake(.unlikeTerms, hint, weight: ca.isOne || cb.isOne ? 4 : 5))
                        report(with(.multiply([Expr(ca * cb), .power(x, tidy(n + n))])), with(right), Mistake(.unlikeTerms, hint, weight: ca.isOne && cb.isOne ? 4 : 5))
                    }
                    if ca.isOne || cb.isOne, na != nb, ca != cb || all.count == 2 { report(with(Expr((ca.isOne ? cb : ca) * (na && !ca.isOne || nb && !cb.isOne ? -1 : 1))), with(right), Mistake(.unlikeTerms, "\(ra.inline) on its own counts as $1\(ra.terms.count > 1 ? "\\left(\(ra.latex)\\right)" : ra.latex)$, so \(pair.inline) is \(right.inline).", weight: 4)) }
                    // 5x-2x = 3
                    report(with(Expr(total)), with(right), Mistake(.unlikeTerms, "\(pair.inline) counts how many \(ra.inline) there are, so the \(ra.inline) stays.", weight: 5))
                }
                if ra != rb { commonBracket(all[i], all[j], with, report) }
                // 3a-3 = a
                if !na, nb, !b.isOne, !pair.variables.isEmpty, a.terms.count == 1, b.terms.count == 1, let f = algebra.form(a / b), f.isPolynomial, f.constant == nil {
                    report(with(algebra.expr(f)), nil, Mistake(.unlikeTerms, "Only dividing takes the factor \(b.inline) away from \(a.inline). Subtracting does not.", weight: ra == .one || rb == .one ? 5 : 3))
                }
                logarithms(a, na, b, nb, pair, with, report)
                // \sin 45^{\circ}+\sin 45^{\circ} = \sin 90^{\circ}
                if na == nb, ra == rb, ca.isOne, cb.isOne, case .function(let f, let u) = ra, f.isTrigonometric {
                    let double = Expr.multiply([2, ra])
                    report(with(.function(f, tidy(.multiply([2, u])))), with(double), Mistake(.functionOfSum, "\(pair.inline) counts how many \(ra.inline) there are: \(double.inline). The angles are not added.", weight: 5))
                }
                // \sin 2x+\sin x = \sin 3x
                if ca.isOne, cb.isOne, !na, case .function(let f, let u) = ra, case .function(f, let v) = rb, u != v, f.isTrigonometric {
                    report(with(.function(f, tidy(nb ? u - v : u + v))), nil, Mistake(.functionOfSum, "\(a.inline) and \(b.inline) belong to different angles, so they cannot be put together.", weight: 2))
                }
                // \sqrt{a}+\sqrt{b}
                if case .root(let u, let n) = ra, case .root(let v, let m) = rb, n == m, !na {
                    let under = Expr.root(nb ? u - v : u + v, index: n)
                    if u == v, !nb {
                        let hint = "Equal roots add like equal letters: count how many \(ra.inline) there are. What is under the root stays."
                        report(with(.multiply([Expr(total), under])), with(.multiply([Expr(total), ra])), Mistake(.rootOfSum, hint, weight: 5))
                        report(with(under), with(.multiply([Expr(total), ra])), Mistake(.rootOfSum, hint, weight: 5))
                    } else if u != v {
                        if ca.isOne, cb.isOne { report(with(under), nil, Mistake(.rootOfSum, "\(a.inline) and \(b.inline) cannot be put under one root. That only works for products.", weight: 4)) }
                        report(with(.multiply([Expr(total), .root(u + v, index: n)])), nil, Mistake(.unlikeTerms, "\(ra.inline) and \(rb.inline) are different roots, so \(a.inline) and \(b.inline) cannot be put together.", weight: 5))
                    }
                }
                // \sin^{2}x+\cos^{2}x = 2
                if case .power(.function(let f, let u), .two) = a, case .power(.function(let g, let v), .two) = b, u == v, !na, !nb, Set([f, g]) == [.sin, .cos] {
                    for wrong in [Expr.two, .zero] { report(with(wrong), with(.one), Mistake(.trigIdentity, "Check the identity: $\\sin^{2}x+\\cos^{2}x=1$.", weight: 6)) }
                }
                // \sin^{2}30^{\circ}+\cos^{2}60^{\circ} = 1
                if case .power(.function(let f, let u), .two) = a, case .power(.function(let g, let v), .two) = b, !na, !nb, Set([f, g]) == [.sin, .cos], algebra.form(u) != algebra.form(v) {
                    report(with(.one), nil, Mistake(.trigIdentity, "$\\sin^{2}x+\\cos^{2}x=1$ needs the same angle in both parts. Here the angles are \(u.inline) and \(v.inline).", weight: 7))
                }
                // \cosh^{2}x+\sinh^{2}x = 1
                if case .power(.function(let f, let u), .two) = a, case .power(.function(let g, let v), .two) = b, u == v, na == nb, Set([f, g]) == [.sinh, .cosh] {
                    report(with(na ? .minusOne : .one), nil, Mistake(.trigIdentity, "Check the sign: $\\cosh^{2}x-\\sinh^{2}x=1$.", weight: 6))
                }
                // \binom{n}{k}+\binom{n}{k+1} = \binom{n+1}{k}
                if case .binomial(let n, let k) = a, case .binomial(let m, let j) = b, n == m, !na, !nb, let step = algebra.form(j - k)?.constant?.int, abs(step) == 1, n.int == nil || k.int == nil {
                    let (low, high) = step > 0 ? (k, j) : (j, k), above = tidy(n + 1), right = Expr.binomial(above, high)
                    for wrong in [Expr.binomial(above, low), .binomial(above, tidy(high + 1)), .binomial(tidy(2 * n), tidy(low + high)), .binomial(n, tidy(low + high)), .binomial(tidy(n + 2), high)] { report(with(wrong), with(right), Mistake(.counting, "Pascal's triangle: two neighbours give the entry below them, \(right.inline). The larger of the two lower numbers stays.", weight: 6)) }
                }
                // \sin^{2}x - \cos^{2}x and friends
                if case .power(.function(let f, let u), let n) = a, case .power(.function(let g, let v), let m) = b, u == v, n == m, n.int == 2, na != nb, Set([f, g]) == [.sin, .cos] {
                    let double = Expr.function(.cos, .multiply([2, u]))
                    let sine = Expr.function(.sin, .multiply([2, u]))
                    for wrong in [sine, sine.negated] { report(with(wrong), with((na ? g : f) == .cos ? double : double.negated), Mistake(.trigIdentity, "$\\sin 2x=2\\sin x\\cos x$. A difference of squares belongs to the cosine: $\\cos 2x=\\cos^{2}x-\\sin^{2}x$.", weight: 5)) }
                    report(with(na ? .minusOne : .one), with((na ? g : f) == .cos ? double : double.negated), Mistake(.trigIdentity, "$\\sin^{2}x+\\cos^{2}x=1$, but here there is a minus.", weight: 4))
                }
            }
        }
        // 1-\sin^{2}x, 1+\tan^{2}x and 3-3\sin^{2}x
        if all.count == 2 {
            for (one, other) in [(all[0], all[1]), (all[1], all[0])] {
                let (isNegative, size) = other.unsigned, (count, plain) = coefficient(size)
                // 1-2\sin^{2}x = \cos^{2}x
                if one.isOne, isNegative, !count.isOne, case .power(.function(let f, let u), .two) = plain, f == .sin || f == .cos {
                    let rest = Expr.power(.function(f == .sin ? .cos : .sin, u), .two), double = Expr.function(.cos, tidy(.multiply([2, u])))
                    report(rest, count == 2 ? f == .sin ? double : double.negated : nil, Mistake(.trigIdentity, "\(Expr.sum([one, plain.negated]).inline) is \(rest.inline), but here \(size.inline) is taken away.", weight: 2))
                }
                guard one.unsigned.1.rational == count, case .power(.function(let f, let u), let n) = plain, n.int == 2 else { continue }
                func square(_ name: MathFunction) -> Expr { count.isOne ? .power(.function(name, u), .two) : .multiply([Expr(count), .power(.function(name, u), .two)]) }
                let facts: [MathFunction: (Expr, Expr, String)] = [
                    .sin: (square(.cos), square(.cos).negated, "$\\sin^{2}x+\\cos^{2}x=1$"), .cos: (square(.sin), square(.sin).negated, "$\\sin^{2}x+\\cos^{2}x=1$"),
                    .tan: (square(.sec), square(.sec).negated, "$1+\\tan^{2}x=\\sec^{2}x$"), .sec: (square(.tan), square(.tan).negated, "$1+\\tan^{2}x=\\sec^{2}x$"),
                    .cot: (square(.csc), square(.csc).negated, "$1+\\cot^{2}x=\\csc^{2}x$"), .csc: (square(.cot), square(.cot).negated, "$1+\\cot^{2}x=\\csc^{2}x$"),
                ]
                guard let (plus, minus, identity) = facts[f] else { continue }
                // 1+\cot^{2}x = \sec^{2}x
                if !isNegative, !one.unsigned.isNegative, f == .tan || f == .cot { report(square(f == .tan ? .csc : .sec), plus, Mistake(.trigIdentity, "Check the identity: \(identity).", weight: 7)) }
                if isNegative {
                    report(one.unsigned.isNegative ? size.negated : size, nil, Mistake(.trigIdentity, "Check the identity: \(identity).", weight: 4))
                    // 1-\sin^{2}x = \cos x
                    if f == .sin || f == .cos, !one.unsigned.isNegative, count.isOne, case .power(let root, _) = plus { report(root, plus, Mistake(.trigIdentity, "\(e.inline) is \(plus.inline): the square stays.", weight: 5)) }
                }
                if !count.isOne, let own = [plus, minus].first(where: { Compare.values($0, e) == .equal }), case let bare = tidy(own / Expr(count)) { report(bare, own, Mistake(.coefficient, "The factor \(Expr(count.magnitude).inline) got lost.", weight: 6)) }
                for wrong in [plus, minus] { report(wrong, nil, Mistake(.trigIdentity, "Check the identity: \(identity). It does not fit \(e.inline) with these signs.", weight: isNegative ? 3 : 4)) }
                if count.isOne { report(.power(one.unsigned.isNegative == isNegative ? one + .function(f, u) : one - .function(f, u), .two), nil, Mistake(.trigIdentity, "\(e.inline) is not the square of a difference. Use \(identity).", weight: 2)) }
            }
        }
        // One sign
        for i in all.indices where !all[i].isZero {
            var rest = all
            rest[i] = all[i].negated
            // \sqrt{13^{2}-5^{2}} = \sqrt{194}
            if i > 0, case .negative(.power(let a, _)) = all[i], a.rational != nil, all[0].rational == nil { report(.sum(rest), tidy(e), Mistake(.wrongSign, "\(all[i].unsigned.1.inline) is subtracted here, not added.", weight: 7)) }
            report(.sum(rest), tidy(e), Mistake(.wrongSign, "Check the sign of \(all[i].unsigned.1.inline).", weight: -2))
        }
    }

    /// `3.2\cdot 10^{4}+5\cdot 10^{3} = 8.2\cdot 10^{4}`: only equal powers of ten can be counted together.
    private func powersOfTen(_ a: Expr, _ b: Expr, _ total: Rational, isMinus: Bool, _ with: (Expr) -> Expr, _ report: Report) {
        func split(_ e: Expr) -> (Rational, Int)? {
            guard e.isStandardForm, case let (c, power) = coefficient(e), case .power(_, let n) = power, let n = n.int else { return nil }
            return (c, n)
        }
        guard let (c, n) = split(a), let (d, m) = split(b), n != m, abs(n - m) < 9, case let (small, large) = (min(n, m), max(n, m)), let shift = Rational(10).raised(to: small - large) else { return }
        let value = (n < m ? c : d) * shift, same = Expr.product([.decimal(value, places: value.decimalPlaces ?? 0), .power(10, Expr(large))])
        let hint = "Write both with the same power of ten before you \(isMinus ? "subtract" : "add"): \((n < m ? a : b).inline) is \(same.inline)."
        for k in [n, m, n + m] { report(with(.multiply([Expr(total), .power(10, Expr(k))])), nil, Mistake(.unlikeTerms, hint, weight: 7)) }
    }

    // MARK: Order of operations

    private func order(_ e: Expr, _ all: [Expr], _ report: Report) {
        func merged(_ i: Int, _ new: Expr) -> Expr {
            var rest = all
            rest.replaceSubrange((i - 1)...i, with: [new])
            return .total(rest)
        }
        for i in all.indices.dropFirst() where budget.check() {
            let (isNegative, size) = all[i].unsigned, before = all[i - 1], join = isNegative ? "subtract" : "add"
            // 2+3\cdot 4 = 5\cdot 4
            if before.rational != nil, size.rational == nil || algebra.divisions.contains(size), isCalculation(size), let wrong = first(size, { isNegative ? before - $0 : before + $0 }) {
                report(merged(i, wrong), tidy(e), Mistake(.orderOfOperations, "\(work(size)) before you \(join): first \(size.inline), then the rest.", weight: 4))
            }
            // 12-5\cdot 2+3 = 7\cdot 5
            if i + 1 < all.count, let c = before.rational, let d = all[i + 1].rational, size.factors.count == 2, let p = size.factors[0].rational, let q = size.factors[1].rational {
                var rest = all
                rest.replaceSubrange((i - 1)...(i + 1), with: [.product([algebra.number(isNegative ? c - p : c + p), algebra.number(q + d)])])
                report(.total(rest), tidy(e), Mistake(.orderOfOperations, "Multiply before you add or subtract: first \(size.inline), then the rest.", weight: 5))
            }
            // 24\div 4+2 = 24\div 6
            let (isMinus, start) = before.unsigned
            if let c = all[i].rational, start.rational == nil || algebra.divisions.contains(start), isCalculation(start), let wrong = last(start, { $0 + Expr(isMinus ? -c : c) }) {
                report(merged(i, isMinus ? .negative(wrong) : wrong), tidy(e), Mistake(.orderOfOperations, "\(work(start)) before you \(join): first \(start.inline), then the rest.", weight: 4))
            }
            // 10-4+3 = 10-7, 10-4-3 = 10-1
            if i + 1 < all.count, isNegative, all[i].variables.isEmpty, all[i + 1].variables.isEmpty, algebra.form(all[i])?.constant != nil, algebra.form(all[i + 1])?.constant != nil {
                var rest = all
                let (isAlsoMinus, next) = all[i + 1].unsigned
                rest[i + 1] = all[i + 1].negated
                report(.sum(rest), tidy(e), Mistake(.orderOfOperations, "Work from left to right: \(next.inline) is \(isAlsoMinus ? "subtracted as well" : "added, not subtracted").", weight: 4))
            }
            // 7-(-3) = 4
            if case .negative(let inner) = all[i], inner.unsigned.isNegative {
                var rest = all, isProduct = false
                rest[i] = all[i].negated
                if case .product = inner { isProduct = true }
                report(.sum(rest), tidy(e), Mistake(.wrongSign, "Check \(Expr.sum([before, all[i]]).inline): minus \(isProduct ? "times minus" : "a negative number") is plus.", weight: 6))
            }
        }
    }

    /// `3\cdot 4` and `2(x+1)`, but not `3x`, where nothing is left to work out.
    private func isCalculation(_ e: Expr) -> Bool { !e.children.isEmpty && (e.variables.isEmpty || e.factors.contains { $0.terms.count > 1 }) }

    private func work(_ e: Expr) -> String {
        let divides = e.contains(where: algebra.divisions.contains), multiplies = e.contains { if case .product = $0 { return true } else { return false } }
        return divides && multiplies ? "Multiply and divide" : divides ? "Divide" : multiplies ? "Multiply" : "Work out the power"
    }

    /// With the number that stands first changed: `3\cdot 4\div 6`, `3^{2}`.
    private func first(_ e: Expr, _ change: (Expr) -> Expr) -> Expr? {
        switch e {
        case .number, .decimal: return change(e)
        case .product(let all): return first(all[0], change).map { .product([$0] + all.dropFirst()) }
        case .power(let a, let n): return first(a, change).map { .power($0, n) }
        case .quotient(let a, let b): return algebra.divisions.contains(e) ? first(a, change).map { .quotient($0, b) } : e.rational == nil ? nil : change(e)
        default: return nil
        }
    }

    /// With the number that stands last changed.
    private func last(_ e: Expr, _ change: (Expr) -> Expr) -> Expr? {
        switch e {
        case .number, .decimal: return change(e)
        case .product(let all): return last(all[all.count - 1], change).map { .product(all.dropLast() + [$0]) }
        case .quotient(let a, let b): return algebra.divisions.contains(e) ? last(b, change).map { .quotient(a, $0) } : e.rational == nil ? nil : change(e)
        default: return nil
        }
    }

    // MARK: Logarithms, minus signs and products

    /// Rules that turn a sum of logarithms into one.
    private func logarithms(_ a: Expr, _ na: Bool, _ b: Expr, _ nb: Bool, _ pair: Expr, _ with: (Expr) -> Expr, _ report: Report) {
        // 2\ln x+\ln 3 = \ln((3x)^{2})
        for (p, q) in [(a, b), (b, a)] {
            guard case .product(let factors) = p, let n = factors.first, factors.count == 2, let (u, make) = logOf(factors[1]), let (v, other) = logOf(q), make(.variable("x")) == other(.variable("x")), !na || p == b else { continue }
            let hint = "The factor \(n.inline) only stands in front of \(factors[1].inline), so only \(u.inline) gets it as an exponent."
            let joined = nb ? (p == a ? Expr.quotient(u, v) : .quotient(v, u)) : .multiply([v, u]), right = nb ? (p == a ? Expr.quotient(.power(u, n), v) : .quotient(v, .power(u, n))) : .multiply([v, .power(u, n)])
            report(with(make(.power(joined, n))), with(make(right)), Mistake(.logOfPower, hint, weight: 6))
            report(with(.multiply([n, make(joined)])), with(make(right)), Mistake(.logOfPower, "The factor \(n.inline) only stands in front of \(factors[1].inline), not in front of \(q.inline).", weight: 6))
        }
        joined(a, na, b, nb, with, report)
        // 1+\log 5 = \log 6
        for (log, count, isMinus) in [(a, b, na), (b, a, nb)] {
            guard let (u, make) = logOf(log), let base = Self.base(of: log), count.name != nil || count.rational != nil else { continue }
            let isUnder = log == a ? nb : na, power = Expr.raise(base, isUnder ? count.negated : count)
            if isMinus, isUnder { continue }
            let hint = "\(count.inline) is not a logarithm yet: \(make(.raise(base, count)).inline) is \(count.inline). Only logarithms can be joined."
            for wrong in isMinus ? [count - u, .quotient(count, u)] : isUnder ? [u - count, .quotient(u, count)] : [u + count, .multiply([count, u])] { report(with(make(wrong)), with(make(tidy(isMinus ? .quotient(power, u) : .multiply([power, u])))), Mistake(.logOfSum, hint, weight: pair.variables.isEmpty ? 5 : 2)) }
        }
        guard let (u, make) = logOf(a), let (v, other) = logOf(b), make(.variable("x")) == other(.variable("x")), !na else { return }
        if nb {
            let right = with(make(tidy(.quotient(u, v)))), hint = "Subtracting logarithms divides what is inside: $\\ln a-\\ln b=\\ln\\frac{a}{b}$."
            report(with(make(u - v)), right, Mistake(.logOfSum, hint, weight: 5))
            report(with(.quotient(u, v)), right, Mistake(.logCancel, hint + " The logarithm stays.", weight: 5))
            if u != v { report(with(.quotient(a, b)), right, Mistake(.logQuotient, hint, weight: 5)) }
            report(with(make(.product([u, v]))), right, Mistake(.logQuotient, hint, weight: 4))
        } else {
            let right = with(make(tidy(.multiply([u, v])))), hint = "Adding logarithms multiplies what is inside: $\\ln a+\\ln b=\\ln(ab)$."
            report(with(make(u + v)), right, Mistake(.logOfSum, hint, weight: 5))
            report(with(u * v), right, Mistake(.logCancel, hint + " The logarithm stays.", weight: 5))
            if u != v { report(with(.product([a, b])), right, Mistake(.logOfProduct, hint, weight: 4)) }
            report(with(make(.quotient(u, v))), right, Mistake(.logQuotient, hint, weight: 3))
        }
    }

    /// `2\ln x-\ln y = \ln(2x-y)` and `4\ln x+4\ln y = \ln(x^{4}+y^{4})`
    private func joined(_ a: Expr, _ na: Bool, _ b: Expr, _ nb: Bool, _ with: (Expr) -> Expr, _ report: Report) {
        func parts(_ e: Expr) -> (count: Expr, inside: Expr, make: (Expr) -> Expr)? {
            if case .product(let all) = e, all.count == 2, let (u, make) = logOf(all[1]) { return (all[0], u, make) }
            return logOf(e).map { (.one, $0.0, $0.1) }
        }
        guard !na, let p = parts(a), let q = parts(b), !(p.count.isOne && q.count.isOne), p.make(.variable("x")) == q.make(.variable("x")) else { return }
        let (first, second) = (Expr.raise(p.inside, p.count), Expr.raise(q.inside, q.count)), factor = p.count.isOne ? q.count : p.count
        let hint = (nb ? "Subtracting logarithms divides what is inside" : "Adding logarithms multiplies what is inside") + ", and the factor \(factor.inline) in front becomes an exponent."
        let whole = nb ? Expr.quotient(first, second) : .multiply([first, second]), right = with(p.make(whole.variables.isEmpty ? tidy(whole) : whole))
        for (u, v) in [(first, second), (.multiply([p.count, p.inside]), .multiply([q.count, q.inside]))] {
            report(with(p.make(nb ? u - v : u + v)), right, Mistake(.logOfSum, hint, weight: 5))
        }
    }

    private static func base(of log: Expr) -> Expr? {
        switch log {
        case .function(.ln, _): return .e
        case .function(.log, _): return 10
        case .log(let base, _): return base
        default: return nil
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

    /// `\sin 30^{\circ}+\cos 60^{\circ}`: both have a value that is known.
    private func values(_ a: Expr, _ b: Expr, isMinus: Bool) -> String? {
        guard a.variables.isEmpty, b.variables.isEmpty, !a.functions.union(b.functions).isEmpty else { return nil }
        let (p, q) = (tidy(a), tidy(b))
        guard p != a, q != b, p.functions.isEmpty, q.functions.isEmpty else { return nil }
        return "Work out the values first: \(a.inline) is \(p.inline) and \(b.inline) is \(q.inline). Then \(isMinus ? "subtract" : "add")."
    }

    /// `\frac{x}{2}` and `\frac{x}{3}` are like terms that only look different.
    private func sameKind(_ a: Expr, _ b: Expr, isMinus: Bool) -> String? {
        guard let p = algebra.form(a), let q = algebra.form(b), let ratio = (try? algebra.divide(p, q))?.constant else { return nil }
        if a.isFractional || b.isFractional { return "Fractions need a common denominator before you \(isMinus ? "subtract" : "add") them: \((isMinus ? a - b : a + b).inline)." }
        let isPower = powerOf(a)?.1.isOne == false, end = ". Then \(isMinus ? "subtract" : "add")."
        // 2^{x+2} is 4\cdot 2^{x}, and \sqrt{8} is 2\sqrt{2}.
        for (x, y, k) in [(a, b, ratio), (b, a, ratio.inverse ?? ratio)] where k.isInteger && k > .one {
            return "\(isPower ? "Write both with the same power" : "Simplify") first: \(x.inline) is \(Expr.product([Expr(k), y]).inline)" + end
        }
        let changed = [a, b].filter { tidy($0) != $0 }
        return changed.isEmpty ? nil : "Simplify first: " + changed.map { "\($0.inline) is \(tidy($0).inline)" }.joined(separator: " and ") + end
    }

    /// `mga` for `mg` and `ma`
    private func commonMultiple(_ a: Expr, _ b: Expr) -> Expr? {
        guard let p = algebra.form(a), let q = algebra.form(b), p.isPolynomial, q.isPolynomial, p.top.terms.count == 1, q.top.terms.count == 1, let rest = try? algebra.divide(q, Fraction(Poly.gcd(p.top, q.top))) else { return nil }
        return .multiply([a, algebra.expr(rest)])
    }

    private func powerOf(_ e: Expr) -> (Expr, Expr)? {
        switch e {
        case .variable, .apply: return (e, .one)
        case .power(let a, let n) where n.rational != nil || a.variables.isEmpty: return (a, n)
        default: return nil
        }
    }

    /// `\frac{x+1}{x-2}-1 = \frac{x+1-x-2}{x-2}`: over one denominator, the minus belongs to all that is subtracted.
    private func withoutBrackets(_ all: [Expr], _ bottoms: [Expr], _ report: Report) {
        let whole = Set(bottoms).count == 1 ? bottoms[0] : bottoms.allSatisfy(\.variables.isEmpty) ? tidy(.list(.lcm, bottoms)) : tidy(.product(bottoms))
        /// What a term gives above the common denominator, as the student would expand it.
        func pieces(_ term: Expr) -> [Expr] {
            var top = term.unsigned.1, factor = whole
            if case .quotient(let a, let b) = top { (top, factor) = (a, bottoms.count == 2 && !whole.variables.isEmpty && bottoms[0] != bottoms[1] ? bottoms.first { $0 != b }! : tidy(whole / b)) }
            return (factor.terms.count == 1 ? top.terms.map { $0 * factor } : top.terms.count == 1 ? factor.terms.map { $0 * top } : tidy(top * factor).terms).map(tidy)
        }
        let tops = all.map(pieces)
        for i in all.indices.dropFirst() where all[i].unsigned.isNegative && tops[i].count > 1 {
            var written: [Expr] = []
            for j in all.indices { for (k, piece) in tops[j].enumerated() { written.append(all[j].unsigned.isNegative && (j != i || k == 0) ? piece.negated : piece) } }
            let hint = "The minus belongs to all of \(Expr.total(tops[i]).inline). Put it in brackets, so that every sign inside changes."
            report(.quotient(.sum(written), whole), tidy(.sum(all)), Mistake(.minusNotDistributed, hint, weight: 7))
        }
    }

    private func negative(_ e: Expr, _ a: Expr, _ report: Report) {
        // (x+3)^{2}-(x-3)^{2} = 2x^{2}+18
        if a.isProductOfSums {
            // 10-2(3-5) = 6
            let value = a.variables.isEmpty ? algebra.form(a)?.constant : nil
            let why = value.map { $0.isNegative ? "\(a.inline) is \(algebra.number($0).inline), and minus a negative number is plus." : "The minus in front of \(a.inline) got lost." }
            report(a, e, Mistake(.minusNotDistributed, why ?? "The minus in front of \(a.inline) got lost: it changes the sign of every term that comes out of it.", weight: 6))
        }
        // -(x-1)(x+5) = -x^{2}+4x-5
        if a.isProductOfSums, let f = algebra.form(a), f.isPolynomial, case .sum(let all) = algebra.expr(f), all.count < 5 {
            let hint = "The minus in front of \(a.inline) changes the sign of every term that comes out of it, not only the first.", isWhole = a.factors.filter { $0.terms.count > 1 }.count > 1
            for bits in 1..<(1 << (all.count - 1)) { report(.sum(all.indices.map { $0 > 0 && bits & (1 << ($0 - 1)) != 0 ? all[$0] : all[$0].negated }), .sum(all.map(\.negated)), Mistake(.minusNotDistributed, hint, weight: isWhole && bits == (1 << (all.count - 1)) - 1 ? 7 : 2)) }
            // 5-(x+3)^{2} = 5-x^{2}-6x+9
            for i in all.indices.dropFirst() where !isWhole && all.count == 3 {
                report(.sum(all.indices.map { $0 == i ? all[$0] : all[$0].negated }), .sum(all.map(\.negated)), Mistake(.minusNotDistributed, "The minus in front of \(a.inline) changes the sign of every term that comes out of it, also that of \(all[i].unsigned.1.inline).", weight: 6))
            }
        }
        if case .list(.mixed, let all) = a { mixed(negative: a, all, report) }
        if case .sum(let all) = a {
            // 8-(3-5) = 6
            let value = all.allSatisfy { $0.rational != nil } ? algebra.form(a)?.constant : nil, isBelowZero = value?.isNegative == true
            report(a, .sum(all.map(\.negated)), Mistake(.minusNotDistributed, isBelowZero ? "\(a.inline) is \(algebra.number(value!).inline), and minus a negative number is plus." : "Leaving out the brackets does not remove the minus in front of them: it changes every sign inside.", weight: isBelowZero ? 6 : 5))
            let right = Expr.sum(all.map(\.negated)), first = all.dropFirst().first ?? all[0]
            let hint = "The minus in front of the brackets changes every sign inside: $\(first.unsigned.isNegative ? "" : "+")\(first.latex)$ becomes $\(first.unsigned.isNegative ? "+" : "")\(first.negated.latex)$."
            report(.sum([all[0].negated] + all.dropFirst()), right, Mistake(.minusNotDistributed, hint, weight: 6))
            // 7-(2x-3) = 7+2x+3
            for i in all.indices where i == 0 || all.count > 2 {
                var some = all.map(\.negated)
                some[i] = all[i]
                report(.sum(some), right, Mistake(.minusNotDistributed, "The minus in front of the brackets changes every sign inside, also that of \(all[i].unsigned.1.inline).", weight: 5))
            }
        }
        if case .quotient(.sum(let all), let b) = a {
            let right = Expr.quotient(.sum(all.map(\.negated)), b)
            report(.quotient(.sum([all[0].negated] + all.dropFirst()), b), right, Mistake(.minusNotDistributed, "The minus in front of the fraction belongs to the whole numerator: put it in brackets.", weight: 6))
        }
        // -3^{2} = 9
        if case .power(let base, let n) = a, base.variables.isEmpty, n.int.map({ $0 % 2 == 0 }) == true {
            report(.power(.negative(base), n), tidy(e), Mistake(.wrongSign, "The power comes before the minus: \(e.inline) is $-\\left(\(a.latex)\\right)$.", weight: 4))
        }
    }

    /// `a(b+c)` and `(a+b)(c+d)`. With a minus in front, that belongs to the first factor.
    private func distribution(_ e: Expr, _ all: [Expr], isNegative: Bool, _ report: Report) {
        for (k, factor) in all.enumerated() {
            guard case .sum(let terms) = factor else { continue }
            var others = all
            others.remove(at: k)
            let size = Expr.times(others), front = isNegative ? size.negated : size
            guard !others.contains(where: { $0.terms.count > 1 }) else { continue }
            let products = terms.map { Expr.multiply([front, $0]) }, right = Expr.sum(products)
            // 5(x+y) = 5xy
            if !e.variables.isEmpty, terms.allSatisfy({ !$0.unsigned.isNegative }) { report(.multiply([front] + terms), right, Mistake(.partialDistribution, "The terms in the brackets are added, not multiplied, so \(front.inline) multiplies each of them.", weight: terms.contains(where: \.isOne) ? 4 : 7)) }
            if !e.variables.isEmpty { report(.multiply(products), right, Mistake(.partialDistribution, "The brackets hold a sum, so the products are added: \(right.inline).", weight: 6)) }
            // 5-2(x^{2}-2x+1) = 5-2x^{2}-4x+2
            if front.unsigned.isNegative, terms.count > 2 {
                report(.sum([products[0]] + products.dropFirst().map(\.negated)), right, Mistake(.minusNotDistributed, "The minus of \(front.inline) counts for every term in the brackets: \(front.inline) times \(terms[1].inline) is \(tidy(products[1]).inline).", weight: 6))
            }
            for i in terms.indices {
                // Only one term multiplied, or one forgotten.
                let missed = terms.indices.filter { $0 != i }.map { terms[$0].unsigned.1.inline }
                let hint = "Multiply every term in the brackets by \(front.inline), also \(missed.count > 1 ? missed.dropLast().joined(separator: ", ") + " and " + missed.last! : missed[0])."
                report(.sum(terms.indices.map { $0 == i ? products[$0] : terms[$0] }), right, Mistake(.partialDistribution, hint, weight: i == 0 ? 6 : 5))
                if isNegative { report(.sum(terms.indices.map { $0 == i ? products[$0] : terms[$0].negated }), right, Mistake(.partialDistribution, hint, weight: i == 0 ? 6 : 5)) }
                if terms.count > 2 { report(.sum(terms.indices.map { $0 == i ? terms[$0] : products[$0] }), right, Mistake(.partialDistribution, "Multiply every term in the brackets by \(front.inline), also \(terms[i].unsigned.1.inline).", weight: 6)) }
                // Wrong sign of one product
                var signs = products
                signs[i] = products[i].negated
                let isDouble = front.unsigned.isNegative && terms[i].unsigned.isNegative
                let hintForSign = "\(front.inline) times \(terms[i].inline) is \(tidy(products[i]).inline)\(isDouble ? ": minus times minus is plus" : "")."
                // 3(1+2) has no sign to get wrong.
                if isNegative || !e.variables.isEmpty || terms.contains(where: \.unsigned.isNegative) { report(.sum(signs), right, Mistake(isNegative ? .minusNotDistributed : .wrongSign, hintForSign, weight: isNegative ? 6 : terms[i].unsigned.isNegative ? 4 : 3)) }
                // a + b instead of a \cdot b
                if let a = front.rational, let b = terms[i].rational, a + b != .zero {
                    var added = products
                    added[i] = Expr(a + b)
                    report(.sum(added), right, Mistake(.arithmetic, "Check \(Expr.product([front, terms[i]]).inline): multiply, do not add.", weight: 4, isGuess: true))
                }
            }
        }
        // (a+b)(c+d) = ac+bd
        let sums = all.filter { $0.terms.count > 1 }
        guard sums.count == 2, case let (p, q) = (sums[0].terms, sums[1].terms), p.count * q.count <= 12 else { return }
        let rest = Expr.times(all.filter { $0.terms.count <= 1 }), right = tidy(e)
        func with(_ e: Expr) -> Expr {
            let whole = rest.isOne ? e : .multiply([rest, e])
            return isNegative ? .negative(whole) : whole
        }
        // (x-3)(x-3) = x^{2}-9
        if sums[0] == sums[1] { power(.power(sums[0], .two), sums[0], .two) { wrong, right, mistake in report(with(wrong), right.map(with), mistake) } }
        if p.count == 2, q.count == 2 {
            let middle = tidy(p[0] * q[1] + p[1] * q[0])
            let hint = "Multiply each term with each term. \(middle.isZero ? "" : "The middle part \(middle.inline) is missing.")"
            if !middle.isZero { report(with(p[0] * q[0] + p[1] * q[1]), right, Mistake(.crossTerm, hint, weight: 6)) }
            // (x+5)(x+2) = x^{2}+10x+7
            if p[0] == q[0], !p[0].variables.isEmpty, let a = p[1].rational, let b = q[1].rational { report(with(.sum([.power(p[0], .two), Expr(a * b) * p[0], Expr(a + b)])), right, Mistake(.crossTerm, "The number in front of \(p[0].inline) is the sum of the two numbers, and the last number is their product.", weight: 7)) }
        }
        // (3x-2y)(3x+2y) = 3x^{2}-2y^{2}
        if p.count == 2, q.count == 2, p[0] == q[0], p[1].unsigned.1 == q[1].unsigned.1, p[1] != q[1] {
            let (a, b) = (p[0], p[1].unsigned.1), firsts = (loose(a), loose(b))
            for (x, y) in [(firsts.0, nil), (nil, firsts.1), (firsts.0, firsts.1)] where x != nil || y != nil {
                let term = x == nil ? b : a
                guard let c = term.unsigned.1.factors[0].rational else { continue }
                report(with((x ?? .power(a, .two)) - (y ?? .power(b, .two))), right, Mistake(.powerOfProduct, squared(term, c), weight: 6))
            }
        }
        let pairs = p.indices.flatMap { i in q.indices.map { (p[i], q[$0]) } }, products = pairs.map { $0.0 * $0.1 }
        for (i, (a, b)) in pairs.enumerated() {
            var some = products
            some[i] = products[i].negated
            let isDouble = a.unsigned.isNegative && b.unsigned.isNegative
            report(with(.sum(some)), right, Mistake(.wrongSign, "Check the sign of \(a.inline) times \(b.inline)\(isDouble ? ": minus times minus is plus" : "").", weight: 3))
            // (2+\sqrt{3})(2-\sqrt{3}) = 4-9
            if case .root(let u, .two) = a.unsigned.1, case .root(u, .two) = b.unsigned.1 {
                some[i] = a.unsigned.isNegative != b.unsigned.isNegative ? .negative(u * u) : u * u
                report(with(.sum(some)), right, Mistake(.rootOfProduct, "\(Expr.product([a.unsigned.1, b.unsigned.1]).inline) is \(u.inline), not \(tidy(u * u).inline).", weight: 5))
            }
            some.remove(at: i)
            report(with(.sum(some)), right, Mistake(.crossTerm, "Multiply each term with each term. \(a.inline) times \(b.inline) is missing.", weight: 4))
        }
    }

    /// `3x^{2}` for `(3x)^{2}`
    private func loose(_ term: Expr) -> Expr? {
        guard case .product(let all) = term.unsigned.1, let c = all[0].rational, !c.magnitude.isOne else { return nil }
        return .multiply([Expr(c), .power(.times(Array(all.dropFirst())), 2)])
    }

    private func squared(_ term: Expr, _ c: Rational) -> String { "\(Expr.power(term.unsigned.1, 2).inline) is \(tidy(.power(term, 2)).inline): the \(Expr(c).inline) is squared as well." }

    /// `6\cdot 10^{4}\cdot 4\cdot 10^{3} = 2.4\cdot 10^{7}`: the 24 in front has a power of ten as well.
    private func carried(_ e: Expr, _ report: Report) {
        let (isNegative, size) = e.unsigned, above: [Expr], below: [Expr]
        switch size {
        case .quotient(let a, let b): (above, below) = (a.factors, b.factors)
        case .power(let a, let n): (above, below) = n.int.map { (2...4).contains($0) } == true ? (Array(repeating: a, count: n.int!), []) : ([], [])
        default: (above, below) = (size.factors, [])
        }
        var front = Rational.one, exponent = 0, count = 0
        for (factors, sign) in [(above.flatMap(\.factors), 1), (below.flatMap(\.factors), -1)] {
            for factor in factors {
                if case .power(10, let n) = factor, let n = n.int, abs(n) < 100 { (exponent, count) = (exponent + sign * n, count + 1) }
                else if let c = factor.rational, let c = sign > 0 ? c : c.inverse { front = front * c }
                else { return }
            }
        }
        guard count > 1, !front.isZero, !front.isNegative, let places = front.decimalPlaces, places < 9 else { return }
        let shift = Int(clamped: log10(front.magnitude.double).rounded(.down))
        guard shift != 0, abs(shift) < 9, let unit = Rational(10).raised(to: -shift), case let digits = front * unit, let after = digits.decimalPlaces else { return }
        func standard(_ n: Int) -> Expr { .product([after == 0 ? Expr(digits) : .decimal(digits, places: after), .power(10, Expr(n))]) }
        let inFront = places == 0 ? Expr(front) : .decimal(front, places: places)
        let hint = "The powers of ten give $10^{\(exponent)}$, but the numbers in front give \(inFront.inline), and that is \(standard(shift).inline). So the exponent goes \(shift > 0 ? "up" : "down") by $\(abs(shift))$."
        for n in [exponent, exponent - shift] { report(isNegative ? .negative(standard(n)) : standard(n), isNegative ? .negative(standard(exponent + shift)) : standard(exponent + shift), Mistake(.arithmetic, hint, weight: 8)) }
    }

    /// `2(x+1)(x-1) = (2x+2)(2x-2)`
    private func intoEveryBracket(_ all: [Expr], isNegative: Bool, _ report: Report) {
        let sums = all.filter { $0.terms.count > 1 }, front = Expr.times(all.filter { $0.terms.count == 1 }), size = isNegative ? front.negated : front
        guard sums.count > 1, !size.isOne else { return }
        func times(_ e: Expr) -> Expr { .sum(e.terms.map { tidy(size * $0) }) }
        report(.product(sums.map(times)), .product([times(sums[0])] + sums.dropFirst()), Mistake(.partialDistribution, "\(front.isOne ? "The minus" : size.inline) stands there once, so it only goes into one of the brackets.", weight: 7, isLiteral: true))
    }

    /// `\frac{x^{2}-1}{x+1} = x+1`: the factor that cancels is not the one that is left.
    private func leftFactor(_ tops: [Expr], _ bottoms: [Expr], _ report: Report) {
        for (i, p) in tops.enumerated() where p.terms.count > 1 {
            for (j, q) in bottoms.enumerated() where q.terms.count > 1 && q != p {
                guard let left = algebra.form(.quotient(p, q)), left.isPolynomial, left.constant == nil, left != algebra.form(q) else { continue }
                var (above, below) = (tops, bottoms)
                above.remove(at: i)
                below.remove(at: j)
                func with(_ e: Expr) -> Expr { let rest = Expr.divide(.times(above), .times(below)); return rest.isOne ? e : .multiply([rest, e]) }
                report(with(q), with(algebra.expr(left)), Mistake(.illegalCancel, "\(q.inline) is only one of the factors of \(p.inline). It cancels, so the other one is left.", weight: 7))
            }
        }
    }

    private func product(_ e: Expr, _ all: [Expr], _ report: Report) {
        if !e.variables.isEmpty, all.contains(where: \.isFractional) { leftFactor(all.flatMap { $0.inOneFraction.top.factors }, all.flatMap { $0.inOneFraction.bottom.factors }.filter { !$0.isOne }, report) }
        if all.contains(where: \.isMixedNumber) { mixed(all, { i, j, new in .multiply(all.indices.filter { $0 != i && $0 != j }.map { all[$0] } + [new]) }, report) }
        // x\cdot x\cdot x = 3x
        if all.count > 1, all[0].rational == nil, all[0].children.isEmpty, all.allSatisfy({ $0 == all[0] }) {
            report(.multiply([Expr(all.count), all[0]]), tidy(e), Mistake(.addedExponents, "$\(all.map(\.latex).joined(separator: "\\cdot "))$ is \(Expr.power(all[0], Expr(all.count)).inline). Only \(Expr.sum(all).inline) gives \(Expr.multiply([Expr(all.count), all[0]]).inline).", weight: 6))
        }
        // \frac{4}{x}\cdot\frac{x}{4} = 0
        if !e.variables.isEmpty, let value = algebra.form(e)?.constant, value.magnitude.isOne { report(.zero, Expr(value), Mistake(.illegalCancel, "\(e.inline) is $\(value.isNegative ? "-1" : "1")$, not $0$: when everything cancels, a $1$ is left.", weight: 5)) }
        // 5\cdot 4! = 20!
        if all.count == 2, let i = all.firstIndex(where: { if case .function(.factorial, _) = $0 { return true } else { return false } }), case .function(.factorial, let n) = all[i] {
            let c = all[1 - i], next = algebra.form(c - n)?.constant?.isOne == true ? " \(e.inline) is \(Expr.function(.factorial, c).inline)." : ""
            report(.function(.factorial, tidy(c * n)), next.isEmpty ? tidy(e) : .function(.factorial, c), Mistake(.counting, "The factorial belongs to \(n.inline) only, not to the product." + next, weight: 6))
        }
        for factor in all {
            guard let (u, log) = logOf(factor) else { continue }
            let front = Expr.times(without(factor, in: all)), first: Expr, second: Expr
            // 2\ln(3x) = \ln(3x^{2})
            for part in u.inOneFraction.top.factors + u.inOneFraction.bottom.factors where part != u && !part.isOne && (front.rational != nil || front.name != nil) {
                let power = Expr.power(u, front), right = u.terms.count == 1 && !u.contains { $0.terms.count > 1 } ? tidy(power) : power
                report(log(.multiply([u, u.inOneFraction.top.factors.contains(part) ? .power(part, front - .one) : .power(part, .one - front)])), log(right), Mistake(.logOfPower, "The factor \(front.inline) becomes the exponent of everything inside: put \(u.inline) in brackets before you raise it.", weight: 8, isLiteral: true))
            }
            // k\ln\frac{V}{W} = k\ln V-\ln W
            if case .quotient(let p, let q) = u, !p.isOne { (first, second) = (log(p), log(q).negated) } else if case .product(let parts) = u, parts.count > 1 { (first, second) = (log(parts[0]), log(.times(Array(parts.dropFirst())))) } else { continue }
            let whole = Expr.sum([first, second])
            for wrong in [front * first + second, first + front * second] { report(wrong, .product(front.factors + [whole]), Mistake(.partialDistribution, "\(front.inline) multiplies the whole logarithm: put \(whole.inline) in brackets.", weight: 7)) }
        }
        // Powers of one base
        for i in all.indices {
            for j in all.indices where j > i && budget.check() {
                var rest = all
                rest.remove(at: j)
                rest.remove(at: i)
                func with(_ new: Expr) -> Expr { rest.isEmpty ? new : .multiply(rest + [new]) }
                if let (x, n) = base(all[i]), let (y, m) = base(all[j]) {
                    // Nobody takes 2\sqrt{2} for a product of powers.
                    if x == y, !(n.isOne && m.isOne) || x.rational == nil, x.rational == nil || !(n.isOne && isRoot(all[j]) || m.isOne && isRoot(all[i])) {
                        let right = with(.power(x, tidy(n + m))), hint = "Multiplying powers of the same base adds the exponents: $a^{m}\\cdot a^{n}=a^{m+n}$."
                        if x.rational == nil {
                            report(with(.multiply([2, .power(x, tidy(n + m))])), right, Mistake(.multipliedExponents, "$\(all[i].latex)\\cdot \(all[j].latex)$ is one product, so there is no factor $2$. Only equal terms that are added are counted.", weight: 4))
                        }
                        // x^{3}\cdot x = 2x^{3}, x^{n}\cdot x = x^{n}+1
                        if n.isOne != m.isOne, x.rational == nil {
                            let (one, power) = n.isOne ? (all[i], all[j]) : (all[j], all[i])
                            report(with(.multiply([2, power])), right, Mistake(.multipliedExponents, "\(one.inline) is one more factor, so the exponent goes up by $1$. It does not count \(power.inline) twice.", weight: 4))
                            if !(n + m).variables.isEmpty { report(with(power + .one), right, Mistake(.multipliedExponents, "The $+1$ belongs in the exponent: $a^{n}\\cdot a=a^{n+1}$.", weight: 2)) }
                        }
                        if !(n.isOne && m.isOne) {
                            // For 3\cdot 3^{2} = 9, the factor got lost.
                            if x.rational == nil || !n.isOne && !m.isOne { report(with(.power(x, .multiply([n, m]))), right, Mistake(.multipliedExponents, hint, weight: 5)) }
                            if x.rational != nil, !isRoot(all[i]), !isRoot(all[j]) {
                                let hint = "The base stays \(x.inline) when you multiply powers: only the exponents are added."
                                report(with(.power(x * x, n + m)), right, Mistake(.multipliedExponents, hint, weight: 5))
                                if n.isOne || m.isOne {
                                    // 2\cdot 2^{2} = 16
                                    let k = n.isOne ? m : n, isPlain = (2...9).contains(k.int ?? 0)
                                    let own = isPlain ? "The power comes first. The exponent \(k.inline) belongs to one \(x.inline) only, not to $\(x.latex)\\cdot \(x.latex)$." : hint + " Here \(x.inline) is \(Expr.power(x, .one).inline)."
                                    report(with(.power(x * x, k)), right, Mistake(.multipliedExponents, own, weight: 6))
                                } else { report(with(.power(x * x, .multiply([n, m]))), right, Mistake(.multipliedExponents, hint, weight: 4)) }
                            }
                        } else {
                            report(with(.multiply([2, x])), right, Mistake(.multipliedExponents, "\(x.inline) times \(x.inline) is \(Expr.power(x, .two).inline), not \(Expr.multiply([2, x]).inline).", weight: 4))
                            report(with(x), right, Mistake(.multipliedExponents, "\(x.inline) times \(x.inline) is \(Expr.power(x, .two).inline).", weight: 3))
                        }
                    } else if x != y, let (c, b, k) = [(x, y, m), (y, x, n)].first(where: { c, b, k in c.rational != nil && (c == x ? n : m).isOne && !k.variables.isEmpty }), let base = b.rational, base.isInteger, let count = (2...12).first(where: { base.raised(to: $0) == c.rational }) {
                        // 1000\cdot 10^{-x} = 10^{-3x}
                        report(with(.power(b, tidy(Expr(count) * k))), with(.power(b, tidy(Expr(count) + k))), Mistake(.multipliedExponents, "\(c.inline) is \(Expr.power(b, Expr(count)).inline), and multiplying powers of the same base adds the exponents.", weight: 6))
                    } else if x != y, n == m, !n.isOne, x.rational != nil, y.rational != nil {
                        if case .power = all[i], case .power = all[j] { report(with(.power(x + y, n)), with(.power(x * y, n)), Mistake(.multipliedExponents, "The exponents are equal, so multiply the bases, do not add them: $a^{n}b^{n}=(ab)^{n}$.", weight: 5)) }
                        for wrong in [n + m, n * m] { report(with(.power(x * y, wrong)), with(.power(x * y, n)), Mistake(.multipliedExponents, "The bases differ and the exponents are equal, so multiply the bases: $a^{n}b^{n}=(ab)^{n}$. The exponent stays \(n.inline).", weight: 4)) }
                    } else if x != y, !n.isOne, !m.isOne, let (hint, base) = differentBases(x, n, y, m, isProduct: true) {
                        for wrong in [x * y, x + y, x, y] + (base.map { [$0] } ?? []) { report(with(.power(wrong, tidy(n + m))), nil, Mistake(.multipliedExponents, hint, weight: 5)) }
                    }
                }
                // \sqrt{a}\sqrt{b}, \ln a\ln b, \frac{a}{b}\cdot\frac{c}{d}
                if case .root(let u, let n) = all[i], n == .two, all[j] == all[i] {
                    report(with(all[i]), with(u), Mistake(.rootOfProduct, "\(Expr.product([all[i], all[i]]).inline) is \(u.inline), so no root is left.", weight: 5))
                    report(with(u * u), with(u), Mistake(.rootOfProduct, "\(Expr.product([all[i], all[i]]).inline) is \(u.inline): the root and the square undo each other.", weight: 4))
                }
                // \sin x\cos x = \sin 2x
                if case .function(let f, let u) = all[i], case .function(let g, let v) = all[j], u == v, Set([f, g]) == [.sin, .cos] {
                    let double = Expr.function(.sin, tidy(.multiply([2, u])))
                    for wrong in [double, .multiply([.two, double])] { report(with(wrong), with(.multiply([.quotient(.one, .two), double])), Mistake(.trigIdentity, "\(double.inline) is twice \(Expr.product([.function(.sin, u), .function(.cos, u)]).inline): $\\sin 2x=2\\sin x\\cos x$.", weight: 6)) }
                    let other = Expr.function(.cos, tidy(.multiply([2, u])))
                    // 2\sin 3x\cos 3x = \sin 3x
                    report(with(.multiply([.quotient(.one, .two), .function(.sin, u)])), with(.multiply([.quotient(.one, .two), double])), Mistake(.trigIdentity, "The angle doubles: $2\\sin x\\cos x=\\sin 2x$.", weight: 6))
                    report(with(.multiply([.quotient(.one, .two), other])), with(.multiply([.quotient(.one, .two), double])), Mistake(.trigIdentity, "Mixed up: $2\\sin x\\cos x$ is $\\sin 2x$, and $\\cos 2x$ is $\\cos^{2}x-\\sin^{2}x$.", weight: 6))
                }
                // \tan x\cos x = \cos x
                if case .function(.tan, let u) = all[i], case .function(.cos, u) = all[j] {
                    report(with(all[j]), with(.function(.sin, u)), Mistake(.trigIdentity, "\(all[i].inline) is \(Expr.quotient(.function(.sin, u), .function(.cos, u)).inline): the cosine cancels and the sine stays.", weight: 6))
                }
                if case .root(let u, let n) = all[i], case .root(let v, let m) = all[j], n == m { report(with(.root(u + v, index: n)), with(u == v && n == .two ? u : .root(u * v, index: n)), Mistake(.rootOfProduct, "Multiplying roots multiplies what is inside: $\\sqrt{a}\\sqrt{b}=\\sqrt{ab}$.", weight: 4)) }
                if let (u, make) = logOf(all[i]), let (v, _) = logOf(all[j]) {
                    let hint = "A product of logarithms cannot be joined. Only a sum can: $\\ln a+\\ln b=\\ln(ab)$."
                    report(with(make(u + v)), nil, Mistake(.logOfProduct, hint, weight: 4))
                    report(with(make(u * v)), nil, Mistake(.logOfProduct, hint, weight: 4))
                }
                for (a, b) in [(all[i], all[j]), (all[j], all[i])] {
                    // n \ln a = \ln(na)
                    if let (u, make) = logOf(b), a.rational != nil || a.name != nil {
                        let right = with(make(.power(u, a)))
                        report(with(make(a * u)), right, Mistake(.logOfPower, "A factor in front of a logarithm becomes an exponent: $n\\ln a=\\ln a^{n}$.", weight: 7))
                    }
                    // 2\sqrt{3} = \sqrt{6}
                    if case .root(let u, let n) = b, a.rational.map({ $0 > .one }) ?? (a.name != nil) {
                        let square = Expr.power(a, n), known = tidy(b)
                        let hint = known.rational != nil ? "Only \(u.inline) is under the root: \(b.inline) is \(known.inline), and that is multiplied by \(a.inline)." : "A factor goes under a root as its \(n == .two ? "square" : "power"): \(Expr.product([a, b]).inline) is \(Expr.root(.product([square, u]), index: n).inline)."
                        report(with(.root(a * u, index: n)), known.rational != nil ? with(a * known) : with(.root(tidy(square * u), index: n)), Mistake(.rootOfProduct, hint, weight: 5, isGuess: known.rational == nil))
                    }
                    // a \sin b = \sin(ab)
                    if case .function(let name, let u) = b, name.isTrigonometric, a.rational != nil {
                        report(with(.function(name, a * u)), nil, Mistake(.functionIsNotFactor, "The factor \(a.inline) in front of \(Expr.function(name, u).inline) cannot move inside.", weight: 4))
                    }
                    // a \cdot \frac{b}{c} = \frac{ab}{ac}
                    if case .quotient(let p, let q) = b, algebra.divisions.contains(b) {
                        // 12\div 3\cdot 2 = 12\div 6
                        if b == all[i] { report(with(.quotient(p, q * a)), with(.quotient(p * a, q)), Mistake(.orderOfOperations, "Multiplication and division are done from left to right: first \(b.inline).", weight: 5)) }
                    } else if case .quotient(let p, let q) = b, a.terms.count == 1, a.rational != nil || !a.variables.isEmpty, { if case .quotient = a { return false } else { return true } }() {
                        report(with(.quotient(a * p, a * q)), with(.quotient(a * p, q)), Mistake(.fractionScaling, "\(a.inline) only multiplies the numerator of \(b.inline).", weight: 4, isLiteral: !a.variables.isEmpty))
                        // e^{i\frac{\pi}{2}} = -i is no \frac{\pi}{2i}.
                        if !a.isComplex { report(with(.quotient(p, a * q)), with(.quotient(a * p, q)), Mistake(.fractionScaling, "\(a.inline) multiplies the numerator of \(b.inline), not the denominator.", weight: 3)) }
                    }
                    if case .quotient(let p, let q) = a, case .quotient(let r, let s) = b {
                        report(with(.quotient(p * s, q * r)), with(.quotient(p * r, q * s)), Mistake(.invertedWrongFraction, "Multiplying fractions goes straight across: $\\frac{a}{b}\\cdot\\frac{c}{d}=\\frac{ac}{bd}$. Only a division turns one over.", weight: 6))
                        report(with(.quotient(p + r, q + s)), with(.quotient(p * r, q * s)), Mistake(.arithmetic, "Multiply the numerators and the denominators, do not add them.", weight: 3))
                        // \frac{3}{5}\cdot\frac{1}{5} = \frac{3}{5}
                        if q == s, a == all[i] { report(with(.quotient(p * r, q)), with(.quotient(p * r, tidy(q * q))), Mistake(.fractionScaling, "The denominator is $\(Expr.product([q, q]).latex)=\(tidy(q * q).latex)$, not \(q.inline). It only stays when fractions are added.", weight: 6)) }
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
        // (2x)^{2} for 2x^{2}, \frac{1}{2x^{2}} for 2x^{-2}
        if case .power(let x, let n)? = all.last, let value = n.rational, all.count >= 2, all.dropLast().allSatisfy({ $0.rational != nil || $0.name != nil || $0.isPowerOfLetter }) {
            let front = Expr.times(Array(all.dropLast())), hint = "The exponent \(n.inline) only belongs to \(x.inline) here, not to \(front.inline)."
            // In \frac{1}{2}\cdot 4\cdot 3^{2} a factor is forgotten more often.
            let isPlain = all.count == 2 && all[0].rational?.isInteger != false
            if !all.dropLast().contains(x), all.dropLast().allSatisfy({ $0.rational != nil || $0.name != nil }) { report(.power(.times(all.dropLast() + [x]), n), tidy(e), Mistake(.powerOfProduct, hint, weight: isPlain ? 3 : 2)) }
            if value.isNegative { report(.quotient(.one, .multiply([front, .raise(x, Expr(-value))])), tidy(e), Mistake(.powerOfProduct, hint, weight: 6)) }
        }
        // 3^{2}\cdot 2 = 6^{2}
        if all.count == 2, let c = all[1].rational, case .power(let x, let n) = all[0], x.rational != nil, c != x.rational { report(.power(tidy(Expr(c) * x), n), nil, Mistake(.powerOfProduct, "The exponent \(n.inline) only belongs to \(x.inline) here, not to \(all[1].inline).", weight: 6)) }
        // 3\cdot 2^{x} = 6^{x}
        if all.count == 2, let c = all[0].rational, case .power(let x, let n) = all[1], x.rational != nil, n.rational == nil {
            report(.power(tidy(Expr(c) * x), n), nil, Mistake(.powerOfProduct, "The exponent \(n.inline) only belongs to \(x.inline) here, not to \(all[0].inline).", weight: 6))
        }
        // A factor got lost.
        if all.count > 1, all.contains(where: { $0.rational == nil }) {
            for i in all.indices where all[i].rational.map({ !$0.isOne && !$0.isZero }) == true {
                let rest = Expr.times(all.indices.filter { $0 != i }.map { all[$0] }), place = i == 0 && all.count == 2 && rest.terms.count == 1 && rest.size(limit: 16) < 12 ? " in front of \(rest.inline)" : ""
                report(rest, nil, Mistake(.coefficient, "The factor \(all[i].inline)\(place) is missing.", weight: 3, isGuess: true))
            }
        }
    }

    /// Why the exponents of `4^{5}` and `2^{3}` cannot be put together yet, and the base that both have in common.
    private func differentBases(_ x: Expr, _ n: Expr, _ y: Expr, _ m: Expr, isProduct: Bool) -> (hint: String, base: Expr?)? {
        guard x.rational?.isInteger ?? (x.name != nil), y.rational?.isInteger ?? (y.name != nil) else { return nil }
        if let a = x.int, let b = y.int, a > 1, b > 1, let base = (2...max(2, min(a, b, 12))).first(where: { c in [a, b].allSatisfy { value in (1...12).contains { Rational(c).raised(to: $0) == Rational(value) } } }) {
            let changed = [(x, n), (y, m)].compactMap { x, n -> String? in
                guard let k = (2...12).first(where: { Rational(base).raised(to: $0) == x.rational }) else { return nil }
                return "\(Expr.power(x, n).inline) is \(Expr.power(Expr(base), tidy(Expr(k) * n)).inline)"
            }
            return ("Write both with the base $\(base)$ first: \(changed.joined(separator: " and ")).", Expr(base))
        }
        return ("The bases \(x.inline) and \(y.inline) are different, so the exponents cannot be \(isProduct ? "added" : "subtracted").", nil)
    }

    private func isRoot(_ e: Expr) -> Bool { if case .root = e { return true } else { return false } }

    /// Base and exponent, also of a lone letter or number.
    private func base(_ e: Expr) -> (Expr, Expr)? {
        switch e {
        case .variable, .number, .sum, .constant(.e), .constant(.pi): return (e, .one)
        case .power(let a, let n): return (a, n)
        case .root(let a, let n) where n.int != nil && a.terms.count == 1: return (a, .quotient(.one, n))
        case .function(let name, _) where name.isTrigonometric || name == .ln || name == .log: return (e, .one)
        default: return nil
        }
    }

    private func quotient(_ e: Expr, _ a: Expr, _ b: Expr, _ report: Report) {
        // \frac{a-b}{b-a} = 1
        if !e.variables.isEmpty, a != b, algebra.form(e)?.constant == Rational(-1) { report(.one, .minusOne, Mistake(.wrongSign, "The denominator is the numerator with every sign changed, so the quotient is $-1$, not $1$.", weight: 8)) }
        if a.isMixedNumber || b.isMixedNumber { mixed(a, dividedBy: b, report) }
        // A fraction in a fraction
        if case .quotient(let p, let q) = a, case .quotient(let r, let s) = b {
            let right = Expr.quotient(p * s, q * r), hint = "Dividing by a fraction multiplies by its reciprocal: $\\frac{a}{b}:\\frac{c}{d}=\\frac{a}{b}\\cdot\\frac{d}{c}$."
            report(.quotient(q * r, p * s), right, Mistake(.invertedWrongFraction, hint + " Turn the second fraction over, not the first.", weight: 6))
            report(.quotient(p * r, q * s), right, Mistake(.invertedWrongFraction, hint + " The second fraction has to be turned over.", weight: 6))
            report(.quotient(q * s, p * r), right, Mistake(.invertedWrongFraction, hint + " Only the second fraction is turned over.", weight: 5))
        } else if case .quotient(let r, let s) = b {
            let right = Expr.quotient(a * s, r), hint = "Dividing by a fraction multiplies by its reciprocal: \(e.inline) is $\(a.terms.count > 1 ? "\\left(\(a.latex)\\right)" : a.latex)\\cdot \(Expr.quotient(s, r).latex)$."
            // 12:(6:2) = 1
            if algebra.divisions.contains(b) { report(.quotient(a, r * s), right, Mistake(.orderOfOperations, "The brackets come first: \(a.inline) is divided by the result of \(b.inline).", weight: 6)) }
            report(.quotient(a * r, s), right, Mistake(.invertedWrongFraction, hint, weight: 7))
            report(.quotient(a, r * s), right, Mistake(.invertedWrongFraction, hint, weight: e.variables.isEmpty ? 4 : 6))
            report(.quotient(r, a * s), right, Mistake(.invertedWrongFraction, hint, weight: 3))
        } else if case .quotient(let p, let q) = a {
            let right = Expr.quotient(p, q * b)
            if algebra.divisions.contains(a), algebra.divisions.contains(e) { report(.quotient(p * b, q), right, Mistake(.orderOfOperations, "Divide from left to right: first \(a.inline), then by \(b.inline).", weight: 6)) }
            report(.quotient(p * b, q), right, Mistake(.invertedWrongFraction, "Dividing \(a.inline) by \(b.inline) multiplies the denominator by it.", weight: 6))
        }
        // \frac{6\cdot 4}{2} = 3\cdot 2
        if case .product(let factors) = a.unsigned.1, b.int.map({ $0 > 1 }) == true {
            let shared = factors.indices.filter { i in factors[i].terms.allSatisfy { coefficient($0.unsigned.1).0.divided(by: b.rational ?? .one)?.isInteger == true } }
            if shared.count > 1 {
                let wrong = Expr.multiply(factors.indices.map { shared.contains($0) ? tidy(.quotient(factors[$0], b)) : factors[$0] })
                report(a.unsigned.isNegative ? wrong.negated : wrong, tidy(e), Mistake(.illegalCancel, "Dividing a product by \(b.inline) divides only one of its factors, not \(shared.count > 2 ? "all" : "both").", weight: 5, isLiteral: e.variables.isEmpty))
            }
        }
        // 12a^{3}:4a = 8a^{2}
        if a.terms.count == 1, b.terms.count == 1, !e.variables.isEmpty {
            let (c, u) = coefficient(a.unsigned.1), (d, v) = coefficient(b.unsigned.1)
            if !c.isOne, !d.isOne, c != d, let right = c.divided(by: d) {
                report(.multiply([Expr(a.unsigned.isNegative == b.unsigned.isNegative ? c - d : d - c), .quotient(u, v)]), tidy(e), Mistake(.coefficient, "Divide the numbers in front, do not subtract them: $\(Expr(c).latex):\(Expr(d).latex)$ is \(Expr(right).inline).", weight: 4))
            }
        }
        // \frac{1}{i} = i
        if b.unsigned.1 == .i { report(a * b, a * b.negated, Mistake(.imaginarySquare, "Multiply above and below by $i$: below stands $i^{2}=-1$ then, so the sign changes.", weight: 6)) }
        let below = b.factors, tops = a.terms
        // \frac{\sqrt{12}}{2} = \sqrt{6}
        for (i, top) in tops.enumerated() {
            guard let n = b.int, n > 1, case .root(let u, .two) = top.unsigned.1, u.variables.isEmpty else { continue }
            func line(_ under: Expr) -> Expr {
                .sum(tops.indices.map { k in
                    guard k == i else { return tops.count > 1 ? tidy(.quotient(tops[k], b)) : tops[k] }
                    return top.unsigned.isNegative ? .negative(.sqrt(under)) : .sqrt(under)
                })
            }
            report(line(.quotient(u, b)), tidy(line(.quotient(u, Expr(n * n)))), Mistake(.rootOfProduct, "Under the root, $\(n)$ becomes $\(n)^{2}=\(n * n)$: \(Expr.quotient(.sqrt(u), b).inline) is \(Expr.sqrt(.quotient(u, Expr(n * n))).inline).", weight: 6))
        }
        if tops.count > 1 {
            // (a+b)/c = a/c + b
            let right = Expr.sum(tops.map { tidy(.quotient($0, b)) }), isDivision = algebra.divisions.contains(e), whole = isDivision ? "in the brackets" : "of the numerator"
            func others(_ i: Int) -> String { tops.indices.filter { $0 != i }.map { tops[$0].unsigned.1.inline }.joined(separator: " and ") }
            for i in tops.indices where budget.check() {
                if b.unsigned.isNegative {
                    var terms = right.terms
                    let isDouble = tops[i].unsigned.isNegative, hint = "\(tops[i].inline) divided by \(b.inline) is \(tidy(.quotient(tops[i], b)).inline)\(isDouble ? ": minus divided by minus is plus" : "")."
                    if terms.count == tops.count {
                        terms[i] = terms[i].negated
                        report(.sum(terms), right, Mistake(.wrongSign, hint, weight: 5))
                    }
                }
                let isLast = isDivision && i == tops.count - 1 && a.variables.isEmpty
                report(.sum(tops.indices.map { $0 == i ? .quotient(tops[$0], b) : tops[$0] }), right, isLast ? Mistake(.orderOfOperations, "The brackets come first: work out \(a.inline), then divide by \(b.inline).", weight: 6) : Mistake(.illegalCancel, "Dividing by \(b.inline) changes every term \(whole): \(others(i))\(tops.count > 2 ? " have" : " has") to be divided as well.", weight: 6))
                // \frac{x^{2}-1+2}{x+1} = x-1+2
                if tops.count > 2 { report(.sum(tops.indices.map { $0 == i ? tops[$0] : .quotient(tops[$0], b) }), right, Mistake(.illegalCancel, "Every term \(whole) is divided by \(b.inline), also \(tops[i].unsigned.1.inline).", weight: 6)) }
                // \frac{6x^{2}+3x}{3x} = 2x
                if !b.variables.isEmpty, let one = algebra.form(tidy(.quotient(tops[i], b)))?.constant, one.magnitude.isOne {
                    let rest = tops.indices.filter { $0 != i }.map { tidy(.quotient(tops[$0], b)) }
                    report(.sum(rest), right, Mistake(.illegalCancel, "\(tops[i].inline) divided by \(b.inline) is $\(one.isNegative ? "-1" : "1")$, not $0$.", weight: 5))
                }
                // \frac{3x^{2}h+h^{3}}{h} = 3x^{2}+h
                if b.terms.count == 1, !b.variables.isEmpty, case let parts = tops.map({ tidy(.quotient($0, b)) }), parts.allSatisfy(\.isPolynomialLike) {
                    for (x, _) in below.compactMap(base) where x.name != nil {
                        for wrong in [Expr.multiply([parts[i], x]), .quotient(parts[i], x)] where wrong != tops[i] {
                            report(.sum(tops.indices.map { $0 == i ? wrong : parts[$0] }), right, Mistake(.illegalCancel, "Check \(Expr.quotient(tops[i].unsigned.1, b).inline): it is \(parts[i].unsigned.1.inline), not \(tidy(wrong).unsigned.1.inline).", weight: 5))
                        }
                    }
                }
                // \frac{x+2}{x^{2}} = \frac{2}{x}
                if b.terms.count == 1, !tops[i].variables.isEmpty, let left = algebra.form(.quotient(b, tops[i].unsigned.1)), left.isPolynomial, left.constant?.isOne != true, left.top.terms.count == 1, left.top.content.isInteger {
                    report(.quotient(.total(tops.indices.filter { $0 != i }.map { tops[$0] }), algebra.expr(left)), nil, Mistake(.illegalCancel, "\(tops[i].unsigned.1.inline) is not a factor of the whole numerator \(a.inline), so it cannot be cancelled.", weight: 7))
                }
                // (x+3)/x = 3
                if b.terms.count == 1, let q = algebra.form(.quotient(tops[i], b)), q.isPolynomial, !q.top.isZero, tops[i] == b || !tops[i].variables.isEmpty {
                    let rest = Expr.total(tops.indices.filter { $0 != i }.map { tops[$0] })
                    // \frac{x^{2}+x}{x} = x^{2}
                    let hint = algebra.form(e).map({ $0.isPolynomial && $0.top.content.isInteger }) == true ? "Every term \(whole) is divided by \(b.inline): " + tops.map { "\($0.unsigned.1.inline) gives \(tidy(.quotient($0.unsigned.1, b)).inline)" }.joined(separator: " and ") + "."
                        : "\(b.inline) is not a factor of the whole numerator \(a.inline), so it cannot be cancelled."
                    report(rest, right, Mistake(.illegalCancel, hint, weight: 5))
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
        // \frac{2(x-1)^{2}-4x(x-1)}{(x-1)^{4}} = \frac{2(x-1)^{2}-4x}{(x-1)^{3}}
        if tops.count > 1 {
            for factor in below.compactMap({ base($0)?.0 }) where !factor.variables.isEmpty {
                for i in tops.indices where budget.check() {
                    guard let part = algebra.form(.quotient(tops[i], factor)), part.isPolynomial else { continue }
                    let above = Expr.sum(tops.indices.map { $0 == i ? algebra.expr(part) : tops[$0] })
                    let hint = "\(factor.inline) has to divide every term of the numerator before it cancels.", under = tidy(.quotient(b, factor))
                    report(.quotient(above, under), nil, Mistake(.illegalCancel, hint, weight: 5))
                    // \frac{x+1+x}{x(x+1)} = \frac{1+x}{x+1}
                    if part.constant?.isOne == true, tops.count > 2 { report(.quotient(.total(tops.indices.filter { $0 != i }.map { tops[$0] }), under), nil, Mistake(.illegalCancel, hint, weight: 5)) }
                }
            }
        }
        if b.terms.count > 1 {
            let bottoms = b.terms
            // a/(b+c) = a/b + a/c
            report(.sum(bottoms.map { term in term.unsigned.isNegative ? .negative(.quotient(a, term.unsigned.1)) : .quotient(a, term) }), nil, Mistake(.addedFractions, "A sum in the denominator cannot be split: $\\frac{a}{b+c}$ is not $\\frac{a}{b}+\\frac{a}{c}$.", weight: 5))
            // (a+c)/(b+c) = a/b
            for (i, top) in tops.enumerated() {
                for (j, bottom) in bottoms.enumerated() where (tops.count > 1 || bottoms.count > 1) && budget.check() {
                    guard let ratio = algebra.form(.quotient(top, bottom)), let c = ratio.constant, !c.isZero else { continue }
                    var (p, q) = (tops, bottoms)
                    p.remove(at: i)
                    q.remove(at: j)
                    let hint = "Only factors cancel, not terms: \(top.unsigned.1.inline) is part of a sum."
                    if c.isOne {
                        let (above, below) = (p.isEmpty ? Expr.one : .total(p), Expr.total(q))
                        report(.quotient(above, below), nil, Mistake(.illegalCancel, hint, weight: 6, isLiteral: true))
                        if above.unsigned.isNegative, below.unsigned.isNegative { report(.quotient(tidy(above.negated), tidy(below.negated)), nil, Mistake(.illegalCancel, hint, weight: 6, isLiteral: true)) }
                    }
                    let (n, m) = (Expr(Rational(c.top)), Expr(Rational(c.bottom)))
                    report(.quotient(.add(p + [n]), .add(q + [m])), nil, Mistake(.illegalCancel, hint, weight: 5, isLiteral: true))
                }
            }
        }
        leftFactor(a.factors, below, report)
        // \frac{(x-3)(x+3)}{x(x+3)} = \frac{x+3}{x}
        func contains(_ p: Expr, _ q: Expr) -> Bool { algebra.form(q).flatMap { q in algebra.form(p)?.top.divided(by: q.top) } != nil }
        for p in a.factors where p.terms.count > 1 && tidy(p).terms.count == p.terms.count && !p.terms.contains(where: \.isProductOfSums) {
            for q in below where q.terms.count > 1 && !contains(p, q) && !contains(q, p) {
                report(.divide(.times(without(p, in: a.factors)), .times(without(q, in: below))), nil, Mistake(.illegalCancel, "\(p.inline) and \(q.inline) are different factors, so they do not cancel.", weight: 5, isLiteral: true))
            }
        }
        // (x^{2}-9)/(x-3) = x-3
        if tops.count > 1, tops.count == b.terms.count, let right = algebra.form(e) {
            for sign in [1, -1] {
                let parts = zip(tops, b.terms).enumerated().map { i, pair in Expr.multiply([i == 0 ? .one : Expr(sign), .quotient(pair.0, pair.1)]) }
                let isWhole = right.isPolynomial, sum = Expr.add(parts)
                guard isWhole || algebra.form(sum)?.constant == nil else { continue }
                report(sum, algebra.expr(right), Mistake(.illegalCancel, isWhole ? "A fraction cannot be divided term by term. Factorise \(a.inline) first, then cancel the common factor." : "A fraction with a sum below cannot be divided term by term: only common factors of the whole numerator and denominator cancel.", weight: isWhole ? 6 : 5))
            }
        }
        // x/x = 0
        if let value = algebra.form(e)?.constant, value.magnitude.isOne { report(.zero, Expr(value), Mistake(.illegalCancel, value.isOne ? "\(a.inline) divided by itself is $1$, not $0$." : "\(a.inline) divided by \(b.inline) is $-1$, not $0$.", weight: tops.count > 1 ? 7 : 4)) }
        // \frac{x}{3x} = 3
        if let right = tidy(e) as Expr?, case .quotient(let one, let left) = right, one.isOne, !a.variables.isEmpty, !a.contains(where: { if case .quotient = $0 { return true } else { return false } }) {
            for wrong in [left, .zero] { report(wrong, right, Mistake(.illegalCancel, "When the whole numerator \(a.inline) cancels, a $1$ is left above.", weight: 4)) }
        }
        divided(e, tops, b.terms, report)
        // \frac{3}{x^{-2}} = 3x^{-2}
        if case .power(let x, let n) = b, !x.isComplex, !n.isZero {
            let isNegative = algebra.form(n)?.top.leading.value.isNegative == true, up = Expr.power(x, tidy(n.negated)), example = isNegative ? "\\frac{1}{a^{-n}}=a^{n}" : "\\frac{1}{a^{n}}=a^{-n}"
            report(a.isOne ? b : a * b, a.isOne ? up : .multiply(a.factors + [up]), Mistake(.negativeExponent, "The exponent changes its sign when a power moves from the denominator to the numerator: $\(example)$.", weight: 5))
            // \frac{3}{x^{2}} = (3x)^{-2}
            if a.variables.isEmpty, !a.isOne { report(.power(a * x, tidy(n.negated)), .multiply([a, up]), Mistake(.powerOfProduct, "Only \(x.inline) has an exponent here. \(a.inline) has none, so it stays in front.", weight: 5)) }
        }
        // \frac{1}{\sqrt{x}} = x^{\frac{1}{2}}, \frac{1}{\sqrt{x}} = x^{-2}
        if case .root(let x, let n) = b, !x.variables.isEmpty, let k = n.int, k > 1 {
            let (base, m): (Expr, Expr) = { if case .power(let base, let m) = x, m.int != nil { return (base, m) } else { return (x, .one) } }()
            let own = Expr.power(base, .quotient(m, n)), up = Expr.power(base, .negative(.quotient(m, n))), hint = "\(b.inline) is \(own.inline), and below the fraction bar the exponent gets a minus: $\\frac{1}{a^{n}}=a^{-n}$."
            for wrong in [own, .power(x, n.negated), .power(x, n)] { report(a.isOne ? wrong : a * wrong, a.isOne ? up : .multiply(a.factors + [up]), Mistake(.negativeExponent, hint, weight: 6)) }
        }
        // \frac{1}{\frac{1}{a}+\frac{1}{b}} = \frac{a+b}{ab}
        if a.isOne, b.isFractional { report(b, nil, Mistake(.invertedWrongFraction, "This is only the denominator \(b.inline). The $1$ above still has to be divided by it.", weight: 5)) }
        // \frac{(a-b)^{2}}{(a-b)(a+b)} = \frac{a+b}{a-b}
        if !b.variables.isEmpty, !a.variables.isEmpty, let f = algebra.form(e), f.top.constant == nil, f.bottom.constant == nil, let g = algebra.form(b), g.isPolynomial, g.top.terms.count != f.bottom.terms.count || g.top.divided(by: f.bottom)?.constant == nil {
            let (top, bottom) = (algebra.expr(Fraction(f.top)), algebra.expr(Fraction(f.bottom)))
            report(.quotient(bottom, top), nil, Mistake(.illegalCancel, "After cancelling, \(top.inline) is left above and \(bottom.inline) below.", weight: 6))
        }
        // Upside down
        // \frac{\sin x}{1-\cos x} upside down is \frac{\sin x}{1+\cos x} as well.
        let isDivision = algebra.divisions.contains(e), isPlain = (a.factors + b.factors).allSatisfy { $0.name != nil || $0.rational != nil }
        if !b.isComplex { report(.quotient(b, a), nil, Mistake(.invertedWrongFraction, isDivision ? "This is the wrong way round: \(a.inline) is divided by \(b.inline)." : "\(e.inline) got turned upside down: \(a.inline) belongs above and \(b.inline) below.", weight: a.rational != nil && b.rational != nil ? 4 : 2, isLiteral: !isPlain)) }
        // Not divided, or multiplied instead
        if !a.isOne, b.rational.map({ !$0.magnitude.isOne && !$0.isZero }) ?? (b.variables.isEmpty ? algebra.form(b)?.constant?.magnitude.isOne != true : b.size(limit: 12) < 10) {
            report(a, nil, Mistake(.arithmetic, "The division by \(b.inline) is missing.", weight: 3))
            report(a * b, nil, Mistake(.arithmetic, "Divide by \(b.inline), do not multiply.", weight: 3))
        }
        // \frac{15ab}{5b} = 3ab
        if below.count > 1, tops.count == 1 {
            for (i, factor) in below.enumerated() {
                var others = below
                others.remove(at: i)
                report(.quotient(a, .times(others)), nil, Mistake(.illegalCancel, "The division by \(factor.inline) is missing.", weight: 3))
            }
        }
        // x^{a}/x^{b}
        for p in a.factors {
            for q in below {
                // \frac{\sqrt{12}}{\sqrt{3}} = \sqrt{9}
                if case .root(let u, let n) = p, case .root(let v, n) = q {
                    let rest = Expr.divide(.times(without(p, in: a.factors)), .times(without(q, in: below)))
                    func with(_ new: Expr) -> Expr { rest.isOne ? new : .multiply([rest, new]) }
                    report(with(.root(u - v, index: n)), with(.root(.quotient(u, v), index: n)), Mistake(.rootOfProduct, "Dividing roots divides what is inside, it does not subtract: $\\frac{\\sqrt{a}}{\\sqrt{b}}=\\sqrt{\\frac{a}{b}}$.", weight: 6))
                }
                guard let (x, n) = base(p), let (y, m) = base(q), !(n.isOne && m.isOne) else { continue }
                // \frac{6^{x}}{2^{x}} = 4^{x}
                if x != y, n == m, let c = x.rational, let d = y.rational, a.factors.count == 1, below.count == 1 {
                    if !isRoot(p) || !isRoot(q) { report(.power(Expr(c - d), n), .power(tidy(x / y), n), Mistake(.multipliedExponents, "The exponents are equal, so divide the bases, do not subtract them: $\\frac{a^{n}}{b^{n}}=\\left(\\frac{a}{b}\\right)^{n}$.", weight: 5)) }
                }
                if x != y, n != m, !n.isOne, !m.isOne, let (hint, base) = differentBases(x, n, y, m, isProduct: false) {
                    let rest = Expr.divide(.times(without(p, in: a.factors)), .times(without(q, in: below)))
                    for wrong in [x / y, x, y] + (base.map { [$0] } ?? []) { report(rest.isOne ? .power(wrong, tidy(n - m)) : .multiply([rest, .power(wrong, tidy(n - m))]), nil, Mistake(.multipliedExponents, hint, weight: 5)) }
                }
                guard x == y else { continue }
                let rest = Expr.divide(.times(without(p, in: a.factors)), .times(without(q, in: below)))
                // \frac{3(x+1)}{(x+1)^{2}} = 3
                if let left = algebra.form(n - m)?.constant, !left.isZero {
                    report(rest, tidy(e), Mistake(.illegalCancel, "\(Expr.quotient(p, q).inline) is not $1$: a factor \(tidy(.power(x, Expr(left.magnitude))).inline) is left \(left.isNegative ? "below" : "above").", weight: 6))
                }
                func with(_ new: Expr) -> Expr { rest.isOne ? new : .multiply([rest, new]) }
                let right = with(.raise(x, tidy(n - m))), hint = "Dividing powers of the same base subtracts the exponents: $\\frac{a^{m}}{a^{n}}=a^{m-n}$."
                if m.rational?.isOne != true { report(with(.power(x, .quotient(n, m))), right, Mistake(.multipliedExponents, hint, weight: 5)) }
                report(with(.power(x, tidy(n + m))), right, Mistake(.multipliedExponents, hint, weight: 4))
                // \frac{e^{x}}{e} = e^{x}-1
                if m.isOne, !n.variables.isEmpty { report(with(.power(x, n) - .one), right, Mistake(.multipliedExponents, "The $-1$ belongs in the exponent: $\\frac{a^{n}}{a}=a^{n-1}$.", weight: 2)) }
                // \frac{\sqrt{2}}{2} has no exponents to subtract.
                if !x.variables.isEmpty || n.rational?.isInteger != false && m.rational?.isInteger != false { report(with(.power(x, tidy(m - n))), right, Mistake(.multipliedExponents, hint + " Here that is \((n - m).inline).", weight: 5)) }
                if x.rational != nil, rest.isOne { report(.power(.one, tidy(n - m)), right, Mistake(.multipliedExponents, "The base stays \(x.inline) when you divide powers.", weight: 8, isLiteral: true)) }
            }
        }
        // \ln a / \ln b
        if let (u, make) = logOf(a), let (v, _) = logOf(b) {
            let hint = "A quotient of logarithms is not the logarithm of a quotient: $\\ln\\frac{a}{b}=\\ln a-\\ln b$."
            report(make(.quotient(u, v)), nil, Mistake(.logQuotient, hint, weight: 5))
            for wrong in [make(u) - make(v), make(u - v)] { report(wrong, nil, Mistake(.logQuotient, hint, weight: 5)) }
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
            let pairs: [MathFunction: (MathFunction, [MathFunction])] = [.cos: (.sec, [.csc, .sin]), .sin: (.csc, [.sec, .cos]), .tan: (.cot, [.tan]), .cot: (.tan, [.cot])]
            if let (right, wrong) = pairs[f] { for name in wrong { report(.function(name, u), .function(right, u), Mistake(.trigIdentity, "$\\frac{1}{\\\(f.rawValue) x}=\\\(right.rawValue) x$.", weight: 4)) } }
        }
        // a/b \cdot c read as a/(bc)
        if case .function(.factorial, let n) = a, case .function(.factorial, let m) = b {
            for wrong in [.function(.factorial, tidy(.quotient(n, m))), Expr.quotient(n, m), .function(.factorial, tidy(n - m))] { report(wrong, tidy(e), Mistake(.counting, "Factorials do not cancel like that: write out \(a.inline) and \(b.inline).", weight: 5)) }
        }
    }

    /// `\frac{2x+4}{6x+8} = \frac{x+4}{3x+8}`: a common factor cancelled in some of the terms only.
    private func divided(_ e: Expr, _ tops: [Expr], _ bottoms: [Expr], _ report: Report) {
        let all = tops + bottoms, places = all.indices
        guard bottoms.count > 1 || tops.count > 1, all.count <= 4 else { return }
        let numbers = all.map { $0.unsigned.1.rational ?? $0.unsigned.1.factors.first?.rational ?? .one }
        guard numbers.allSatisfy(\.isInteger) else { return }
        let k = Rational(numbers.reduce(BigInt(0)) { BigInt.gcd($0, $1.top) })
        guard k > 1, bottoms.count > 1 || bottoms[0].rational != k else { return }
        let parts = all.map { tidy($0 / Expr(k)) }
        func fraction(_ terms: [Expr]) -> Expr { .quotient(.sum(Array(terms.prefix(tops.count))), .sum(Array(terms.dropFirst(tops.count)))) }
        for chosen in 1..<(1 << all.count) - 1 {
            let left = places.filter { chosen & 1 << $0 == 0 }
            let names = left.map { all[$0].unsigned.1.inline }, list = (names.count > 1 ? [names.dropLast().joined(separator: ", ")] : []) + names.suffix(1)
            report(fraction(places.map { chosen & 1 << $0 == 0 ? all[$0] : parts[$0] }), fraction(parts), Mistake(.illegalCancel, "Cancelling \(Expr(k).inline) divides every term by \(Expr(k).inline), also \(list.joined(separator: " and ")).", weight: 5))
        }
    }

    private func without(_ e: Expr, in all: [Expr]) -> [Expr] {
        var all = all
        if let i = all.firstIndex(of: e) { all.remove(at: i) }
        return all
    }

    /// `\sqrt{x+4} = \sqrt{x}+4`, `e^{x+1} = e^{x}+1`. A light weight, for as equations both have solutions.
    private func slippedOut(_ terms: [Expr], _ kind: MistakeKind, _ report: Report, _ hint: (String) -> String, _ outer: (Expr) -> Expr) {
        for i in terms.indices where terms.count < 5 {
            let rest = Expr.total(terms.indices.filter { $0 != i }.map { terms[$0] }), sign = terms[i].unsigned.isNegative ? "-" : i > 0 ? "+" : ""
            report(outer(rest) + terms[i], nil, Mistake(kind, hint(sign + terms[i].unsigned.1.latex), weight: 2))
        }
    }

    private func power(_ e: Expr, _ a: Expr, _ n: Expr, _ report: Report) {
        let whole = n.int
        // 2^{x} = 2x. As an equation it has solutions.
        if n.name != nil { report(.multiply([a, n]), nil, Mistake(.powerOfProduct, "The \(n.inline) is an exponent, not a factor: $\(Expr.power(a, 3).latex)$ would be $\(Expr.product([a, a, a]).latex)$, not $\(Expr.product([a, 3]).latex)$.", weight: 2)) }
        if case .sum(let terms) = n {
            slippedOut(terms, .addedExponents, report) { "All of \(n.inline) is the exponent, so $\($0)$ has to stay up there: $a^{m+n}=a^{m}\\cdot a^{n}$." } _: { .power(a, $0) }
        }
        // (a+b)^{n} = a^{n}+b^{n}
        if case .sum(let terms) = a, whole == nil { report(.sum(terms.map { $0.unsigned.isNegative ? .negative(.power($0.unsigned.1, n)) : .power($0, n) }), nil, Mistake(.powerOfSum, "A power of a sum is not the sum of the powers.", weight: 7)) }
        if case .sum(let terms) = a, let whole, whole >= 2, whole <= 6 {
            let right = tidy(e)
            let powers = Expr.sum(terms.map { term in term.unsigned.isNegative && whole % 2 == 0 ? .power(term.unsigned.1, n) : term.unsigned.isNegative ? .negative(.power(term.unsigned.1, n)) : .power(term, n) })
            let kept = Expr.sum(terms.map { term in term.unsigned.isNegative ? .negative(.power(term.unsigned.1, n)) : .power(term, n) })
            if terms.count == 2, whole == 2 {
                let (p, q) = (terms[0], terms[1]), middle = tidy(.multiply([2, p, q]))
                let rule = q.unsigned.isNegative ? "$(a-b)^{2}=a^{2}-2ab+b^{2}$" : "$(a+b)^{2}=a^{2}+2ab+b^{2}$"
                // (2+3)^{2} = 13
                let inside = terms.allSatisfy { $0.rational != nil } ? algebra.form(a)?.constant : nil
                let hint = inside.map { "The brackets come first: \(e.inline) is $\(Expr.power(algebra.number($0), n).latex)$, not $\(kept.latex)$." } ?? "\(rule), so the middle term \(middle.inline) is missing."
                report(powers, right, Mistake(.powerOfSum, hint, weight: 7))
                report(kept, right, Mistake(.powerOfSum, q.unsigned.isNegative && inside == nil ? "\(rule): the middle term \(middle.inline) is missing, and the last term is positive." : hint, weight: 7))
                // Nobody multiplies (3-1)^{2} out.
                if terms.allSatisfy({ $0.rational.map { $0.magnitude <= 10 } ?? false }) { return }
                let (pp, qq) = (Expr.power(p, 2), Expr.power(q, 2))
                report(.sum([pp, p * q, qq]), right, Mistake(.powerOfSum, "\(rule): the middle term is doubled, \(middle.inline).", weight: 6))
                report(.sum([pp, .multiply([2, p, q]), qq.negated]), right, Mistake(.powerOfSum, "\(rule): the last term is positive.", weight: e.variables.isEmpty ? 4 : 5))
                report(.sum([pp, .multiply([-2, p, q]), qq]), right, Mistake(.powerOfSum, "\(rule): check the sign of the middle term.", weight: 5))
                report(.sum([pp, .multiply([2, p, q]), q]), right, Mistake(.powerOfSum, "\(rule): the last term is squared as well.", weight: 4))
                report(.sum([pp, .multiply([2, p]), qq]), right, Mistake(.powerOfSum, "\(rule): the middle term is \(middle.inline).", weight: 4))
                report(.sum([pp, .multiply([2, q]), qq]), right, Mistake(.powerOfSum, "\(rule): the middle term is \(middle.inline).", weight: 4))
                // (2a-3b)^{2} = 2a^{2}-12ab+3b^{2}
                for (a, b) in [(loose(p), nil), (nil, loose(q)), (loose(p), loose(q))] {
                    guard let term = a.map({ _ in p }) ?? b.map({ _ in q }), let c = term.unsigned.1.factors[0].rational else { continue }
                    let hint = squared(term, c)
                    report(.sum([a ?? pp, .multiply([2, p, q]), b ?? qq]), right, Mistake(.powerOfProduct, hint, weight: 6))
                    for last in [b ?? qq, (b ?? qq).negated] { report(.sum([a ?? pp, last]), right, Mistake(.powerOfSum, hint + " The middle term \(middle.inline) is missing.", weight: 5)) }
                }
                for (term, other) in [(p, qq), (q, pp)] {
                    guard case .root(let u, .two) = term.unsigned.1 else { continue }
                    report(.sum([.power(u, 2), .multiply([2, p, q]), other]), right, Mistake(.powerOfSum, "\(Expr.power(term.unsigned.1, 2).inline) is \(u.inline), not \(tidy(.power(u, 2)).inline): the root and the square undo each other.", weight: 6))
                }
                // (e^{x}+1)^{2} = e^{x^{2}}+2e^{x}+1
                for (term, other) in [(p, qq), (q, pp)] {
                    guard case .power(let u, let m) = term.unsigned.1 else { continue }
                    for wrong in [Expr.power(m, 2), m + 2, m] { report(.sum([.power(u, wrong), .multiply([2, p, q]), other]), right, Mistake(.addedExponents, "A power of a power multiplies the exponents: \(Expr.power(term.unsigned.1, 2).inline) is \(Expr.power(u, tidy(.multiply([2, m]))).inline).", weight: 5)) }
                }
                // (x+3)^{2} = x^{2}+6x+6
                if case let size = q.unsigned.1, size.rational != nil {
                    for last in [tidy(size * 2), tidy(size * -2)] { report(.sum([pp, .multiply([2, p, q]), last]), right, Mistake(.powerOfSum, "\(rule): " + meaning(.power(size, 2), size, 2), weight: 5)) }
                }
            } else {
                if terms.count == 2, whole == 3, terms[1].rational != nil {
                    let (p, q) = (terms[0], terms[1])
                    report(.sum([.power(p, 3), .multiply([3, p, p, q]), .multiply([3, p, q, q]), tidy(q * 3)]), right, Mistake(.powerOfSum, meaning(.power(q.unsigned.1, 3), q.unsigned.1, 3), weight: 5))
                }
                // (a+b+c)^{2} = a^{2}+b^{2}+c^{2}+2abc
                if terms.count == 3, whole == 2 {
                    let mixed = [(0, 1), (0, 2), (1, 2)].map { Expr.multiply([terms[$0.0], terms[$0.1]]) }
                    let hint = "Multiply each term with each term. Besides the squares that gives every product twice: \(tidy(mixed[0] * 2).inline), \(tidy(mixed[1] * 2).inline) and \(tidy(mixed[2] * 2).inline)."
                    for rest in [[Expr.multiply([2] + terms)], [.multiply(terms)], mixed, [mixed[0] * 2]] { report(.sum(terms.map { .power($0, 2) } + rest), right, Mistake(.powerOfSum, hint, weight: 6)) }
                }
                report(powers, right, Mistake(.powerOfSum, "A power of a sum is not the sum of the powers. Multiply the brackets out.", weight: 7))
                report(kept, right, Mistake(.powerOfSum, "A power of a sum is not the sum of the powers. Multiply the brackets out.", weight: 7))
            }
            report(.multiply([n, a]), right, Mistake(.powerOfSum, "\(e.inline) is \(a.inline) multiplied by itself, not \(n.inline) times \(a.inline).", weight: 4))
        }
        // (-3a^{2})^{3} is a power of -3 and of a^{2}.
        let factors: [Expr] = { if case .product(let all) = a { return all } else if case .negative(.product(let all)) = a { return [all[0].negated] + all.dropFirst() } else { return [] } }()
        if factors.count > 1 {
            let right = Expr.product(factors.map { .power($0, n) })
            // (x^{2}y^{3})^{4} = x^{6}y^{7}
            if let k = n.rational, factors.contains(where: { if case .power(_, let m) = $0 { return m.rational != nil } else { return false } }) {
                for one in [Rational.zero, .one] {
                    // Of the exponents in (x^{2}y^{3})^{2}, only 3+2 is not 3\cdot 2. An x without one counts as x^{1}.
                    let exponents = factors.compactMap { factor -> Rational? in if case .power(_, let m) = factor { return m.rational } else { return one.isOne && factor.rational == nil ? one : nil } }
                    guard let own = exponents.first(where: { $0 * k != $0 + k }) else { continue }
                    let wrong = factors.map { factor -> Expr in
                        if case .power(let x, let m) = factor, let m = m.rational { return .power(x, Expr(m + k)) }
                        return .power(factor, Expr(factor.rational == nil ? k + one : k))
                    }
                    report(.multiply(wrong), right, Mistake(.addedExponents, "A power of a power multiplies the exponents: \(Expr.product([Expr(own), n]).inline) is \(Expr(own * k).inline), not \(Expr(own + k).inline).", weight: 7))
                }
            }
            for i in factors.indices {
                report(.multiply(factors.indices.map { $0 == i ? factors[$0] : .power(factors[$0], n) }), right, Mistake(.powerOfProduct, "The exponent belongs to every factor, also to \(factors[i].inline): $(ab)^{n}=a^{n}b^{n}$.", weight: 6))
                // (2x)^{-2} = 4x^{-2}
                if n.rational?.isNegative == true {
                    report(.multiply(factors.indices.map { .power(factors[$0], $0 == i ? n.negated : n) }), right, Mistake(.negativeExponent, "The exponent \(n.inline) belongs to every factor, with its minus also to \(factors[i].inline): $(ab)^{n}=a^{n}b^{n}$.", weight: 6))
                }
                // (2x^{3})^{2} = 4x^{5}, (3\sqrt{2})^{2} = 9\cdot 4
                if case .power(let x, let m) = factors[i], m.rational != nil {
                    let hint = "A power of a power multiplies the exponents: $\\left(a^{m}\\right)^{n}=a^{mn}$."
                    for wrong in [m + n, .power(m, n)] { report(.multiply(factors.indices.map { .power($0 == i ? x : factors[$0], $0 == i ? tidy(wrong) : n) }), right, Mistake(.addedExponents, hint, weight: 5)) }
                }
                if case .root(let u, let index) = factors[i], index == n {
                    report(.multiply(factors.indices.map { $0 == i ? .power(u, n) : .power(factors[$0], n) }), right, Mistake(.rootOfProduct, "\(Expr.power(factors[i], n).inline) is \(u.inline): the root and the power undo each other.", weight: 6))
                }
                // (-2x)^{2} = -4x^{2} is a slip with the sign.
                guard let c = factors[i].rational, let k = n.rational else { continue }
                func with(_ value: Rational) -> Expr { .multiply(factors.indices.map { $0 == i ? Expr(value) : .power(factors[$0], n) }) }
                if k.int.flatMap({ c.raised(to: $0) }) != -(c * k) { report(with(c * k), right, Mistake(.powerOfProduct, meaning(Expr.power(factors[i], n), factors[i], n), weight: 5)) }
                // (-3x)^{2} = 6x^{2}, \left(\frac{2}{3}x\right)^{2} = \frac{4}{3}x^{2}
                if let k = k.int, k > 1, k < 5, let above = Rational(c.top).raised(to: k), let below = Rational(c.bottom).raised(to: k) {
                    let sizes = [c.magnitude * Rational(k)] + (c.isNegative ? [c.magnitude] : []) + (c.isInteger ? [] : [c.divided(by: Rational(k)), above.divided(by: Rational(c.bottom)), Rational(c.top).divided(by: below), Rational(k * k) * c]).compactMap { $0 }
                    let hint = "Work out \(Expr.power(factors[i], n).inline) first: it is $\(Array(repeating: factors[i].unsigned.isNegative ? "\\left(\(factors[i].latex)\\right)" : factors[i].latex, count: k).joined(separator: "\\cdot "))$."
                    for size in sizes { report(with(size), right, Mistake(.powerOfProduct, hint, weight: 4)) }
                    // (0.5x)^{2} = 2.5x^{2}
                    if !e.variables.isEmpty, case .decimal(_, let places) = factors[i].unsigned.1, let value = c.raised(to: k) {
                        var size = value
                        for _ in 0..<(k * places) {
                            size = size * 10
                            report(with(size), right, Mistake(.powerOfProduct, "Count the digits after the point: $\(factors[i].latex)$ has \(places == 1 ? "one" : "$\(places)$"), so \(Expr.power(factors[i], n).inline) has $\(k * places)$.", weight: 4))
                        }
                    }
                }
            }
        }
        if case .quotient(let p, let q) = a {
            let right = Expr.quotient(.power(p, n), .power(q, n)), hint = "The exponent belongs to numerator and denominator: $\\left(\\frac{a}{b}\\right)^{n}=\\frac{a^{n}}{b^{n}}$."
            report(.quotient(.power(p, n), q), right, Mistake(.powerOfProduct, hint, weight: 6))
            report(.quotient(p, .power(q, n)), right, Mistake(.powerOfProduct, hint, weight: 6))
            // \left(\frac{x}{3}\right)^{2} = \frac{x^{2}}{6}
            if n.int ?? 0 > 1 {
                if q.rational != nil { report(.quotient(.power(p, n), tidy(q * n)), right, Mistake(.powerOfProduct, meaning(.power(q, n), q, n), weight: 5)) }
                if p.rational != nil { report(.quotient(tidy(p * n), .power(q, n)), right, Mistake(.powerOfProduct, meaning(.power(p, n), p, n), weight: 5)) }
            }
            // \left(\frac{2}{3}\right)^{2} = \frac{4}{6}
            if p.terms.count == 1, q.terms.count == 1, n.int ?? 0 > 1 { report(.quotient(tidy(p * n), tidy(q * n)), right, Mistake(.powerOfProduct, "The exponent does not multiply by \(n.inline): \(e.inline) is $\(Array(repeating: a.latex, count: min(n.int ?? 2, 4)).joined(separator: "\\cdot "))$.", weight: 6, isLiteral: true)) }
            // \left(\frac{2x}{y}\right)^{2} = \frac{2x^{2}}{y^{2}}
            for (part, isTop) in [(p, true), (q, false)] {
                guard case .product(let factors) = part else { continue }
                for i in factors.indices {
                    func with(_ factor: Expr) -> Expr {
                        let wrong = Expr.multiply(factors.indices.map { $0 == i ? factor : .power(factors[$0], n) })
                        return isTop ? .quotient(wrong, .power(q, n)) : .quotient(.power(p, n), wrong)
                    }
                    report(with(factors[i]), right, Mistake(.powerOfProduct, "The exponent belongs to every factor, also to \(factors[i].inline): $(ab)^{n}=a^{n}b^{n}$.", weight: 6))
                    // \left(\frac{2x}{y}\right)^{3} = \frac{6x^{3}}{y^{3}}
                    if factors[i].rational != nil, n.int ?? 0 > 1 { report(with(tidy(factors[i] * n)), right, Mistake(.powerOfProduct, meaning(.power(factors[i], n), factors[i], n), weight: 5)) }
                }
            }
        }
        if case .power(let x, let m) = a {
            let right = Expr.power(x, tidy(m * n)), hint = "A power of a power multiplies the exponents: $\\left(a^{m}\\right)^{n}=a^{mn}$."
            // (2^{x})^{3} = 6^{x}
            if x.rational != nil, n.rational != nil, !m.variables.isEmpty { report(.power(tidy(x * n), m), right, Mistake(.addedExponents, "The \(n.inline) is an exponent, so it does not multiply the base: \(e.inline) is \(right.inline).", weight: 6)) }
            report(.power(x, tidy(m + n)), right, Mistake(.addedExponents, hint, weight: 6))
            report(.power(x, .power(m, n)), right, Mistake(.addedExponents, hint, weight: 5))
        }
        if case .negative(let u) = a, let whole {
            if whole % 2 == 0 { report(.negative(.power(u, n)), .power(u, n), Mistake(.wrongSign, "\(e.inline) is positive: an even power removes the minus.", weight: 5)) }
            else { report(.power(u, n), .negative(.power(u, n)), Mistake(.wrongSign, "\(e.inline) is negative: an odd power keeps the minus.", weight: 5)) }
        }
        // 4^{x} = 2^{x+2}
        if let base = a.rational, base > .one, base.isInteger, n.rational == nil, let (root, k) = [2, 3, 4, 5, 6].lazyCompactMap({ k in base.root(k).map { ($0, k) } }).first {
            let right = Expr.power(Expr(root), tidy(.multiply([Expr(k), n])))
            // 8^{x+1} = 2^{3x+1}
            let first = n.terms.count > 1 ? [Expr.total([.multiply([Expr(k), n.terms[0]])] + n.terms.dropFirst())] : []
            for wrong in [n + Expr(k), n] + first { report(.power(Expr(root), tidy(wrong)), right, Mistake(.addedExponents, "\(a.inline) is $\(Expr(root).latex)^{\(k)}$, and a power of a power multiplies the exponents: \(e.inline) is \(right.inline).", weight: 5)) }
        }
        // (-1)^{2n+1} = 1
        if a.rational == Rational(-1), n.rational == nil, let f = algebra.form(n), f.isPolynomial, case let rest = f.top - Poly(.one, f.top.terms[.one] ?? .zero), let half = Rational(1, 2), rest.scaled(by: half).content.isInteger, rest.content.isInteger, let start = f.top.terms[.one].map({ $0.int }) ?? 0 {
            let isOdd = start % 2 != 0
            report(isOdd ? .one : .minusOne, isOdd ? .minusOne : .one, Mistake(.wrongSign, "\(n.inline) is \(isOdd ? "odd" : "even"), so \(e.inline) is $\(isOdd ? "-1" : "1")$.", weight: 6))
        }
        if let value = n.rational {
            if value.isNegative {
                let size = Expr(-value), right = Expr.quotient(.one, .raise(a, size)), hint = "A negative exponent means one over: $a^{-n}=\\frac{1}{a^{n}}$."
                report(.negative(.raise(a, size)), right, Mistake(.negativeExponent, hint, weight: 6))
                report(.negative(right), right, Mistake(.negativeExponent, hint + " It does not make the number negative.", weight: 5))
                report(.raise(a, size), right, Mistake(.negativeExponent, hint, weight: 5))
                // \left(\frac{2}{3}\right)^{-2} = \frac{3}{2}
                if value < -1 {
                    let once: Expr, whole: String
                    if case .quotient(let p, let q) = a { (once, whole) = (.quotient(q, p), Expr.power(.quotient(q, p), size).latex) } else { (once, whole) = (.quotient(.one, a), "\\frac{1}{\(Expr.power(a, size).latex)}") }
                    report(once, tidy(e), Mistake(.negativeExponent, "The minus only turns \(a.inline) over. The power \(size.inline) stays: $\(e.latex)=\(whole)$.", weight: 5))
                }
                if a.rational != nil {
                    report(.multiply([a, n]), right, Mistake(.negativeExponent, hint, weight: 4))
                    // 2^{-3} = \frac{1}{6}
                    if value.isInteger, value < -1 { report(.quotient(.one, .multiply([a, size])), right, Mistake(.arithmetic, meaning(.power(a, size), a, size), weight: 5)) }
                }
            }
            if value.isZero {
                report(.zero, .one, Mistake(.zeroExponent, "Anything to the power of $0$ is $1$, not $0$.", weight: 6))
                report(a, .one, Mistake(.zeroExponent, "Anything to the power of $0$ is $1$.", weight: 5))
            }
            if !value.isInteger, let q = value.bottom.int, let p = value.top.magnitude.int {
                let root = Expr.root(.raise(a, Expr(p)), index: Expr(q)), right = value.isNegative ? .quotient(.one, root) : root
                let hint = "A fraction as exponent is a root: $a^{\\frac{m}{n}}=\\sqrt[n]{a^{m}}$."
                report(.multiply([n, a]), right, Mistake(.fractionalExponent, hint + (a.rational == nil ? "" : " It does not multiply \(a.inline) by \(n.inline)."), weight: 6))
                report(.quotient(.one, .power(a, Expr(q))), right, Mistake(.fractionalExponent, hint, weight: 4))
                // x^{-\frac{1}{2}} = x^{2}
                if p == 1 { report(.power(a, Expr(q)), right, Mistake(.fractionalExponent, value.isNegative ? "The $\(q)$ below in the exponent is a root, and the minus means one over: $a^{-\\frac{1}{n}}=\\frac{1}{\\sqrt[n]{a}}$." : hint, weight: 5)) }
                if p > 1 {
                    let turned = Expr.root(.power(a, Expr(q)), index: Expr(p))
                    for wrong in value.isNegative ? [.quotient(.one, turned), turned] : [turned] { report(wrong, right, Mistake(.fractionalExponent, hint + " The denominator is the root.", weight: 5)) }
                    // 27^{\frac{2}{3}} = 3
                    report(.root(a, index: Expr(q)), right, Mistake(.fractionalExponent, "The denominator \(Expr(q).inline) is the root, and the numerator \(Expr(p).inline) is still a power: \(Expr.power(.root(a, index: Expr(q)), Expr(p)).inline).", weight: 5))
                }
            }
            if let whole, whole > 1, let base = a.rational, !base.isZero, !base.isOne {
                // 9+4 for 3^{2}-(-2)^{2}: the sign is the likelier slip.
                report(Expr(base * Rational(whole)), tidy(e), Mistake(.arithmetic, meaning(e, a, n), weight: base.isNegative && whole == 2 && base.magnitude == 2 ? 4 : 6))
                report(Expr(base + Rational(whole)), tidy(e), Mistake(.arithmetic, meaning(e, a, n), weight: 3))
                // The 10^{2} of 5\% is not written.
                if e != .power(10, 2) { report(a, tidy(e), Mistake(.arithmetic, "The exponent \(n.inline) of \(e.inline) is missing.", weight: 3, isGuess: true)) }
            }
            // i^{2}
            if a == .i, let whole, whole > 1 {
                let hint = whole == 2 ? "$i^{2}=-1$." : "$i^{2}=-1$, so the powers of $i$ go $i,-1,-i,1$ and start again."
                for wrong in [Expr.one, .minusOne, .i, .negative(.i)] { report(wrong, tidy(e), Mistake(.imaginarySquare, hint, weight: 5)) }
            }
        }
        // e^{2x} = e^{2}\cdot e^{x}
        if case .product(let factors) = n, factors.count > 1, n.rational == nil {
            for (i, factor) in factors.enumerated() where factor.int != 1 {
                let rest = Expr.times(factors.indices.filter { $0 != i }.map { factors[$0] })
                report(.multiply([.raise(a, factor), .raise(a, rest)]), .power(.power(a, rest), factor), Mistake(.multipliedExponents, "Two powers multiplied add their exponents: \(Expr.product([.power(a, factor), .power(a, rest)]).inline) is \(Expr.power(a, .sum([rest, factor])).inline). A product in the exponent is a power of a power, \(Expr.power(.power(a, rest), factor).inline).", weight: 6))
            }
        }
        // a^{-n} = -a^{n}
        if n.rational == nil, n.unsigned.isNegative {
            let size = n.unsigned.1, right = Expr.quotient(.one, .power(a, size))
            for wrong in [Expr.negative(.power(a, size)), .negative(right)] { report(wrong, right, Mistake(.negativeExponent, "A negative exponent means one over: $a^{-n}=\\frac{1}{a^{n}}$.", weight: 6)) }
            report(.power(a, size), right, Mistake(.negativeExponent, "The minus sign in the exponent is missing. A negative exponent means one over: $\(e.latex)=\(right.latex)$.", weight: 6))
        }
        // e^{2x} = 2e^{x}
        if case .product(let factors) = n, let c = factors.first(where: { $0.int.map { $0 > 1 } == true }) {
            let rest = Expr.power(a, .times(without(c, in: factors)))
            report(.multiply([c, rest]), .power(rest, c), Mistake(.addedExponents, "The \(c.inline) stands in the exponent, so it is no factor in front: \(e.inline) is \(Expr.power(rest, c).inline).", weight: 5))
        }
        if case .sum(let terms) = n, terms.count == 2 {
            let right = Expr.product(terms.map { $0.unsigned.isNegative ? .quotient(.one, .raise(a, $0.unsigned.1)) : .raise(a, $0) })
            let minus = terms[1].unsigned.isNegative
            report(minus ? .power(a, terms[0]) - .raise(a, terms[1].unsigned.1) : .raise(a, terms[0]) + .raise(a, terms[1]), right,
                   Mistake(.addedExponents, minus ? "A difference in the exponent is a quotient: $a^{m-n}=\\frac{a^{m}}{a^{n}}$." : "A sum in the exponent is a product: $a^{m+n}=a^{m}\\cdot a^{n}$.", weight: 6))
        }
        // 2^{x+1} = 4^{x}, 2^{x+3} = 6\cdot 2^{x}
        if case .sum(let terms) = n, terms.count == 2, let base = a.rational, base > .one, let i = terms.firstIndex(where: { ($0.int ?? 0) < 0 }), let m = terms[i].int.map(abs), m > 1, m < 10, let c = base.raised(to: m) {
            let rest = Expr.power(a, terms[1 - i]), power = Expr.power(a, Expr(m))
            report(.quotient(rest, Expr(base * Rational(m))), .quotient(rest, Expr(c)), Mistake(.arithmetic, "\(e.inline) is \(Expr.quotient(rest, power).inline), and " + meaning(power, a, Expr(m)), weight: 6))
        }
        if case .sum(let terms) = n, terms.count == 2, let base = a.rational, base > .one, let i = terms.firstIndex(where: { ($0.int ?? 0) > 0 }), let m = terms[i].int, m < 10, let c = base.raised(to: m) {
            let rest = Expr.power(a, terms[1 - i]), right = Expr.product([Expr(c), rest]), split = "\(e.inline) is \(Expr.product([.raise(a, terms[i]), rest]).inline)"
            report(.power(Expr(c * base), terms[1 - i]), right, Mistake(.addedExponents, "\(split), and only \(a.inline) has the exponent \(terms[1 - i].inline).", weight: 5))
            if m > 1 { report(.product([Expr(base * Rational(m)), rest]), right, Mistake(.arithmetic, split + ", and " + meaning(.power(a, terms[i]), a, terms[i]), weight: 6)) }
        }
        if a == .e {
            // e^{\ln 3} = e^{3}
            if let (u, _) = logOf(n) { for wrong in [.power(.e, u), n] { report(wrong, u, Mistake(.logCancel, "$e^{\\ln a}=a$: power and logarithm undo each other, so \(wrong == n ? "the logarithm" : "the $e$") goes away as well.", weight: 7)) } }
            // e^{2\ln x} = 2x
            if case .product(let factors) = n, let log = factors.first(where: { logOf($0) != nil }), let (u, _) = logOf(log) {
                let rest = Expr.times(without(log, in: factors))
                report(.multiply([rest, u]), .power(u, rest), Mistake(.logCancel, "The factor \(rest.inline) becomes an exponent: $e^{n\\ln a}=a^{n}$.", weight: 8))
                report(n, .power(u, rest), Mistake(.logCancel, "$e^{n\\ln a}=a^{n}$: power and logarithm undo each other, so the logarithm goes away as well.", weight: 7))
            }
            if case .sum(let terms) = n {
                for (i, term) in terms.enumerated() {
                    guard let (u, _) = logOf(term), terms.count == 2 else { continue }
                    let other = terms[1 - i]
                    report(u + .power(.e, other), .product([u, .power(.e, other)]), Mistake(.logCancel, "$e^{a+\\ln b}=b\\,e^{a}$: a sum in the exponent is a product.", weight: 7))
                    report(u + other, .product([u, .power(.e, other)]), Mistake(.logCancel, "$e^{a+\\ln b}=b\\,e^{a}$: only the logarithm goes away.", weight: 5))
                }
            }
        }
        // \sin^{2}x = \sin x^{2}
        if case .function(let name, let u) = a, name.isTrigonometric || name == .ln || name == .log {
            report(.function(name, .power(u, n)), nil, Mistake(name.isTrigonometric ? .functionIsNotFactor : .logOfPower, "The power belongs to the whole \(a.inline), not to what is inside.", weight: 5))
            if name == .ln || name == .log { report(.multiply([n, a]), nil, Mistake(.logOfPower, "$\\ln a^{n}=n\\ln a$ works for a power inside, not for \(e.inline).", weight: 5)) }
            // \cos^{2}x = \frac{1-\cos 2x}{2}
            if whole == 2, name == .sin || name == .cos, !u.variables.isEmpty {
                func half(_ angle: Expr, _ isSine: Bool) -> Expr { .quotient(isSine ? .one - .function(.cos, angle) : .one + .function(.cos, angle), .two) }
                let double = tidy(.multiply([2, u]))
                for wrong in [half(double, name == .cos), half(u, name == .sin)] { report(wrong, half(double, name == .sin), Mistake(.trigIdentity, "Check the identity: $\\sin^{2}x=\\frac{1-\\cos 2x}{2}$ and $\\cos^{2}x=\\frac{1+\\cos 2x}{2}$.", weight: 5)) }
            }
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

    /// `2^{3}` means `2\cdot 2\cdot 2`, not `2\cdot 3`.
    private func meaning(_ power: Expr, _ a: Expr, _ n: Expr) -> String {
        let count = n.int ?? 0
        guard count > 1 else { return "\(power.inline) does not mean \(Expr.product([a, n]).inline)." }
        let factor = a.unsigned.isNegative ? "\\left(\(a.latex)\\right)" : a.latex
        return "\(power.inline) means $\(Array(repeating: factor, count: min(count, 4)).joined(separator: "\\cdot "))$\(count > 4 ? " and so on" : ""), not $\(factor)\\cdot \(n.latex)$."
    }

    /// `\sqrt{\frac{4x}{9}} = \frac{4}{9}\sqrt{x}`: the numbers came out of the root as they are.
    private func takenOutWhole(_ p: Expr, _ q: Expr, _ index: Expr, _ report: Report) {
        func split(_ e: Expr) -> (number: Expr?, rest: Expr) {
            guard let i = e.factors.firstIndex(where: { $0.int.map { $0 > 1 } == true }) else { return (nil, e) }
            return (e.factors[i], .times(e.factors.indices.filter { $0 != i }.map { e.factors[$0] }))
        }
        let (c, above) = split(p), (d, below) = split(q)
        func add(_ number: Expr, _ above: Expr, _ below: Expr) {
            let body = below == .one ? above : Expr.quotient(above, below), size = Expr.root(number, index: index), value = tidy(size)
            let shown = value.rational == nil ? "" : "=\(value.latex)", right = Expr.times([value.rational == nil ? size : value, .root(body, index: index)])
            report(.times([number, .root(body, index: index)]), right, Mistake(.rootOfProduct, "Only $\(size.latex)\(shown)$ comes out of this root, not \(number.inline).", weight: 6))
        }
        if let c, let d { add(.quotient(c, d), above, below) }
        if let c { add(c, above, q) }
        if let d { add(.quotient(.one, d), p, below) }
    }

    private func root(_ e: Expr, _ a: Expr, _ index: Expr, _ report: Report) {
        // \sqrt{(-3)^{2}} = -3
        if case .power(let x, let n) = a, n == index, let k = n.int, k > 0, k % 2 == 0, x.variables.isEmpty, case var env = Env(), x.lanes(&env).v[0] < 0 {
            report(x, tidy(.negative(x)), Mistake(.rootOfSquare, "\(e.inline) is not \(x.inline): a \(k == 2 ? "square root" : "root with an even index") is never negative.", weight: 7))
        }
        if case .sum(let terms) = a {
            slippedOut(terms, .rootOfSum, report) { "The root goes over all of \(a.inline), so $\($0)$ has to stay under it." } _: { .root($0, index: index) }
            // \sqrt{4a^{2}+4b^{2}} = 4\sqrt{a^{2}+b^{2}}
            if index == .two, let f = algebra.form(a), f.isPolynomial, let c = f.top.content.int, c > 3, case let k = Int(Double(c).squareRoot().rounded()), k * k == c, let small = f.top.content.inverse {
                let rest = algebra.expr(f.top.scaled(by: small))
                report(.product([Expr(c), .sqrt(rest)]), .product([Expr(k), .sqrt(rest)]), Mistake(.rootOfProduct, "$\\sqrt{\(c)}$ comes out of the root as $\(k)$.", weight: 5))
            }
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
            for i in factors.indices { report(.product(factors.indices.map { $0 == i ? factors[$0] : .root(factors[$0], index: index) }), right, Mistake(.rootOfProduct, "The root belongs to every factor: $\(index == .two ? "\\sqrt{ab}=\\sqrt{a}\\sqrt{b}" : "\\sqrt[n]{ab}=\\sqrt[n]{a}\\sqrt[n]{b}")$.", weight: 5)) }
            let roots = factors.map { factor -> Expr in if case .power(let x, let n) = factor, n == index { return x } else { return .root(factor, index: index) } }
            report(.sum(roots), right, Mistake(.rootOfProduct, "The root of a product is a product, not a sum: $\\sqrt{ab}=\\sqrt{a}\\sqrt{b}$.", weight: 5))
            // \sqrt{9x^{2}} = 9x
            for i in factors.indices where roots[i] != factors[i] { report(.product(factors.indices.map { $0 == i ? factors[$0] : roots[$0] }), right, Mistake(.rootOfProduct, "The root belongs to every factor, also to \(factors[i].inline).", weight: 5)) }
            // \sqrt[3]{27x^{6}} = 9x^{2}
            for i in factors.indices where !factors[i].isPowerOfTen { root(.root(factors[i], index: index), factors[i], index) { wrong, _, mistake in report(.product(factors.indices.map { $0 == i ? wrong : roots[$0] }), tidy(e), mistake) } }
        }
        if case .quotient(let p, let q) = a {
            let right = Expr.quotient(.root(p, index: index), .root(q, index: index))
            report(.quotient(.root(p, index: index), q), right, Mistake(.rootOfProduct, "The root belongs to numerator and denominator.", weight: 5))
            report(.quotient(p, .root(q, index: index)), right, Mistake(.rootOfProduct, "The root belongs to numerator and denominator.", weight: 5))
            if !e.variables.isEmpty { takenOutWhole(p, q, index, report) }
        }
        if let value = a.rational, index == .two {
            if value.isNegative { report(.negative(.root(Expr(-value), index: index)), tidy(e), Mistake(.complexNumber, "The root of a negative number is not real: $\\sqrt{-a}=i\\sqrt{a}$.", weight: 5)) }
            if value > 4 { report(.quotient(a, .two), tidy(e), Mistake(.rootOfProduct, "A square root is not a half: which number times itself gives \(a.inline)?", weight: 6)) }
            if let n = value.int, n > 3 {
                // \sqrt{50} = 25\sqrt{2}
                for k in 2...max(2, Int(Double(min(n, 10_000)).squareRoot())) where n % (k * k) == 0 && n > k * k {
                    let rest = Expr.sqrt(Expr(n / (k * k)))
                    report(.product([Expr(k * k), rest]), .product([Expr(k), rest]), Mistake(.rootOfProduct, "$\\sqrt{\(k * k)}$ comes out of the root as $\(k)$.", weight: 5))
                    report(.product([Expr(n / (k * k)), .sqrt(Expr(k))]), .product([Expr(k), rest]), Mistake(.rootOfProduct, "$\\sqrt{\(n)}=\\sqrt{\(k * k)}\\cdot\\sqrt{\(n / (k * k))}$: the square comes out, the rest stays.", weight: 4))
                }
            }
        }
        // \sqrt[3]{27} = 9
        if let value = a.rational, let k = index.int, k > 2, k < 9, let root = value.root(k), !root.magnitude.isOne {
            report(.quotient(a, index), Expr(root), Mistake(.rootOfProduct, "\(e.inline) is not \(a.inline) divided by \(index.inline): it is \(Expr(root).inline), because \(Expr.power(Expr(root), index).inline) is \(a.inline).", weight: 6))
        }
        // \sqrt[3]{x^{2}} = x^{\frac{3}{2}}
        if case .power(let x, let n) = a, let n = n.int, let k = index.int, n != k, n > 0 {
            let right = Expr.power(x, .quotient(Expr(n), Expr(k)))
            report(.power(x, .quotient(Expr(k), Expr(n))), right, Mistake(.fractionalExponent, "The index of the root goes below in the exponent: \(e.inline) is \(right.inline).", weight: 6))
        }
        // \sqrt{x^{3}} = x
        if case .power(let x, let n) = a, x.rational == nil, let n = n.int, let k = index.int, k > 1, n > k, n < 40, n % k != 0 {
            let out = Expr.raise(x, Expr(n / k)), rest = Expr.root(.raise(x, Expr(n % k)), index: index)
            report(out, nil, Mistake(.rootOfProduct, "\(a.inline) is $\(Expr.power(x, Expr(n - n % k)).latex)\\cdot \(Expr.raise(x, Expr(n % k)).latex)$, so \(rest.inline) stays.", weight: 6))
        }
        // \sqrt[3]{x^{4}} = x^{12}
        if case .power(let x, let n) = a, let n = n.int, let k = index.int, n > 0, k > 1 {
            report(.power(x, Expr(n * k)), n % k == 0 ? nil : .power(x, .quotient(Expr(n), Expr(k))), Mistake(.fractionalExponent, "A root divides the exponent by its index, it does not multiply: $\\sqrt[n]{a^{m}}=a^{\\frac{m}{n}}$.", weight: 6))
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
            if let (x, y) = algebra.complexParts(a) {
                let hint = "$|a+bi|=\\sqrt{a^{2}+b^{2}}$: the squares of \(x.inline) and \(y.inline) are added under the root."
                for wrong in [x + y, x - y, y - x, .sqrt(x * x - y * y), .sqrt(y * y - x * x), x * x + y * y] { report(wrong, .sqrt(x * x + y * y), Mistake(.absoluteValue, hint, weight: 6)) }
                return
            }
            if let value = tidy(a).rational, value.isNegative { report(Expr(value), Expr(-value), Mistake(.absoluteValue, "An absolute value is never negative.", weight: 6)) }
            if case .sum(let terms) = a {
                report(.sum(terms.map { term in .function(.abs, term.unsigned.1) }), nil, Mistake(.absoluteValue, "$|a+b|$ is not $|a|+|b|$. Work out the inside first.", weight: 5))
                report(.sum(terms.map { $0.unsigned.1 }), nil, Mistake(.absoluteValue, "An absolute value does not turn the minus inside into a plus. Work out the inside first.", weight: 4))
            }
        case .exp: power(.power(.e, a), .e, a, report)
        case .factorial:
            if let n = a.int, n > 2, n < 10 {
                let numbers = (1...n).reversed().map { Expr($0) }
                report(.sum(numbers), tidy(e), Mistake(.counting, "\(e.inline) is the product \(Expr.product(numbers).inline), not the sum.", weight: 6))
            }
            if case .product(let factors) = a, let c = factors.first { report(.multiply([c, .function(.factorial, .times(Array(factors.dropFirst())))]), nil, Mistake(.counting, "\(e.inline) is the factorial of all of \(a.inline).", weight: 4)) }
            if case .sum(let terms) = a { report(.sum(terms.map { .function(.factorial, $0) }), nil, Mistake(.counting, "A factorial of a sum is not the sum of the factorials.", weight: 4)) }
            if let n = a.int, n > 2, n < 20 { report(Expr(n * (n - 1)), tidy(e), Mistake(.counting, "\(e.inline) goes on down to $1$: \(Expr.product((1...min(n, 6)).reversed().map { Expr($0) }).inline)\(n > 6 ? " and so on" : "").", weight: 3)) }
            if a.isZero { report(.zero, .one, Mistake(.counting, "$0!=1$.", weight: 6)) }
        default: break
        }
        guard name.isTrigonometric || name.isInverseTrigonometric || [.sinh, .cosh, .tanh].contains(name) else { return }
        if name == .sin || name == .cos, u.terms.count == 2 { turned(e, name, u, report) }
        if case .sum(let terms) = u, terms.count > 1 {
            slippedOut(terms, .functionOfSum, report) { "All of \(u.inline) belongs to $\\\(name.rawValue)$, so $\($0)$ has to stay inside the brackets." } _: { .function(name, $0) }
            let (p, q) = (terms[0], Expr.total(Array(terms.dropFirst()))), minus = q.unsigned.isNegative
            func f(_ name: MathFunction, _ e: Expr) -> Expr { .function(name, e) }
            // Nobody adds the 0 that \sin\pi is.
            guard ![p, q].contains(where: { $0.variables.isEmpty && Compare.values(f(name, $0), .zero) == .equal }) else { return }
            let rules: [MathFunction: String] = [.sin: "\\sin(a+b)=\\sin a\\cos b+\\cos a\\sin b", .cos: "\\cos(a+b)=\\cos a\\cos b-\\sin a\\sin b", .tan: "\\tan(a+b)=\\frac{\\tan a+\\tan b}{1-\\tan a\\tan b}"]
            let hint = "$\\\(name.rawValue)$ is a function, not a factor, so it does not spread over a sum." + (rules[name].map { " $\($0)$." } ?? "")
            let size = q.unsigned.1, sign: (Expr) -> Expr = { minus ? $0.negated : $0 }
            let opened = name == .sin ? f(.sin, p) * f(.cos, size) + sign(f(.cos, p) * f(.sin, size)) : name == .cos ? f(.cos, p) * f(.cos, size) + sign(f(.sin, p) * f(.sin, size)).negated : name == .tan ? .quotient(f(.tan, p) + sign(f(.tan, size)), .one - sign(f(.tan, p) * f(.tan, size))) : nil
            report(minus ? f(name, p) - f(name, size) : f(name, p) + f(name, q), opened, Mistake(.functionOfSum, hint, weight: 7))
            if name == .sin {
                let right = opened, rule = "$\\sin(a\\pm b)=\\sin a\\cos b\\pm\\cos a\\sin b$"
                report(f(.sin, p) * f(.cos, size) + sign(f(.cos, p) * f(.sin, size)).negated, right, Mistake(.trigIdentity, "Check the sign: \(rule).", weight: 6))
                for isMinus in [minus, !minus] {
                    let (a, b) = (f(.sin, p) * f(.sin, size), f(.cos, p) * f(.cos, size))
                    for wrong in [isMinus ? a - b : a + b, isMinus ? b - a : b + a] { report(wrong, right, Mistake(.trigIdentity, rule + ".", weight: 5)) }
                }
            }
            if name == .tan, let right = opened, let rule = rules[.tan] {
                let (a, b) = (f(.tan, p), sign(f(.tan, size)))
                for wrong in [Expr.quotient(a + b, .one + a * b), .quotient(a - b, .one + a * b), .quotient(a - b, .one - a * b)] { report(wrong, right, Mistake(.trigIdentity, "Check the signs: $\(rule)$.", weight: 6)) }
                report(.quotient(.one - a * b, a + b), right, Mistake(.trigIdentity, "The fraction is upside down: $\(rule)$.", weight: 6))
            }
            if name == .cos {
                let right = opened, rule = "$\\cos(a\\pm b)=\\cos a\\cos b\\mp\\sin a\\sin b$"
                report(f(.cos, p) * f(.cos, size) + sign(f(.sin, p) * f(.sin, size)), right, Mistake(.trigIdentity, "Check the sign: \(rule).", weight: 6))
                for isMinus in [minus, !minus] {
                    let (a, b) = (f(.sin, p) * f(.cos, size), f(.cos, p) * f(.sin, size))
                    for wrong in [isMinus ? a - b : a + b, isMinus ? b - a : b + a] { report(wrong, right, Mistake(.trigIdentity, rule + ".", weight: 5)) }
                }
            }
        }
        // \sin\frac{x}{2} = \frac{\sin x}{2}
        if case .quotient(let p, let q) = u, q.rational != nil, !p.variables.isEmpty {
            report(.quotient(.function(name, p), q), nil, Mistake(.functionIsNotFactor, "The division by \(q.inline) belongs to what is inside \(e.inline), so it cannot be done outside.", weight: 5))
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
                    // The three ways to write \cos 2x, each with what gets mixed up in it
                    let sine = f(.sin, 2), cosine = f(.cos, 2), two = Expr.two
                    let ways: [(Expr, [Expr])] = [(cosine - sine, [cosine + sine, sine - cosine, .product([two, f(.cos), f(.sin)])]),
                                                  (.one - two * sine, [two * sine - .one, .one + two * sine, .one - sine]), (two * cosine - .one, [.one - two * cosine, two * cosine + .one, cosine - .one])]
                    for (way, all) in ways { for wrong in all { report(wrong, way, Mistake(.trigIdentity, "Check the identity: $\(rule)$.", weight: 5)) } }
                }
                if name == .tan { report(.quotient(.multiply([2, f(.tan)]), .one + f(.tan, 2)), right, Mistake(.trigIdentity, "Check the sign: $\(rule)$.", weight: 5)) }
            }
            report(.multiply([c, f(name)]), right, Mistake(.functionIsNotFactor, "The \(c.inline) is inside \(e.inline) and cannot come out in front." + (rule.isEmpty ? "" : " $\(rule)$."), weight: 6))
        }
        if u.unsigned.isNegative {
            let plain = Expr.function(name, u.unsigned.1), isEven = name == .cos || name == .sec || name == .cosh
            report(isEven ? plain.negated : plain, isEven ? plain : plain.negated, Mistake(.trigIdentity, isEven ? "$\\\(name.rawValue)(-x)=\\\(name.rawValue) x$: the minus disappears." : "$\\\(name.rawValue)(-x)=-\\\(name.rawValue) x$: the minus comes out in front.", weight: 6))
        }
        if name == .tan {
            let (sine, cosine) = (Expr.function(.sin, u), Expr.function(.cos, u))
            report(.quotient(cosine, sine), .quotient(sine, cosine), Mistake(.trigIdentity, "The sine stands above: $\\tan x=\\frac{\\sin x}{\\cos x}$.", weight: 1))
        }
        if name == .cot { report(.quotient(.function(.sin, u), .function(.cos, u)), .quotient(.function(.cos, u), .function(.sin, u)), Mistake(.trigIdentity, "The cosine stands above: $\\cot x=\\frac{\\cos x}{\\sin x}$.", weight: 7)) }
        // \csc x = \sin x
        let reciprocals: [MathFunction: (MathFunction, MathFunction?)] = [.sec: (.cos, .sin), .csc: (.sin, .cos), .cot: (.tan, nil)]
        if let (below, other) = reciprocals[name] {
            let right = Expr.quotient(.one, .function(below, u)), mistake = Mistake(.trigIdentity, "$\\\(name.rawValue) x=\\frac{1}{\\\(below.rawValue) x}$.", weight: 6)
            report(.function(below, u), right, mistake)
            if let other { report(.quotient(.one, .function(other, u)), right, mistake) }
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
        if let number = u.fractionValue, !number.isZero {
            report(.function(name, .degrees(u)), .function(name, .degrees(u)), Mistake(.degreesOrRadians, "Without a degree sign the angle \(u.inline) is in radians. Write \(Expr.degrees(u).inline) if you mean degrees.", weight: 5, isNotation: true))
        }
        if case .degrees(let inner) = u { report(.function(name, inner), value, Mistake(.degreesOrRadians, "\(u.inline) is an angle in degrees. This result belongs to \(inner.inline) radians.", weight: 5)) }
    }

    /// `\sin(\pi-x) = -\sin x`: a turn by a multiple of a right angle leaves one sine or cosine.
    private func turned(_ e: Expr, _ name: MathFunction, _ u: Expr, _ report: Report) {
        guard let i = u.terms.firstIndex(where: { $0.variables.isEmpty }), let angle = algebra.form(.quotient(u.terms[i], .quotient(.constant(.pi), .two)))?.constant, angle.isInteger, !angle.isZero else { return }
        let x = u.terms[1 - i].unsigned.1
        guard !x.variables.isEmpty else { return }
        let all = [MathFunction.sin, .cos].flatMap { [Expr.function($0, x), .negative(.function($0, x))] }
        guard let right = all.first(where: { Compare.values(e, $0).isEqual }) else { return }
        for wrong in all where wrong != right { report(wrong, right, Mistake(.trigIdentity, "Check with the unit circle: $\(Printer.join(e.latex, "=" + right.latex))$.", weight: 8)) }
    }

    /// `\ln x^{3} = \frac{1}{3}\ln x`
    private static func front(_ log: Expr, _ n: Expr) -> String { "The exponent \(n.inline) in \(log.inline) comes to the front as it stands, not as \(Expr.quotient(.one, n).inline)." }

    private func logarithm(_ e: Expr, _ base: Expr, _ a: Expr, _ report: Report) {
        func log(_ u: Expr) -> Expr { if case .function(let name, _) = e { return .function(name, u) } else { return .log(base: base, u) } }
        if case .sum(let terms) = a, terms.count > 1 {
            let (p, q) = (terms[0], Expr.total(Array(terms.dropFirst())))
            let hint = "The logarithm of a sum cannot be split. Only a product can: $\\ln(ab)=\\ln a+\\ln b$."
            report(q.unsigned.isNegative ? log(p) - log(q.unsigned.1) : log(p) + log(q), nil, Mistake(.logOfSum, hint, weight: 7))
            report(q.unsigned.isNegative ? .quotient(log(p), log(q.unsigned.1)) : .product([log(p), log(q)]), nil, Mistake(.logOfSum, hint, weight: 5))
            // \ln(e^{x}+1) = x+1
            for (i, term) in terms.enumerated() {
                guard case .power(let x, let n) = term.unsigned.1, x == base else { continue }
                report(.sum(terms.indices.map { $0 != i ? terms[$0] : term.unsigned.isNegative ? n.negated : n }), nil, Mistake(.logCancel, "The logarithm only undoes a power that stands alone: \(log(term.unsigned.1).inline) is \(n.inline), but here there is a sum inside.", weight: 6))
            }
            // As an equation, \ln(x+1) = x and \ln(x+1) = \ln x+1 have solutions.
            for i in terms.indices { report(.sum(terms.indices.map { $0 != i ? terms[$0] : terms[i].unsigned.isNegative ? .negative(log(terms[i].unsigned.1)) : log(terms[i]) }), nil, Mistake(.logOfSum, hint, weight: 2)) }
        }
        if case .product(let factors) = a, factors.count > 1 {
            let (p, q) = (factors[0], Expr.times(Array(factors.dropFirst()))), right = log(p) + log(q)
            report(.product([log(p), log(q)]), right, Mistake(.logOfProduct, "The logarithm of a product is a sum: $\\ln(ab)=\\ln a+\\ln b$.", weight: 7))
            report(.product([p, log(q)]), right, Mistake(.logOfProduct, "A factor inside does not come out in front: $\\ln(ab)=\\ln a+\\ln b$.", weight: 6))
            // \ln(x^{2}y) = 2\ln(xy)
            for (i, factor) in factors.enumerated() {
                guard case .power(let x, let n) = factor, !n.isOne else { continue }
                let others = Expr.times(without(factor, in: factors)), whole = Expr.times(factors.indices.map { $0 == i ? x : factors[$0] })
                report(log(others) + .multiply([.quotient(.one, n), log(x)]), log(others) + .multiply([n, log(x)]), Mistake(.logOfPower, Self.front(log(factor), n), weight: 6))
                report(.multiply([n, log(whole)]), .multiply([n, log(x)]) + log(others), Mistake(.logOfPower, "The exponent \(n.inline) only belongs to \(x.inline), not to \(others.inline). Split the product first: $\\ln(ab)=\\ln a+\\ln b$.", weight: 7))
            }
            report(log(p) - log(q), right, Mistake(.logOfProduct, "The logarithm of a product is a sum: $\\ln(ab)=\\ln a+\\ln b$.", weight: 5))
            // -\log(2.5\cdot 10^{-4}) = \log 2.5+4
            report(log(q) - log(p), right, Mistake(.logOfProduct, "The logarithm of a product is a sum: $\\ln(ab)=\\ln a+\\ln b$. A minus sign in front of it belongs to both parts.", weight: 7))
        }
        if case .quotient(let p, let q) = a {
            let right = log(p) - log(q), hint = "The logarithm of a quotient is a difference: $\\ln\\frac{a}{b}=\\ln a-\\ln b$."
            // \ln\frac{a^{2}}{b} = 2\ln\frac{a}{b}
            if case .power(let x, let n) = p, x != base { report(.multiply([n, log(.quotient(x, q))]), .multiply([n, log(x)]) - log(q), Mistake(.logOfPower, "The exponent \(n.inline) only belongs to \(x.inline), not to \(q.inline). Split the quotient first: $\\ln\\frac{a}{b}=\\ln a-\\ln b$.", weight: 7)) }
            if case .power(let x, let n) = q, x != base, !p.isOne { report(.multiply([n, log(.quotient(p, x))]), log(p) - .multiply([n, log(x)]), Mistake(.logOfPower, "The exponent \(n.inline) only belongs to \(x.inline), not to \(p.inline). Split the quotient first: $\\ln\\frac{a}{b}=\\ln a-\\ln b$.", weight: 7)) }
            if case .power(let x, let n) = q { report(log(p) - .multiply([.quotient(.one, n), log(x)]), log(p) - .multiply([n, log(x)]), Mistake(.logOfPower, Self.front(log(q), n), weight: 6)) }
            report(.quotient(log(p), log(q)), right, Mistake(.logQuotient, hint, weight: 7))
            if p.isOne {
                report(.quotient(.one, log(q)), right, Mistake(.logQuotient, hint + " Here $\(log(.one).latex)=0$.", weight: 6))
                // \log_{a}\frac{1}{a^{2}} = 2
                report(log(q), { if case .power(base, let n) = q { return n.negated } else { return log(q).negated } }(), Mistake(.logQuotient, "\(a.inline) is one over \(q.inline), so its logarithm has a minus: $\\ln\\frac{1}{a}=-\\ln a$.", weight: 6))
            }
            report(log(p) + log(q), right, Mistake(.logQuotient, hint, weight: 5))
            report(log(q) - log(p), right, Mistake(.logQuotient, hint + " The denominator is subtracted.", weight: 5))
            report(.quotient(log(p), q), right, Mistake(.logQuotient, hint, weight: 5))
        }
        // \ln\sqrt{y} = 2\ln y
        if case .root(let x, let n) = a, n.int != nil {
            let k = Expr.quotient(.one, n)
            report(.root(log(x), index: n), .multiply([k, log(x)]), Mistake(.logOfPower, "The root belongs to \(x.inline), not to the logarithm: \(e.inline) is \(log(.power(x, k)).inline).", weight: 6))
            report(.multiply([n, log(x)]), .multiply([k, log(x)]), Mistake(.logOfPower, "\(a.inline) is \(Expr.power(x, k).inline), so \(k.inline) comes to the front, not \(n.inline).", weight: 7))
        }
        if case .power(let x, let n) = a {
            let right = Expr.multiply([n, log(x)]), hint = "An exponent inside a logarithm comes to the front: $\\ln a^{n}=n\\ln a$."
            report(.power(log(x), n), right, Mistake(.logOfPower, hint, weight: 6))
            if !n.isOne { report(.multiply([.quotient(.one, n), log(x)]), right, Mistake(.logOfPower, Self.front(e, n), weight: 6)) }
            report(.multiply([n, x]), right, Mistake(.logCancel, hint, weight: 4))
            if x == base { for wrong in [a, .multiply([n, x])] { report(wrong, n, Mistake(.logCancel, "$\(log(.power(base, .variable(x.name == "n" ? "k" : "n"))).latex)=\(x.name == "n" ? "k" : "n")$: logarithm and power undo each other.", weight: 5)) } }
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
            // \log_{2}10 = \ln 10-\ln 2
            for name in base == 10 ? [MathFunction.ln] : [.ln, .log] { report(.function(name, a) - .function(name, base), .quotient(.function(name, a), .function(name, base)), Mistake(.logBase, "Changing the base gives a quotient of two logarithms: $\\log_{b}a=\\frac{\\ln a}{\\ln b}$. That is not $\\ln\\frac{a}{b}$.", weight: 6)) }
            if base == 10 { report(.function(.ln, a), nil, Mistake(.logBase, "$\\log$ has base $10$ and $\\ln$ has base $e$.", weight: 2)) }
        }
    }
}

extension Expr {
    fileprivate var isPowerOfLetter: Bool { if case .power(let a, let n) = self { return a.name != nil && n.rational?.isNegative == false } else { return false } }
}
