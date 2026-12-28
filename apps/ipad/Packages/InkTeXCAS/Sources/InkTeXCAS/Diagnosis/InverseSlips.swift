import Foundation

/// Slips in undoing powers, roots, logarithms and other functions on a whole side.
extension EquationDiagnosis {
    /// `\ln 4-x = 1` for `4e^{-x} = 1`
    private func openLogarithm(_ left: Expr, _ right: Expr, _ report: Report) {
        guard case .product(let all) = left, all.count == 2, let front = all[0].rational, front > .zero, case .power(let base, let n) = all[1], base.rational.map({ $0 > .zero }) ?? (base == .e), !n.variables.isEmpty else { return }
        for name in [MathFunction.ln, .log] where name == .ln || base != .e {
            func log(_ e: Expr) -> Expr { .function(name, e) }
            let whole = log(all[0]) + (base == .e ? n : .multiply([n, tidy(log(base))]))
            report(whole, right, (whole, tidy(log(right))), Mistake(.oneSided, "Take the logarithm of both sides, also of \(right.inline).", weight: 7))
        }
    }

    func inverses(_ left: Expr, _ right: Expr, _ report: Report) {
        products(left, right, report)
        openLogarithm(left, right, report)
        switch left {
        case .power(let x, let n) where n.int ?? 0 > 1 && !x.variables.isEmpty:
            let root = Expr.root(right, index: n), correct = (x, (n.int ?? 1) % 2 == 0 && !right.isZero ? Expr.multiply([.plusMinus, root]) : root), isSquare = n.int == 2
            let hint = isSquare ? "Take the square root of both sides to undo the square" : "Take the root of both sides to undo the power"
            report(x, .quotient(right, n), correct, Mistake(.wrongInverse, hint + ". Do not divide by \(n.inline).", weight: 7))
            report(x, .power(right, n), correct, Mistake(.wrongInverse, hint + ". Do not raise it again.", weight: 5))
            report(x, right, correct, Mistake(.oneSided, hint + ": the right side needs a root as well.", weight: 6))
            if case .sum(let terms) = right, terms.count == 2 {
                for sign in [Expr.one, .minusOne] { report(x, .multiply([sign, Self.termwise(terms) { .root($0, index: n) }]), correct, Mistake(.rootOfSum, "The root of a sum is not the sum of the roots.", weight: 7)) }
            }
        case .power(let x, let n) where n.rational?.isNegative == true && !x.variables.isEmpty && !right.isZero:
            let upper = Expr.raise(x, n.negated), correct = (upper, Expr.quotient(.one, right))
            for wrong in [right.negated, right] { report(upper, wrong, correct, Mistake(.negativeExponent, "A negative exponent means one over: \(left.inline) is \(Expr.quotient(.one, upper).inline). So the other side turns over as well.", weight: 7)) }
        case .product(let all) where all.count == 2 && all[0].rational != nil:
            // 4x^{2} = 100 \to 2x = 100
            guard case .power(let x, let n) = all[1], n.int == 2, !x.variables.isEmpty else { break }
            guard let front = all[0].rational?.root(2) else {
                report(.multiply([all[0], x]), .sqrt(right), (x, .multiply([.plusMinus, .sqrt(.divide(right, all[0]))])), Mistake(.rootOfProduct, "Divide by \(all[0].inline) first, then take the root. Or take the root of \(all[0].inline) as well.", weight: 7))
                break
            }
            let whole = tidy(.multiply([Expr(front), x])), correct = (whole, Expr.multiply([.plusMinus, .sqrt(right)]))
            report(whole, right, correct, Mistake(.oneSided, "Take the square root of both sides: the right side needs a root as well.", weight: 7))
            report(.multiply([all[0], x]), .sqrt(right), correct, Mistake(.rootOfProduct, "The root belongs to all of \(left.inline): \(Expr.sqrt(left).inline) is \(whole.inline).", weight: 7))
        case .product(let all) where all.contains(where: { if case .root(let u, _) = $0 { return !u.variables.isEmpty } else { return false } }):
            // T = 2\pi\sqrt{x} \to T^{2} = 4\pi x
            guard let k = all.firstIndex(where: { if case .root(let u, _) = $0 { return !u.variables.isEmpty } else { return false } }), case .root(_, let n) = all[k], n.int == 2 else { break }
            let whole = Expr.power(left, 2), correct = (tidy(whole), Expr.power(right, 2))
            for i in all.indices where i != k && all.count > 2 && !all[i].isOne {
                report(tidy(.divide(whole, all[i])), correct.1, correct, Mistake(.powerOfProduct, "Square every factor, also \(all[i].inline): \(whole.inline) is \(correct.0.inline).", weight: 7))
            }
        case .root(let x, let n):
            let correct = (x, Expr.power(right, n))
            report(x, right, correct, Mistake(.oneSided, n.int == 2 ? "Square both sides to remove the root, also the right one." : "Raise both sides to the power \(n.inline) to remove the root.", weight: 7))
            report(x, .multiply([n, right]), correct, Mistake(.wrongInverse, "Undo the root by raising to the power \(n.inline), not by multiplying.", weight: 6))
            report(x, .root(right, index: n), correct, Mistake(.wrongInverse, "Undo the root by raising to the power \(n.inline), not by taking another root.", weight: 5))
            guard n.int == 2 else { break }
            // The root of the other side is gone, and its inside squared.
            if case .root(let y, n) = right { report(x, .power(y, n), (x, y), Mistake(.wrongInverse, "Squaring removes a root: $(\(right.latex))^{2}$ is just \(y.inline).", weight: 7))
                if x.terms.count > 1 || y.terms.count > 1 { report(Self.termwise(x.terms) { .power($0, n) }, Self.termwise(y.terms) { .power($0, n) }, (x, y), Mistake(.wrongInverse, "Squaring removes the roots and nothing else: what stands below them stays as it is.", weight: 7)) }
            }
            // Squared under the root, term by term
            if case .sum(let terms) = x {
                let hint = "Squaring removes the root and nothing else: $(\(left.latex))^{2}$ is just \(x.inline)."
                for i in terms.indices { report(.sum(terms.indices.map { $0 == i ? .power(terms[$0], n) : terms[$0] }), .power(right, n), correct, Mistake(.wrongInverse, hint, weight: 7)) }
                report(Self.termwise(terms) { .power($0, n) }, .power(right, n), correct, Mistake(.wrongInverse, hint, weight: 7))
            }
            guard case .sum(let terms) = right else { break }
            let hint = "Squaring the right side gives a middle term: \(Expr.power(right, 2).inline) is \(tidy(.power(right, 2)).inline)."
            report(x, .sum(terms.map { .power($0, 2) }), correct, Mistake(.powerOfSum, hint, weight: 7))
            report(x, Self.termwise(terms) { .power($0, 2) }, correct, Mistake(.powerOfSum, hint, weight: 7))
        case .power(let base, let n) where base.variables.isEmpty && !n.variables.isEmpty:
            for (wrong, mistake) in Isolation.exponent(base, n, right, algebra.neat) { report(n, wrong, (n, Isolation.logarithm(base, right)), mistake) }
            exponentials(base, n, right, report)
            guard base != .e else { break }
            // 3^{x} = 20 \to x\ln 3 = 20
            let log = Expr.function(.ln, base), whole = (Expr.multiply([n, log]), Expr.function(.ln, right))
            report(whole.0, right, whole, Mistake(.oneSided, "Take the logarithm of both sides, also of \(right.inline).", weight: 7))
            report(n + log, whole.1, whole, Mistake(.logOfPower, "The exponent becomes a factor in front of the logarithm: \(Expr.function(.ln, left).inline) is \(whole.0.inline).", weight: 7))
        case .function(let name, let x) where name == .ln || name == .log:
            for (wrong, mistake) in Isolation.logarithm(name == .ln ? .e : 10, x, right) { report(x, wrong, (x, .power(name == .ln ? .e : 10, right)), mistake) }
        case .log(let base, let x) where !x.variables.isEmpty:
            for (wrong, mistake) in Isolation.logarithm(base, x, right) { report(x, wrong, (x, .power(base, right)), mistake) }
        case .function(.abs, let x):
            report(x, right.negated, nil, Mistake(.absoluteValue, "Without the bars there are two cases: \(Self.equation(x, right)) and \(Self.equation(x, right.negated)).", weight: 2))
        case .function(let name, let x) where name.isTrigonometric:
            guard let undo = Isolation.inverse[name] else { break }
            for (wrong, mistake) in Isolation.angle(name, x, right) { report(x, wrong, (x, .function(undo, right)), mistake) }
        case .sum(let terms): sums(left, terms, right, report)
        default: break
        }
    }

    /// The logarithm of `b^{n} = \frac{p}{q}` with a sign that got lost: `n = \ln\frac{q}{p}`, `-n = \ln p-\ln q`
    private func exponentials(_ base: Expr, _ n: Expr, _ right: Expr, _ report: Report) {
        let log = { (e: Expr) in Isolation.logarithm(base, e) }
        var values = [log(right)], turned = right.rational.flatMap { $0.isInteger ? nil : $0.inverse }.map { Expr($0) }
        if case .quotient(let p, let q) = right {
            values.append(log(p) - log(q))
            turned = turned ?? .quotient(q, p)
        }
        if let turned { report(n, log(turned), (n, values[0]), Mistake(.logQuotient, "Turning \(right.inline) over changes the sign of its logarithm: $\(values[0].latex)=-\(log(turned).latex)$.", weight: 7)) }
        if n.unsigned.isNegative { for value in values { report(n.unsigned.1, value, (n, value), Self.signOfExponent(n)) } }
    }

    /// `\ln\frac{N}{N_{0}} = \lambda t` for `\frac{N}{N_{0}} = e^{-\lambda t}`
    private static func signOfExponent(_ n: Expr) -> Mistake { Mistake(.wrongSign, "The exponent is \(n.inline). It keeps its sign when you take the logarithm.", weight: 7) }

    /// `x(x+2) = e^{8}` for `\ln x+\ln(x+2) = \ln 8`
    static func undone(_ base: Expr, _ logarithm: Expr, _ inside: Expr) -> Mistake {
        Mistake(.logCancel, "$\(Expr.power(base, logarithm).latex)$ is just \(inside.inline): power and logarithm undo each other.", weight: 7)
    }

    static let oneLogarithm = Mistake(.oneSided, "The logarithm is gone on one side only. Remove it on both sides.", weight: 7)

    /// The same done to every term instead of the whole; a minus stays in front.
    static func termwise(_ terms: [Expr], _ change: (Expr) -> Expr) -> Expr {
        .sum(terms.map { $0.unsigned.isNegative ? .negative(change($0.unsigned.1)) : change($0) })
    }

    /// A root, power or exponential undone in every term of a sum.
    private func sums(_ left: Expr, _ terms: [Expr], _ right: Expr, _ report: Report) {
        // \sqrt{x}+1 = 3 squared term by term
        for term in terms {
            guard case .root(_, let n) = term.unsigned.1 else { continue }
            // \sqrt{3x+4}-x = 0 \to 3x+4-x^{2} = 0 is right.
            let square = Expr.sum(terms.map { .power($0, n) })
            // x+3 = 49 for \sqrt{x}+3 = 7
            let rootsOnly = Expr.sum(terms.map { if case .root = $0.unsigned.1 { return .power($0, n) } else { return $0 } })
            for wrong in terms.count == 2 && right.isZero ? [square] : [square, Self.termwise(terms) { .power($0, n) }, rootsOnly] {
                report(wrong, .power(right, n), nil, Mistake(.powerOfSum, "Squaring a sum gives a middle term. Get the root alone on one side first, then square.", weight: 7))
            }
        }
        // x^{2}+9 = 25 with roots of every term
        let powers = terms.compactMap { term -> Expr? in if case .power(let x, let n) = term.unsigned.1, n.int ?? 0 > 1, !x.variables.isEmpty { return n } else { return nil } }
        if let n = powers.first {
            let roots = Expr.sum(terms.map { term in
                if case .power(let x, n) = term.unsigned.1 { return term.unsigned.isNegative ? .negative(x) : x }
                return term.unsigned.isNegative ? .negative(.root(term.unsigned.1, index: n)) : .root(term, index: n)
            })
            report(roots, .root(right, index: n), nil, Mistake(.rootOfSum, "Take the root of the whole side, not of each term. Isolate \(terms[0].unsigned.1.inline) first.", weight: 7))
        }
        // 1+x = e^{3} for 1+\ln x = 3
        if let k = terms.firstIndex(where: { logs($0)?.parts.first?.factor == .one }), let (base, parts, _) = logs(terms[k]), !parts[0].inside.variables.isEmpty, terms.indices.allSatisfy({ $0 == k || terms[$0].variables.isEmpty && !terms[$0].hasLogarithm }) {
            let bare = terms[k].unsigned.isNegative ? Expr.negative(parts[0].inside) : parts[0].inside
            for change in [{ $0 }, { Expr.power(base, $0) }] as [(Expr) -> Expr] {
                report(.sum(terms.indices.map { $0 == k ? bare : change(terms[$0]) }), .power(base, right), nil, Mistake(.wrongInverse, "Get \(terms[k].unsigned.1.inline) alone on one side first, then undo the logarithm.", weight: 7))
            }
        }
        // e^{x}+1 = 5 with logarithms of every term
        let exponentials = terms.compactMap { term in term.unsigned.1.factors.first { if case .power(_, let n) = $0 { return !n.variables.isEmpty } else { return false } } }
        guard let last = exponentials.last else { return }
        let way = exponentials.count > 1 ? unit(of: exponentials).map { " Write $u=\($0.latex)$ first." } ?? "" : " Get \(last.inline) alone on one side first."
        report(Self.termwise(terms) { .function(.ln, $0) }, .function(.ln, right), nil, Mistake(.logOfSum, "The logarithm of a sum is not the sum of the logarithms.\(way)", weight: 7))
        // 2x-5x+6 = 0 for e^{2x}-5e^{x}+6 = 0
        if exponentials.count > 1 {
            let bare = Expr.sum(terms.map { term in term.map { node in if case .power(let base, let n) = node, exponentials.contains(node) { return base == .e ? n : .multiply([n, .function(.ln, base)]) } else { return node } } })
            for value in [right, .function(.ln, right)] { report(bare, value, nil, Mistake(.logOfSum, "The logarithm of a sum is not the sum of the logarithms.\(way)", weight: 7)) }
        }
        // 3x-2 = \ln 4 for 3e^{x}-2 = 4
        guard exponentials.count == 1, case .power(let base, let n) = last else { return }
        let bare = Expr.sum(terms.map { term in term.map { $0 == last ? base == .e ? n : .multiply([n, .function(.ln, base)]) : $0 } })
        report(bare, .function(.ln, right), nil, Mistake(.logOfSum, "The logarithm belongs to the whole side, not only to \(last.inline).\(way)", weight: 7))
    }

    /// `e^{x}` for `e^{2x}` and `e^{x}`, `2^{x}` for `4^{x}` and `2^{x}`: the one that all the others are whole powers of.
    private func unit(of all: [Expr]) -> Expr? {
        func ratio(_ a: Expr, _ b: Expr) -> Double? {
            guard case .power(let p, let n) = a, case .power(let q, let m) = b, p.variables.isEmpty, q.variables.isEmpty, let k = algebra.form(.quotient(n, m))?.constant else { return nil }
            return k.double * log(p.number()) / log(q.number())
        }
        let units = all.filter { one in all.allSatisfy { other in ratio(other, one).map { abs($0 - $0.rounded()) < 1e-9 } ?? false } }
        return units.first { if case .power(_, let n) = $0 { return !n.unsigned.isNegative } else { return false } } ?? units.first
    }

    /// `N = N_{0}e^{-\lambda t}` as `\ln N = \ln N_{0}-\lambda t`
    private func products(_ left: Expr, _ right: Expr, _ report: Report) {
        guard case .product(let all) = left, let k = all.firstIndex(where: { if case .power(_, let n) = $0 { return !n.variables.isEmpty } else { return false } }), case .power(let base, let n) = all[k] else { return }
        let front = Expr.times(all.enumerated().filter { $0.offset != k }.map(\.element)), known = [front, base, right].filter { !$0.unsigned.isNegative }
        guard known.count == 3 else { return }
        for (name, sign) in [(MathFunction.ln, "\\ln"), (.log, "\\log")] {
            func log(_ e: Expr) -> Expr { name == .ln && e == .e ? .one : .function(name, e) }
            let power = Expr.multiply([n, log(base)]), correct = (log(front) + power, log(right)), rule = "The logarithm of a product is a sum: $\(sign)(ab)=\(sign) a+\(sign) b$."
            report(.multiply([log(front), power]), log(right), correct, Mistake(.logOfProduct, rule, weight: 7))
            report(log(front) - power, log(right), correct, Self.signOfExponent(n))
            report(power.negated, log(.quotient(right, front)), (power, log(.quotient(right, front))), Self.signOfExponent(n))
            report(front + power, log(right), correct, Mistake(.logOfProduct, rule + " So \(front.inline) needs its logarithm as well.", weight: 7))
            report(.multiply([front, power]), log(right), correct, Mistake(.logOfProduct, rule, weight: 7))
            report(power, log(right), correct, Mistake(.logOfProduct, rule + " The part with \(front.inline) is missing.", weight: 7))
            report(.multiply([n, log(.multiply([front, base]))]), log(right), correct, Mistake(.logOfPower, "The exponent \(n.inline) belongs to \(base.inline) only, not to \(front.inline). Take the sum of the logarithms first.", weight: 7))
        }
    }

    // MARK: Several logarithms

    /// A side made of logarithms with one base: `2\log_{3}x-\log_{3}(x+1)+4`.
    private func logs(_ side: Expr) -> (base: Expr, parts: [(factor: Expr, isNegative: Bool, inside: Expr)], rest: [Expr])? {
        var base: Expr?, parts: [(factor: Expr, isNegative: Bool, inside: Expr)] = [], rest: [Expr] = []
        for term in side.terms where !term.isZero {
            let (isNegative, size) = term.unsigned
            var factors = size.factors
            func inside(_ e: Expr) -> (Expr, Expr)? {
                switch e {
                case .function(.ln, let u): return (.e, u)
                case .function(.log, let u): return (10, u)
                case .log(let b, let u): return (b, u)
                default: return nil
                }
            }
            guard let i = factors.firstIndex(where: { inside($0) != nil }), let (b, u) = inside(factors[i]) else {
                guard term.variables.isEmpty else { return nil }
                rest.append(term)
                continue
            }
            factors.remove(at: i)
            guard base == nil || base == b, factors.allSatisfy(\.variables.isEmpty) else { return nil }
            base = b
            parts.append((.times(factors), isNegative, u))
        }
        return base.map { ($0, parts, rest) }
    }

    /// `(x-1)(x+1) = 8` for `\ln(x-1)+\ln(x+1) = \ln 8`
    func withoutLogarithms(_ left: Expr, _ right: Expr) -> (Expr, Expr)? {
        guard left.hasLogarithm || right.hasLogarithm, let base = logs(left)?.base ?? logs(right)?.base else { return nil }
        func inside(_ side: Expr) -> Expr? {
            guard !side.variables.isEmpty || side.hasLogarithm else { return .raise(base, side) }
            guard let found = logs(side), found.base == base else { return nil }
            func product(_ isBelow: Bool) -> Expr { .multiply(found.parts.filter { $0.isNegative == isBelow }.map { .raise($0.inside, $0.factor) } + (isBelow || found.rest.isEmpty ? [] : [.raise(base, .total(found.rest))])) }
            return .divide(product(false), product(true))
        }
        guard let l = inside(left), let r = inside(right) else { return nil }
        return (l, r)
    }

    /// `\ln x+\ln(x+1) = \ln 6` without its logarithms.
    func logarithms(_ left: Expr, _ right: Expr, _ report: Report) {
        guard let l = logs(left), !l.parts.isEmpty, l.rest.isEmpty, left.terms.count + right.terms.count > 2 || l.parts[0].factor != .one, !(right.terms.count == 1 && left.terms.count == 1 && l.parts[0].factor == .one) else { return }
        let r: (parts: [(factor: Expr, isNegative: Bool, inside: Expr)], rest: [Expr])
        if let found = logs(right) {
            guard found.base == l.base else { return }
            r = (found.parts, found.rest)
        } else if right.variables.isEmpty { r = ([], right.isZero ? [] : right.terms) } else { return }
        let base = l.base, constant = r.rest.isEmpty ? nil : Expr.total(r.rest)
        typealias Part = (factor: Expr, isNegative: Bool, inside: Expr)
        func product(_ parts: [Part], _ constant: Expr?) -> Expr {
            let all = parts.map { ($0.isNegative, Expr.raise($0.inside, $0.factor)) } + (constant.map { [(false, Expr.power(base, $0))] } ?? [])
            return .divide(.multiply(all.filter { !$0.0 }.map(\.1)), .multiply(all.filter(\.0).map(\.1)))
        }
        func sum(_ parts: [Part], _ constant: Expr?) -> Expr { .total(parts.map { $0.isNegative ? .negative(.raise($0.inside, $0.factor)) : .raise($0.inside, $0.factor) } + (constant.map { [.power(base, $0)] } ?? [])) }
        let whole = (product(l.parts, nil), product(r.parts, constant)), log = base == .e ? "\\ln" : "\\log"
        // 2\ln x = \ln(x+6) \to x^{2} = \ln(x+6)
        if !r.parts.isEmpty { for (a, b) in [(whole.0, right), (left, whole.1)] { report(a, b, whole, Self.oneLogarithm) } }
        if constant == nil, r.parts.count == 1 { report(whole.0, .power(base, whole.1), whole, Self.undone(base, right, whole.1)) }
        let adding = "Adding logarithms multiplies what is inside: $\(log) a+\(log) b=\(log)(ab)$.", subtracting = "Subtracting logarithms divides what is inside: $\(log) a-\(log) b=\(log)\\frac{a}{b}$."
        if left.terms.count == 2, l.parts.count == 2, l.parts[1].isNegative { report(.quotient(left.terms[0], left.terms[1].unsigned.1), right, whole, Mistake(.logQuotient, subtracting, weight: 7)) }
        if l.parts.count > 1 {
            let isDifference = l.parts.contains(where: \.isNegative), hint = isDifference ? subtracting : adding
            for other in [whole.1, constant].compactMap({ $0 }) {
                report(sum(l.parts, nil), other, whole, Mistake(.logOfSum, hint, weight: 7))
                if isDifference { report(.multiply(l.parts.map { .raise($0.inside, $0.factor) }), other, whole, Mistake(.logQuotient, subtracting, weight: 7)) }
            }
        }
        if r.parts.count > 1 || r.parts.count == 1 && constant != nil {
            let hint = r.parts.contains(where: \.isNegative) ? subtracting : adding
            report(whole.0, sum(r.parts, constant), whole, Mistake(.logOfSum, hint, weight: 7))
        }
        // The number on the other side is no logarithm yet.
        if let constant {
            let inside = tidy(.power(base, constant)), written = base == .e ? "\\ln \(Expr.power(base, constant).latex)" : base == .number(10) ? "\\log \(inside.latex)" : "\\log_{\(base.latex)} \(inside.latex)"
            let hint = "\(constant.inline) is not inside a logarithm. Write it as $\(written)$ first."
            for wrong in [Expr.multiply([base, constant]), .power(constant, base)] where r.parts.isEmpty {
                report(whole.0, wrong, whole, Mistake(.logBase, "\(constant.inline) is the logarithm, so the other side becomes \(Expr.power(base, constant).inline).", weight: 7))
            }
            report(whole.0, r.parts.isEmpty ? constant : .multiply([product(r.parts, nil), constant]), whole, Mistake(.logBase, hint, weight: 7))
            if !r.parts.isEmpty { report(whole.0, product(r.parts, nil) + constant, whole, Mistake(.logBase, hint, weight: 7)) }
        }
        // 2\ln x = \ln 9 \to 2x = 9
        for (k, part) in l.parts.enumerated() where part.factor != .one {
            var parts = l.parts
            parts[k] = (.one, part.isNegative, .multiply([part.factor, part.inside]))
            report(product(parts, nil), whole.1, whole, Mistake(.logOfPower, "A factor in front of a logarithm becomes an exponent: $n\(log) a=\(log) a^{n}$.", weight: 7))
        }
    }

    // MARK: Exponents

    /// Powers on both sides: `2^{x+1} = 3^{x}`, `9^{x} = 27`.
    func exponents(_ left: Expr, _ right: Expr, _ report: Report) {
        // (3^{2})^{x} taken as 3^{2+x}
        for part in left.factors where left.terms.count == 1 {
            guard case .power(let base, let u) = part, !u.variables.isEmpty, let value = base.rational, value.isInteger else { continue }
            let rest = left.factors.filter { $0 != part }
            for (small, count) in Self.roots(of: value) {
                func with(_ n: Expr) -> Expr { .multiply(rest + [.power(small, n)]) }
                let right = (with(.multiply([Expr(count), u])), right)
                report(with(Expr(count) + u), right.1, right, Mistake(.addedExponents, "A power of a power multiplies the exponents: $\(base.latex)^{\(u.latex)}=(\(small.latex)^{\(count)})^{\(u.latex)}=\(Expr.power(small, tidy(.multiply([Expr(count), u]))).latex)$.", weight: 7))
                report(with(u), right.1, right, Mistake(.addedExponents, "\(base.inline) is $\(small.latex)^{\(count)}$, so the exponent of \(small.inline) is \(tidy(.multiply([Expr(count), u])).inline).", weight: 7))
            }
        }
        // 2^{x}+2^{x+1} = 24 \to 2\cdot 2^{x} = 24
        for (i, term) in left.terms.enumerated() where left.terms.count > 1 {
            guard let k = term.factors.firstIndex(where: { if case .power(let base, let u) = $0 { return base.rational != nil && u.terms.count == 2 && !u.variables.isEmpty } else { return false } }), case .power(let base, let u) = term.factors[k], let shift = u.terms.first(where: \.variables.isEmpty), let n = u.terms.first(where: { !$0.variables.isEmpty }) else { continue }
            let bare = Expr.power(base, n), other = Expr.raise(base, shift.unsigned.1), rest = term.factors.enumerated().filter { $0.offset != k }.map(\.element)
            func with(_ e: Expr) -> Expr { .sum(left.terms.enumerated().map { $0.offset == i ? .multiply(rest + [e]) : $0.element }) }
            let whole = shift.unsigned.isNegative ? "\\frac{\(bare.latex)}{\(other.latex)}" : "\(other.latex)\\cdot \(bare.latex)"
            report(with(bare), right, (left, right), Mistake(.addedExponents, "$\(term.factors[k].latex)$ is $\(whole)$, not \(bare.inline).", weight: 8))
        }
        // 2^{x}+2^{x} = 4^{x}
        if case .sum(let terms) = left, terms.count > 1, let first = terms.first, case .power(let base, let u) = first, base.rational != nil, !u.variables.isEmpty, terms.allSatisfy({ $0 == first }) {
            let count = Expr(terms.count)
            report(.power(.multiply([count, base]), u), right, (.multiply([count, first]), right), Mistake(.unlikeTerms, "\(left.inline) is $\(count.latex)\\cdot \(first.latex)$. The base stays \(base.inline).", weight: 7))
        }
        logOfProduct(left, right, report)
        // 5\cdot 2^{x} = 40 \to 10^{x} = 40
        if case .product(let all) = left, all.count == 2, let c = all[0].rational, c.isInteger, case .power(let base, let u) = all[1], base.rational != nil, !u.variables.isEmpty {
            report(.power(tidy(.multiply([all[0], base])), u), right, (all[1], .quotient(right, all[0])), Mistake(.powerOfProduct, "The exponent belongs to the \(base.inline) only, not to the \(all[0].inline) in front.", weight: 8))
        }
        guard case .power(let a, let u) = left, case .power(let b, let v) = right, a.variables.isEmpty, b.variables.isEmpty, !u.variables.isEmpty, a != b else { return }
        // (x+1)\ln 2 = x\ln 3 without its brackets
        let (p, q) = (Expr.function(.ln, a), Expr.function(.ln, b)), whole = (u * p, v * q)
        for (e, f, isLeft) in [(u, p, true), (v, q, false)] where e.terms.count > 1 {
            let bare = Expr.sum(e.terms.dropLast() + [e.terms[e.terms.count - 1] * f])
            report(isLeft ? bare : whole.0, isLeft ? whole.1 : bare, whole, Mistake(.partialDistribution, "Put brackets around \(e.inline): \(f.inline) multiplies all of it.", weight: 6))
            for (i, t) in e.terms.enumerated() where !f.isOne {
                let some = Expr.sum(e.terms.indices.map { $0 == i ? t : e.terms[$0] * f })
                report(isLeft ? some : whole.0, isLeft ? whole.1 : some, whole, Mistake(.partialDistribution, "Put brackets around \(e.inline): \(f.inline) multiplies every term, also \(t.unsigned.1.inline).", weight: 6))
            }
        }
        if let (base, p, q) = equalExponents(left, right) { return report(u, v, (p, q), Mistake(.wrongInverse, "The exponents are only equal if the bases are. Write both sides as powers of \(base.inline) first.", weight: 7)) }
        report(u, v, (.multiply([u, .function(.ln, a)]), .multiply([v, .function(.ln, b)])), Mistake(.wrongInverse, "The exponents are only equal if the bases are. Here they are \(a.inline) and \(b.inline).", weight: 7))
    }

    /// `3e^{x} = e^{2x} \to 3x = 2x`: the number in front needs a logarithm of its own.
    private func logOfProduct(_ left: Expr, _ right: Expr, _ report: Report) {
        guard case .product(let all) = left, let power = all.last, case .power(let base, let n) = power, base.variables.isEmpty, !n.variables.isEmpty, case let front = Expr.times(Array(all.dropLast())), front.variables.isEmpty, !front.unsigned.isNegative else { return }
        let ln = { (e: Expr) in Expr.function(.ln, e) }, scale = base == .e ? Expr.one : ln(base)
        let other: Expr
        if case .power(let b, let m) = right { other = b == .e ? m : .multiply([m, ln(b)]) } else { other = ln(right) }
        let whole = (ln(front) + .multiply([n, scale]), other), hint = "The logarithm of a product is a sum: $\\ln\\left(\(left.latex)\\right)$ is \(whole.0.inline)."
        for wrong in [Expr.multiply([front, n, scale]), .multiply([ln(front), n, scale]), ln(.multiply([front, n]))] { report(wrong, other, whole, Mistake(.logOfProduct, hint, weight: 7)) }
    }

    /// 16 is 4^{2} and 2^{4}.
    private static func roots(of value: Rational) -> [(Expr, Int)] {
        value > .one ? (2...6).compactMap { n in value.root(n).flatMap { $0.isInteger ? (Expr($0), n) : nil } } : []
    }
}
