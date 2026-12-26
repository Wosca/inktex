import Foundation

/// What is wrong with a line, and how it goes on right.
struct Diagnosis: Equatable {
    var mistake: Mistake
    /// The line as it should be.
    var correction: String?
    /// The right expression, or the right claim, to carry on with.
    var right: Expr?
    /// Whether a known slip explains the line exactly, rather than only a difference in value.
    var isExplained = true
}

/// Explains why one expression is not equal to another.
struct ExpressionDiagnosis {
    let algebra: Algebra
    let budget: Budget

    /// Values of an expression at fixed points, to reject candidates quickly.
    private struct Fingerprint {
        let env: Env
        let values: Lanes

        init?(_ e: Expr, names: Set<String>, integers: Set<String>) {
            for region in [Env.Region.near, .small, .far, .negative] {
                let env = Env.sample(names, integers: integers, in: region)
                var copy = env
                let values = e.lanes(&copy)
                var count = 0
                for i in 0..<8 where values.v[i].isFinite { count += 1 }
                if count >= 4 {
                    (self.env, self.values) = (env, values)
                    return
                }
            }
            return nil
        }

        func matches(_ e: Expr) -> Bool {
            var copy = env
            let (same, differs) = Compare.lanes(e.lanes(&copy), values)
            return any(same) && !any(differs)
        }
    }

    /// The likeliest slip that leads from `old` to `new`.
    func explain(_ old: Expr, _ new: Expr) -> Diagnosis? {
        let names = old.variables.union(new.variables)
        let integers = Compare.integerNames([old, new])
        if old.isComplex || new.isComplex { return complex(old, new) }
        guard let target = Fingerprint(new, names: names, integers: integers) else { return nil }
        // Decimals in the result match a slip after rounding.
        let isRounded = new.hasDecimals && !old.hasDecimals
        func matches(_ e: Expr) -> Bool { isRounded ? Compare.values(e, new) == .equalAfterRounding : target.matches(e) && Compare.values(e, new) == .equal }

        var best: Diagnosis?, score = Int.min
        let likeness = Likeness(new, algebra)
        func note(_ mistake: Mistake, _ right: Expr?, _ bonus: Int = 0) {
            guard mistake.weight + bonus > score else { return }
            (best, score) = (Diagnosis(mistake: mistake, correction: nil, right: right), mistake.weight + bonus)
        }
        let slips = Slips(algebra: algebra)
        // A slip before differentiating is less likely than one in the rule.
        let penalty = old.usesCalculus ? 4 : 0
        for start in forms(of: old) {
            slips.visit(start, isWanted: budget.check) { wrong, right, mistake in
                if mistake.weight + 2 - penalty > score, budget.check(), wrong.isUndefined == false, matches(wrong) { note(mistake, right, likeness.bonus(wrong) - penalty) }
            }
            if best.map({ $0.mistake.weight >= 3 }) == true { break }
        }
        calculus(old) { wrong, mistake in
            if mistake.weight + 4 > score, budget.check(), matches(wrong) {
                var mistake = mistake
                mistake.weight += 4
                note(mistake, nil)
            }
        }
        if best.map({ $0.mistake.weight >= 3 }) != true, let slip = arithmetic(old, new, target.env, target.values) { note(slip, nil) }
        // The other way round: what was written comes from a rule that is wrong, as in x^{2}+4 = (x+2)^{2}.
        if best == nil || best!.mistake.weight < 0, new.children.count > 0, let source = Fingerprint(old, names: names, integers: integers) {
            slips.visit(new, isWanted: budget.check) { wrong, _, mistake in
                guard mistake.weight > max(3, best?.mistake.weight ?? 3), budget.check(), source.matches(wrong), Compare.values(wrong, old) == .equal else { return }
                var mistake = mistake
                if mistake.kind == .powerOfSum || mistake.kind == .crossTerm, let f = algebra.form(new) {
                    mistake.hint = "Multiply out to check: \(new.inline) is \(algebra.expr(f).inline)."
                }
                note(mistake, nil)
            }
        }
        return best
    }

    /// Several slips often end in the same value. The one that also has the terms that were written is meant.
    struct Likeness {
        private let algebra: Algebra
        private let pieces: [Fraction]

        init(_ e: Expr, _ algebra: Algebra) {
            self.algebra = algebra
            pieces = Self.pieces(of: [e], algebra)
        }

        init(_ sides: [Expr], _ algebra: Algebra) {
            self.algebra = algebra
            pieces = Self.pieces(of: sides, algebra)
        }

        private static func pieces(of sides: [Expr], _ algebra: Algebra) -> [Fraction] {
            sides.flatMap(\.terms).flatMap { term -> [Fraction] in
                guard let f = algebra.form(term) else { return [] }
                return f.isPolynomial ? f.top.terms.map { Fraction(Poly($0.key, $0.value)) } : [f]
            }
        }

        func bonus(_ wrong: Expr) -> Int { bonus([wrong]) }

        func bonus(_ wrong: [Expr]) -> Int {
            var rest = Self.pieces(of: wrong, algebra)
            guard rest.count == pieces.count else { return 0 }
            for piece in pieces {
                guard let i = rest.firstIndex(of: piece) else { return 0 }
                rest.remove(at: i)
            }
            return 2
        }
    }

    /// The expression, and the same with brackets multiplied out one level, because several steps are often done at once.
    private func forms(of e: Expr) -> [Expr] {
        var result = [e]
        let opened = e.map { node -> Expr in
            switch node {
            case .product(let all):
                guard let k = all.firstIndex(where: { $0.terms.count > 1 }), all.filter({ $0.terms.count > 1 }).count == 1 else { return node }
                var rest = all
                rest.remove(at: k)
                return .sum(all[k].terms.map { .multiply(rest + [$0]) })
            case .negative(.sum(let terms)): return .sum(terms.map(\.negated))
            case .sum(let all): return .sum(all.flatMap(\.terms))
            default: return node
            }
        }
        if opened != e { result.append(opened) }
        // f'(2) with the derivative worked out
        if case .evaluated(let a, let x, let from, let to) = e, a.usesCalculus, from == nil, let f = algebra.form(a) { result.append(algebra.expr(f).replacing(x, with: to)) }
        if let f = algebra.form(opened) {
            let short = algebra.expr(f)
            if !result.contains(short), short.size(limit: 60) < 60 { result.append(short) }
        }
        return result
    }

    // MARK: Numbers

    /// A slip in one calculation: some part of `old` with a plain value got another value.
    private func arithmetic(_ old: Expr, _ new: Expr, _ env: Env, _ target: Lanes) -> Mistake? {
        let hole = "\\square"
        var best: Mistake?
        func value(_ e: Expr, _ h: Double) -> Lanes {
            var env = env
            env.push(hole, Lanes(h))
            return e.lanes(&env)
        }
        /// The number that has to stand in the hole for the line to come out as written.
        func filled(_ e: Expr) -> Rational? {
            let (a, b, c) = (value(e, 0), value(e, 1), value(e, 2))
            var found: Double?
            for i in 0..<8 where target.v[i].isFinite {
                let slope = b.v[i] - a.v[i]
                var h = (target.v[i] - a.v[i]) / slope
                if !a.v[i].isFinite || abs(c.v[i] - b.v[i] - slope) > 1e-9 * max(1, abs(slope)) {
                    // Not a straight line in the hole: one over it, perhaps.
                    let (p, q) = (1 / b.v[i], 1 / c.v[i])
                    guard p.isFinite, q.isFinite, target.v[i] != 0 else { return nil }
                    h = 1 + (1 / target.v[i] - p) / (q - p)
                }
                guard h.isFinite, found.map({ abs($0 - h) < 1e-7 * max(1, abs(h)) }) ?? true else { return nil }
                found = found ?? h
            }
            return found.flatMap { Rational(near: $0, largestDivisor: 200, tolerance: 1e-8) }
        }
        func test(_ part: Expr, _ shown: Expr, _ right: Rational, _ rest: Expr?, _ rebuild: (Expr) -> Expr) {
            guard budget.check(), let v = filled(rebuild(rest.map { .multiply([.variable(hole), $0]) } ?? .variable(hole))), v != right else { return }
            // Only numbers of a similar make: a wild fraction is no slip in arithmetic.
            let isWhole = right.isInteger && part.children.flatMap(\.factors).allSatisfy { $0.unsigned.1.rational?.isInteger != false }
            guard isWhole ? v.isInteger : v.bottom.magnitude <= max(right.bottom, 12), abs(v.double) <= 12 * abs(right.double) + 40 else { return }
            func written(_ value: Rational) -> String {
                let number = algebra.shown(value)
                return (rest.map { value.isZero ? .zero : .multiply([number, $0]) } ?? number).inline
            }
            let isSign = v == -right && !v.isZero
            let weight = isSign ? 2 : 3
            if weight > best?.weight ?? Int.min {
                best = isSign ? Mistake(.wrongSign, "Check the sign of \(shown.inline): it is \(written(right)).", weight: weight)
                    : Mistake(.arithmetic, "Check \(shown.inline): it is \(written(right)), not \(written(v)).", weight: weight)
            }
        }
        func walk(_ e: Expr, _ rebuild: @escaping (Expr) -> Expr, _ depth: Int) {
            guard depth < 10, budget.check() else { return }
            switch e {
            case .sum(let all):
                // Numbers, and like terms, in pairs and together.
                var groups: [(rest: Expr, at: [Int], numbers: [Rational])] = []
                for (i, term) in all.enumerated() {
                    guard let f = algebra.form(term), f.top.terms.count == 1, let (m, c) = f.top.terms.first, let rest = try? Fraction(Poly(m), f.bottom) else { continue }
                    let shape = algebra.expr(rest)
                    if let k = groups.firstIndex(where: { $0.rest == shape }) {
                        groups[k].at.append(i)
                        groups[k].numbers.append(c)
                    } else { groups.append((shape, [i], [c])) }
                }
                for group in groups where group.at.count > 1 {
                    let rest = group.rest.isOne ? nil : group.rest
                    var sets = [Array(group.at.indices)]
                    if group.at.count > 2 { for i in group.at.indices { for j in group.at.indices where j > i { sets.append([i, j]) } } }
                    for set in sets.reversed() {
                        let at = set.map { group.at[$0] }, shown = Expr.sum(at.map { all[$0] })
                        test(e, shown, set.map { group.numbers[$0] }.reduce(.zero, +), rest) { new in rebuild(.sum(all.indices.filter { !at.contains($0) }.map { all[$0] } + [new])) }
                    }
                }
            case .product(let all):
                let at = all.indices.filter { all[$0].rational != nil }
                if at.count > 1 {
                    for i in at { for j in at where j > i { test(e, .product([all[i], all[j]]), all[i].rational! * all[j].rational!, nil) { new in rebuild(.product([new] + all.indices.filter { $0 != i && $0 != j }.map { all[$0] })) } } }
                }
            case .power(let a, let n):
                if let a = a.rational, let n = n.int, n > 1, let right = a.raised(to: n), right.bitWidth < 60 { test(e, e, right, nil, rebuild) }
            case .quotient(let a, let b):
                if let p = a.rational, let q = b.rational, let right = p.divided(by: q), !(p.isInteger && q.isInteger && right.bottom == q.top && BigInt.gcd(p.top, q.top).isOne) { test(e, e, right, nil, rebuild) }
            case .root(let a, let n):
                if let a = a.rational, let n = n.int, let right = a.root(n) { test(e, e, right, nil, rebuild) }
            default: break
            }
            let children = e.children
            for i in children.indices where !children[i].children.isEmpty {
                walk(children[i], { new in
                    var all = children
                    all[i] = new
                    return rebuild(e.with(all))
                }, depth + 1)
            }
        }
        walk(old, { $0 }, 0)
        if best == nil, case .product = old, let right = algebra.form(old)?.constant, let wrong = algebra.form(new)?.constant, wrong != right {
            best = Mistake(.arithmetic, "Check \(old.inline): it is \(algebra.shown(right).inline), not \(algebra.shown(wrong).inline).", weight: 1)
        }
        return best
    }

    private func complex(_ old: Expr, _ new: Expr) -> Diagnosis? {
        var best: Diagnosis?
        for start in forms(of: old) {
            Slips(algebra: algebra).visit(start, isWanted: budget.check) { wrong, right, mistake in
                guard mistake.weight > best?.mistake.weight ?? Int.min, budget.check(), Compare.complex(wrong, new) == .equal else { return }
                best = Diagnosis(mistake: mistake, right: right)
            }
            if best.map({ $0.mistake.weight >= 3 }) == true { break }
        }
        // i^{2} taken as 1 after multiplying out
        let wrong = new
        if best.map({ $0.mistake.weight < 3 }) ?? true {
            let marker = Expr.variable("\\iota"), open = old.replacing(part: .i, with: marker)
            if let f = algebra.form(open), f.isPolynomial {
                let c = f.top.coefficients(in: algebra.atom(marker))
                let folded = c.enumerated().reduce(Poly.zero) { $0 + $1.element.multiplied(by: $1.offset % 2 == 1 ? Monomial(atom: algebra.atom(.i)) : .one) }
                if c.count > 2, Compare.complex(algebra.expr(folded), wrong) == .equal {
                    best = Diagnosis(mistake: Mistake(.imaginarySquare, "$i^{2}$ is $-1$, not $1$.", weight: 5))
                }
            }
        }
        return best
    }

    // MARK: Calculus

    /// Slips in the derivatives, integrals and limits inside an expression.
    private func calculus(_ e: Expr, _ report: (Expr, Mistake) -> Void) {
        func walk(_ e: Expr, _ rebuild: @escaping (Expr) -> Expr, _ depth: Int) {
            guard depth < 6, budget.check() else { return }
            switch e {
            case .derivative(let a, let x, let order) where order == 1: for (wrong, mistake) in a.misdifferentiated(by: x) { report(rebuild(wrong), mistake) }
            case .derivative(let a, let x, let order) where order > 1:
                let inner = Expr.derivative(a, by: x, order: order - 1)
                report(rebuild(inner), Mistake(.derivative, "This is the derivative of order \(order - 1). Differentiate \(order == 2 ? "twice" : "\(order) times").", weight: 3))
                for (wrong, mistake) in (algebra.form(inner).map(algebra.expr) ?? inner).misdifferentiated(by: x) { report(rebuild(wrong), mistake) }
            case .integral(let a, let x, let from, let to): integral(a, x, from, to) { report(rebuild($0), $1) }
            case .limit(let a, let x, let to, let side): limit(a, x, to, side) { report(rebuild($0), $1) }
            case .evaluated(let a, let x, let from?, let to):
                report(rebuild(a.replacing(x, with: from) - a.replacing(x, with: to)), Mistake(.boundsSwapped, "The upper bound comes first: $F(b)-F(a)$.", weight: 4))
                report(rebuild(a.replacing(x, with: from) + a.replacing(x, with: to)), Mistake(.wrongSign, "Subtract the value at the lower bound: $F(b)-F(a)$.", weight: 4))
                report(rebuild(a.replacing(x, with: to)), Mistake(.integral, "The value at the lower bound \(from.inline) has to be subtracted. It is not $0$ here.", weight: 4))
            case .series(let a, let k, let from, let to, false):
                report(rebuild(.series(a, by: k, from: from + .one, to: to, isProduct: false)), Mistake(.series, "The sum starts at $\(k)=\(from.latex)$: the first term is missing.", weight: 3))
                report(rebuild(.series(a, by: k, from: from, to: to - .one, isProduct: false)), Mistake(.series, "The last term, for $\(k)=\(to.latex)$, is missing.", weight: 3))
                report(rebuild(a.replacing(k, with: to)), Mistake(.series, "This is only the last term. Add up all terms from $\(k)=\(from.latex)$ to $\(to.latex)$.", weight: 3))
            default: break
            }
            let children = e.children
            for i in children.indices where !children[i].children.isEmpty {
                walk(children[i], { new in
                    var all = children
                    all[i] = new
                    return rebuild(e.with(all))
                }, depth + 1)
            }
        }
        if e.usesCalculus || e.contains(where: { if case .series = $0 { return true } else { return false } }) { walk(e, { $0 }, 0) }
    }

    private func integral(_ a: Expr, _ x: String, _ from: Expr?, _ to: Expr?, _ report: (Expr, Mistake) -> Void) {
        func whole(_ f: Expr) -> Expr { from.flatMap { from in to.map { f.replacing(x, with: $0) - f.replacing(x, with: from) } } ?? f }
        for (wrong, mistake) in misintegrated(a, x) { report(whole(wrong), mistake) }
        if let from, let to, let f = a.antiderivative(by: x, algebra) {
            let (p, q) = (f.replacing(x, with: from), f.replacing(x, with: to))
            report(p - q, Mistake(.boundsSwapped, "The upper bound comes first: $F(b)-F(a)$.", weight: 3))
            report(q, Mistake(.integral, "The value at the lower bound \(from.inline) has to be subtracted. It is not $0$ here.", weight: 3))
            report(q + p, Mistake(.wrongSign, "Subtract the value at the lower bound: $F(b)-F(a)$.", weight: 3))
            report(a.replacing(x, with: to) - a.replacing(x, with: from), Mistake(.integral, "Put the bounds into an antiderivative, not into \(a.inline) itself.", weight: 3))
        }
    }

    /// Antiderivatives with one slip, without bounds and constant.
    func misintegrated(_ a: Expr, _ x: String) -> [(Expr, Mistake)] {
        guard budget.check() else { return [] }
        let v = Expr.variable(x)
        var result: [(Expr, Mistake)] = [(a.differentiated(by: x), Mistake(.differentiatedInstead, "This is the derivative of \(a.inline). Go the other way: which function has \(a.inline) as its derivative?", weight: 2))]
        func integrate(_ e: Expr) -> Expr? { e.antiderivative(by: x, algebra) }
        if !a.depends(on: x) { return [(a, Mistake(.integral, "The integral of a constant is the constant times \(v.inline).", weight: 2)), (.zero, Mistake(.differentiatedInstead, "This is the derivative of \(a.inline), not its integral.", weight: 2))] }
        switch a {
        case .sum(let all):
            let right = all.map(integrate)
            for i in all.indices {
                for (wrong, mistake) in misintegrated(all[i], x) {
                    var parts = right
                    parts[i] = wrong
                    guard parts.allSatisfy({ $0 != nil }) else { continue }
                    result.append((.add(parts.map { $0! }), mistake))
                }
            }
        case .negative(let b): result += misintegrated(b, x).map { (.negative($0.0), $0.1) }
        case .product(let all):
            let constant = all.filter { !$0.depends(on: x) }, rest = all.filter { $0.depends(on: x) }
            if !constant.isEmpty {
                let inner = Expr.times(rest)
                result += misintegrated(inner, x).map { (.multiply(constant + [$0.0]), $0.1) }
                if let f = integrate(inner) { result.append((f, Mistake(.integralFactor, "The factor \(Expr.times(constant).inline) stays in front of the integral.", weight: 2))) }
            } else if rest.count == 2 {
                let parts = rest.map(integrate)
                if let p = parts[0], let q = parts[1] { result.append((.product([p, q]), Mistake(.byParts, "The integral of a product is not the product of the integrals. Try a substitution or integration by parts.", weight: 4))) }
                for i in 0..<2 {
                    guard let g = parts[1 - i] else { continue }
                    // \int fg' = fg \pm \int f'g
                    let f = rest[i], inner = Expr.multiply([f.differentiated(by: x), g])
                    let hint = "Integration by parts: $\\int uv^{\\prime}\\,dx=uv-\\int u^{\\prime}v\\,dx$."
                    if let rest = integrate(algebra.form(inner).map(algebra.expr) ?? inner) {
                        result.append((.product([f, g]) + rest, Mistake(.byParts, hint + " The second part is subtracted.", weight: 3)))
                        result.append((.product([f, g]), Mistake(.byParts, hint + " The second part is missing.", weight: 3)))
                    }
                }
            }
        case .quotient(let p, let q):
            if !q.depends(on: x) { result += misintegrated(p, x).map { (.divide($0.0, q), $0.1) } }
            if q.depends(on: x), p.depends(on: x), let f = integrate(p), let g = integrate(q) { result.append((.quotient(f, g), Mistake(.integral, "The integral of a quotient is not the quotient of the integrals.", weight: 4))) }
            if !p.depends(on: x) {
                result.append((.multiply([p, .function(.ln, .function(.abs, q))]), Mistake(.integral, "$\\int\\frac{1}{u}\\,dx=\\ln|u|$ needs the derivative of the denominator \(q.inline) above.", weight: 3)))
                if q == v { result.append((.multiply([p, .divide(.power(v, .zero), .zero)]), Mistake(.integralPowerRule, "The power rule does not work for $x^{-1}$: $\\int\\frac{1}{x}\\,dx=\\ln|x|+C$.", weight: 4))); result.append((.multiply([.negative(p), .power(v, -2)]), Mistake(.differentiatedInstead, "$\\int\\frac{1}{x}\\,dx=\\ln|x|+C$. This is the derivative.", weight: 4))) }
                if case .power(let u, let n) = q, let n = n.rational { result += powers(u, -n, x).map { (.multiply([p, $0.0]), $0.1) } }
            }
        case .variable: result += powers(a, .one, x)
        case .power(let u, let n):
            if let n = n.rational, u.depends(on: x) { result += powers(u, n, x) }
            if !u.depends(on: x), let k = slope(n, x) {
                let log = Expr.function(.ln, u)
                if u != .e { result.append((.divide(.multiply([a, log]), k), Mistake(.integral, "Integrating $a^{x}$ divides by $\\ln a$. Multiplying by it is for the derivative.", weight: 3))) }
                if u != .e { result.append((.divide(a, k), Mistake(.integral, "$\\int a^{x}\\,dx=\\frac{a^{x}}{\\ln a}+C$.", weight: 3))) }
                result.append((.divide(.power(u, .add([n, .one])), .add([n, .one])), Mistake(.integralPowerRule, "The power rule needs the variable in the base. $\\int e^{x}\\,dx=e^{x}+C$.", weight: 3)))
                if !k.isOne { result += factor(u == .e ? a : .divide(a, log), k) }
            }
        case .root(let u, let n): if let n = n.rational?.inverse { result += powers(u, n, x) }
        case .function(let name, let u):
            guard let k = slope(u, x), let right = integrate(.function(name, v))?.replacing(x, with: u) else { break }
            result.append((.divide(.negative(right), k), Mistake(.integralSign, "Check the sign: the integral of \(Expr.function(name, v).inline) is \((integrate(.function(name, v)) ?? v).inline).", weight: 3)))
            if !k.isOne { result += factor(right, k) }
            if name == .ln { result.append((.quotient(.one, u), Mistake(.differentiatedInstead, "$\\frac{1}{x}$ is the derivative of $\\ln x$. For the integral use parts: $\\int\\ln x\\,dx=x\\ln x-x+C$.", weight: 4))) }
        default: break
        }
        return result
    }

    private func slope(_ u: Expr, _ x: String) -> Expr? {
        guard let f = algebra.form(u.differentiated(by: x)), !f.isZero else { return nil }
        let k = algebra.expr(f)
        return k.depends(on: x) ? nil : k
    }

    /// Slips with the factor of a linear inside.
    private func factor(_ f: Expr, _ k: Expr) -> [(Expr, Mistake)] {
        [(f, Mistake(.integralFactor, "The inside has the derivative \(k.inline), so divide by \(k.inline).", weight: 4)),
         (.multiply([k, f]), Mistake(.integralFactor, "Divide by the inner derivative \(k.inline) when you integrate. Multiplying is for the derivative.", weight: 4))]
    }

    private func powers(_ u: Expr, _ n: Rational, _ x: String) -> [(Expr, Mistake)] {
        let m = n + .one, k = slope(u, x) ?? .one, rule = "$\\int x^{n}\\,dx=\\frac{x^{n+1}}{n+1}+C$. "
        guard !m.isZero else { return [] }
        let (up, new) = (Expr.power(u, Expr(m)), Expr(m))
        func over(_ e: Expr) -> Expr { .divide(e, k) }
        var result: [(Expr, Mistake)] = [
            (over(up), Mistake(.integralPowerRule, rule + "Divide by the new exponent \(new.inline).", weight: 4)),
            (over(.multiply([new, up])), Mistake(.integralPowerRule, rule + "Divide by the new exponent, do not multiply.", weight: 3)),
            (over(.divide(up, Expr(n))), Mistake(.integralPowerRule, rule + "Divide by the new exponent \(new.inline), not by the old one.", weight: 4)),
            (over(.multiply([Expr(n), up])), Mistake(.integralPowerRule, rule, weight: 2)),
            (over(.divide(.power(u, Expr(n)), Expr(n))), Mistake(.integralPowerRule, rule + "The exponent goes up by one.", weight: 3)),
            (over(.divide(.power(u, Expr(n)), new)), Mistake(.integralPowerRule, rule + "The exponent goes up by one.", weight: 3)),
        ]
        if n.isNegative { result.append((over(.divide(.power(u, Expr(n - .one)), Expr(n - .one))), Mistake(.integralPowerRule, rule + "One more than \(Expr(n).inline) is \(new.inline).", weight: 4))) }
        if !k.isOne { result += factor(.divide(up, new), k) }
        return result
    }

    private func limit(_ a: Expr, _ x: String, _ to: Expr, _ side: Int, _ report: (Expr, Mistake) -> Void) {
        let direct = a.replacing(x, with: to)
        guard let right = a.exactLimit(by: x, to: to, side: side, algebra) else { return }
        if case .quotient(let p, let q) = a {
            let above = p.exactLimit(by: x, to: to, side: side, algebra), below = q.exactLimit(by: x, to: to, side: side, algebra)
            if above?.isZero == true, below?.isZero == true {
                let hint = "Putting in \(to.inline) gives $\\frac{0}{0}$, which says nothing yet. Cancel a common factor or use l'Hôpital's rule."
                for wrong in [Expr.zero, .one] where wrong != right { report(wrong, Mistake(.limitIndeterminate, hint, weight: 4)) }
                report(.quotient(p.differentiated(by: x), q).replacing(x, with: to), Mistake(.limitIndeterminate, "l'Hôpital's rule differentiates numerator and denominator separately.", weight: 2))
            }
            if above?.isInfinite == true, below?.isInfinite == true {
                let hint = "$\\frac{\\infty}{\\infty}$ says nothing yet. Compare the highest powers of \(Expr.variable(x).inline)."
                for wrong in [Expr.zero, .one, .infinity, .negative(.infinity)] where wrong != right { report(wrong, Mistake(.limitAtInfinity, hint, weight: 4)) }
            }
        }
        if to.unsigned.1 == .infinity {
            report(right.negated, Mistake(.limitAtInfinity, "Check the sign: what does each part do for \(Expr.variable(x).inline) towards \(to.inline)?", weight: 4))
            if let other = a.exactLimit(by: x, to: to.negated, side: 0, algebra), other != right { report(other, Mistake(.limitAtInfinity, "This is the limit for the other direction. Here \(Expr.variable(x).inline) goes to \(to.inline).", weight: 5)) }
            report(.zero, Mistake(.limitAtInfinity, a.contains { if case .root = $0 { return true } else { return false } } ? "$\\infty-\\infty$ says nothing yet. Multiply by the sum of the two parts, over itself." : "Compare the highest powers of numerator and denominator.", weight: 1))
            if case .power(let p, let n) = a, let p = p.exactLimit(by: x, to: to, side: side, algebra), p.isOne, n.exactLimit(by: x, to: to, side: side, algebra)?.isInfinite == true {
                report(.one, Mistake(.limitIndeterminate, "$1^{\\infty}$ says nothing yet: the base goes to $1$ while the exponent grows. Take the logarithm first.", weight: 4))
            }
        } else {
            report(right.negated, Mistake(.wrongSign, "Check the sign of this limit.", weight: 1))
            _ = direct
        }
    }
}
