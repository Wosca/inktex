import Foundation

extension Expr {
    /// Something without a value.
    static let undefined = Expr.quotient(.zero, .zero)

    /// Sums, products and powers that drop zeros and ones, for results that are built rather than written.
    static func add(_ terms: [Expr]) -> Expr {
        let kept = terms.flatMap(\.terms).filter { !$0.isZero }
        return total(kept)
    }

    static func multiply(_ factors: [Expr]) -> Expr {
        var isNegative = false, kept: [Expr] = [], number = Rational.one
        for factor in factors.flatMap(\.factors) {
            var factor = factor
            while case .negative(let inner) = factor {
                isNegative.toggle()
                factor = inner
            }
            for part in factor.factors {
                if part.isZero { return .zero }
                if case .number(let value) = part { number = number * value } else { kept.append(part) }
            }
        }
        if number.isNegative { (isNegative, number) = (!isNegative, -number) }
        if !number.isOne || kept.isEmpty { kept.insert(Expr(number), at: 0) }
        return isNegative ? .negative(times(kept)) : times(kept)
    }

    static func divide(_ a: Expr, _ b: Expr) -> Expr { b.isOne ? a : a.isZero && !b.isZero ? .zero : .quotient(a, b) }

    static func raise(_ a: Expr, _ n: Expr) -> Expr { n.isOne ? a : n.isZero ? .one : .power(a, n) }

    /// The exponent one lower.
    var lowered: Expr {
        if hasDecimals, let value = rational { return .written(value - .one) }
        if let value = rational { return Expr(value - .one) }
        if case .sum(var all) = self, let i = all.firstIndex(where: { $0.rational != nil }) {
            let value = all[i].rational! - .one
            if value.isZero { all.remove(at: i) } else { all[i] = Expr(value) }
            return .total(all)
        }
        return .sum([self, .minusOne])
    }

    /// The derivative of the outer function at `u`, without the inner derivative. `nil` if there is none.
    static func slope(of name: MathFunction, at u: Expr) -> Expr? {
        switch name {
        case .sin: return .function(.cos, u)
        case .cos: return .negative(.function(.sin, u))
        case .tan: return .power(.function(.sec, u), .two)
        case .sec: return .product([.function(.sec, u), .function(.tan, u)])
        case .csc: return .negative(.product([.function(.csc, u), .function(.cot, u)]))
        case .cot: return .negative(.power(.function(.csc, u), .two))
        case .arcsin: return .quotient(.one, .sqrt(.one - .power(u, .two)))
        case .arccos: return .negative(.quotient(.one, .sqrt(.one - .power(u, .two))))
        case .arctan: return .quotient(.one, .one + .power(u, .two))
        case .arccot: return .negative(.quotient(.one, .one + .power(u, .two)))
        case .arcsec: return .quotient(.one, .product([.function(.abs, u), .sqrt(.power(u, .two) - .one)]))
        case .arccsc: return .negative(.quotient(.one, .product([.function(.abs, u), .sqrt(.power(u, .two) - .one)])))
        case .sinh: return .function(.cosh, u)
        case .cosh: return .function(.sinh, u)
        case .tanh: return .power(.function(.sech, u), .two)
        case .sech: return .negative(.product([.function(.sech, u), .function(.tanh, u)]))
        case .csch: return .negative(.product([.function(.csch, u), .function(.coth, u)]))
        case .coth: return .negative(.power(.function(.csch, u), .two))
        case .arsinh: return .quotient(.one, .sqrt(.power(u, .two) + .one))
        case .arcosh: return .quotient(.one, .sqrt(.power(u, .two) - .one))
        case .artanh: return .quotient(.one, .one - .power(u, .two))
        case .exp: return .function(.exp, u)
        case .ln: return .quotient(.one, u)
        case .log: return .quotient(.one, .product([u, .function(.ln, .number(10))]))
        case .abs: return .quotient(u, .function(.abs, u))
        case .floor, .ceil: return .zero
        case .factorial, .re, .im, .conjugate, .arg: return nil
        }
    }

    /// The derivative, lightly tidied. Parts without one become `undefined`.
    func differentiated(by x: String) -> Expr {
        guard depends(on: x) else { return .zero }
        func d(_ e: Expr) -> Expr { e.differentiated(by: x) }
        switch self {
        case .number, .decimal, .constant, .plusMinus: return .zero
        case .variable: return .one
        case .sum(let all): return .add(all.map(d))
        case .negative(let a):
            let inner = d(a)
            return inner.isZero ? .zero : inner.negated
        case .product(let all):
            let constant = all.filter { !$0.depends(on: x) }, rest = all.filter { $0.depends(on: x) }
            if rest.count == 1 { return .multiply(constant + [d(rest[0])]) }
            let sum = Expr.add(rest.indices.map { i in
                var parts = rest
                parts[i] = d(rest[i])
                return .multiply(parts)
            })
            return constant.isEmpty ? sum : .multiply(constant + [sum])
        case .quotient(let a, let b):
            if !b.depends(on: x) { return .divide(d(a), b) }
            if !a.depends(on: x) { return .negative(.divide(.multiply([a, d(b)]), .power(b, .two))) }
            return .quotient(.add([.multiply([d(a), b]), .negative(.multiply([a, d(b)]))]), .power(b, .two))
        case .power(let a, let n):
            if !n.depends(on: x) { return .multiply([n, .raise(a, n.lowered), d(a)]) }
            if !a.depends(on: x) { return .multiply(a == .e ? [self, d(n)] : [self, .function(.ln, a), d(n)]) }
            return .multiply([self, .add([.multiply([d(n), .function(.ln, a)]), .divide(.multiply([n, d(a)]), a)])])
        case .root(let a, let index):
            guard !index.depends(on: x) else { return Expr.power(a, .quotient(.one, index)).differentiated(by: x) }
            if index == .two { return .divide(d(a), .multiply([.two, self])) }
            return .multiply([.quotient(.one, index), .power(a, .sum([.quotient(.one, index), .minusOne])), d(a)])
        // The bars change nothing: the derivative of \ln|u| is u'/u.
        case .function(.ln, .function(.abs, let u)): return .divide(d(u), u)
        case .function(let name, let u):
            guard let slope = Expr.slope(of: name, at: u) else { return .undefined }
            return .multiply([slope, d(u)])
        case .log(let base, let u):
            guard !base.depends(on: x) else { return Expr.quotient(.function(.ln, u), .function(.ln, base)).differentiated(by: x) }
            return .divide(d(u), .multiply([u, .function(.ln, base)]))
        case .degrees(let a): return .degrees(d(a))
        case .apply(let name, let primes, let arguments):
            guard arguments.count == 1 else { return .undefined }
            return .multiply([.apply(name, primes: primes + 1, arguments), d(arguments[0])])
        case .derivative(let a, let name, let order):
            if name == x { return .derivative(a, by: x, order: order + 1) }
            return .derivative(d(a), by: name, order: order)
        case .integral(let a, let name, nil, nil):
            return name == x ? a : .undefined
        case .integral(let a, let name, let from?, let to?):
            var terms: [Expr] = [.multiply([a.replacing(name, with: to), d(to)]), .negative(.multiply([a.replacing(name, with: from), d(from)]))]
            if name != x, a.depends(on: x) { terms.append(.integral(d(a), by: name, from: from, to: to)) }
            return .add(terms.filter { !$0.unsigned.1.isZero })
        case .integral: return .undefined
        case .limit(let a, let name, let to, let side): return to.depends(on: x) || name == x ? .undefined : .limit(d(a), by: name, to: to, side: side)
        case .series(let a, let name, let from, let to, let isProduct):
            return isProduct || from.depends(on: x) || to.depends(on: x) ? .undefined : .series(d(a), by: name, from: from, to: to, isProduct: false)
        case .evaluated(let a, let name, let from, let to):
            let ends = Expr.add([a.evaluated(name, at: to)] + (from.map { [.negative(a.evaluated(name, at: $0))] } ?? []))
            return d(ends)
        case .matrix(let rows): return .matrix(rows.map { $0.map(d) })
        case .transpose(let a): return .transpose(d(a))
        case .piecewise(let pieces): return .piecewise(pieces.map { Piece(value: d($0.value), sides: $0.sides, relations: $0.relations) })
        case .list, .binomial, .determinant, .cross: return .undefined
        }
    }

    /// Whether some part of a derivative or integral could not be worked out.
    var isUndefined: Bool { contains { $0 == .undefined } }
}

// MARK: - Slips

extension Expr {
    static let partsAreAdded = "The two parts are added, not subtracted."

    /// The derivative with one slip in it, for every slip and place that is common.
    func misdifferentiated(by x: String) -> [(Expr, Mistake)] {
        guard depends(on: x) else { return constantSlips(x) }
        func d(_ e: Expr) -> Expr { e.differentiated(by: x) }
        func bad(_ e: Expr) -> [(Expr, Mistake)] { e.misdifferentiated(by: x) }
        /// The slip of changing the inside: `\sin 5x` gets `5\cos x`. `rule` is the outer derivative.
        func insideChanged(_ u: Expr, _ rule: (Expr) -> Expr) -> [(Expr, Mistake)] {
            let du = d(u)
            guard !du.isOne || u.terms.count > 1 else { return [] }
            let varying = Expr.total(u.terms.filter { $0.depends(on: x) }), start = du.isOne ? "Chain rule: " : "Chain rule: multiplying by \(du.neat.inline) is right, but "
            return [varying, .variable(x), du].filter { $0 != u && $0.depends(on: x) }.map { (.multiply([rule($0), du]), Mistake(.chainRule, start + "the inside stays \(u.inline).", weight: 3)) }
        }
        /// The slips of one part, put into the right rule for the rest.
        func inside(_ part: Expr, _ rule: (Expr) -> Expr) -> [(Expr, Mistake)] { bad(part).map { (rule($0.0), $0.1) } }
        let whole = inline

        switch self {
        case .sum(let all):
            let right = all.map(d)
            var result = all.indices.flatMap { i in
                inside(all[i]) { wrong in
                    var terms = right
                    terms[i] = wrong
                    return .add(terms)
                }
            }
            for i in all.indices where all[i].depends(on: x) {
                var terms = right
                terms[i] = all[i]
                result.append((.add(terms), Mistake(.derivative, "The term \(all[i].unsigned.1.inline) still has to be differentiated.", weight: -1)))
                terms[i] = .zero
                result.append((.add(terms), Mistake(.derivative, "The derivative of \(all[i].unsigned.1.inline) is missing. Only constants disappear.", weight: 1)))
            }
            return result
        case .negative(let a): return [(d(a), Mistake(.wrongSign, "The minus in front of \(a.inline) stays when you differentiate.", weight: 3))] + inside(a) { .negative($0) }
        case .product(let all):
            let constant = all.filter { !$0.depends(on: x) }, rest = all.filter { $0.depends(on: x) }
            func scaled(_ e: Expr) -> Expr { .multiply(constant + [e]) }
            if rest.count == 1 {
                var result = inside(rest[0], scaled)
                if !constant.isEmpty {
                    let factor = Expr.times(constant)
                    // \pi^{2}x and a^{2}x: the power belongs to a constant.
                    for (i, part) in constant.enumerated() {
                        guard case .power(let a, let n) = part, n.rational != nil else { continue }
                        var others = constant
                        others[i] = .multiply([n, .raise(a, n.lowered)])
                        for inner in [rest[0], d(rest[0])] { result.append((.multiply(others + [inner]), Mistake(.constantRule, "\(part.inline) does not change with $\(x)$, so it stays in front as a factor.", weight: 1))) }
                    }
                    result.append((d(rest[0]), Mistake(.constantRule, "The factor \(factor.inline) stays in front when you differentiate.")))
                    let letters = constant.filter { !$0.variables.isEmpty }
                    if !letters.isEmpty, letters.count < constant.count {
                        let kept = constant.filter { $0.variables.isEmpty } + [d(rest[0])]
                        result.append((.multiply(kept), Mistake(.constantRule, "\(Expr.times(letters).inline) does not change with $\(x)$, so it stays as a factor.", weight: 1)))
                    }
                }
                return result
            }
            let right = rest.map(d)
            func rule(_ derivatives: [Expr], _ join: ([Expr]) -> Expr) -> Expr {
                scaled(join(rest.indices.map { i in
                    var parts = rest
                    parts[i] = derivatives[i]
                    return .multiply(parts)
                }))
            }
            let name = "Product rule: $(uv)^{\\prime}=u^{\\prime}v+uv^{\\prime}$. "
            var result: [(Expr, Mistake)] = [(scaled(.multiply(right)), Mistake(.productRule, name + "The derivative of a product is not the product of the derivatives.", weight: 3))]
            if rest.count == 2 {
                for i in 0..<2 {
                    var parts = rest
                    parts[i] = right[i]
                    result.append((scaled(.multiply(parts)), Mistake(.productRule, name + "The part with the derivative of \(rest[1 - i].inline) is missing.", weight: 2)))
                }
                result.append((rule(right) { $0[0] - $0[1] }, Mistake(.productRule, name + Self.partsAreAdded, weight: 1)))
                result.append((rule(right) { $0[1] - $0[0] }, Mistake(.productRule, name + Self.partsAreAdded, weight: 1)))
                result.append((scaled(.add([.multiply([right[0], right[1]]), .multiply(rest)])), Mistake(.productRule, name)))
            }
            for i in rest.indices {
                result += inside(rest[i]) { wrong in
                    var derivatives = right
                    derivatives[i] = wrong
                    return rule(derivatives, Expr.add)
                }
            }
            return result
        case .quotient(let a, let b):
            if !b.depends(on: x) {
                return inside(a) { .divide($0, b) } + [(d(a), Mistake(.constantRule, "The divisor \(b.inline) stays when you differentiate.")), (.multiply([d(a), b]), Mistake(.constantRule, "Dividing by \(b.inline) stays a division when you differentiate."))]
            }
            let (da, db) = (d(a), d(b)), square = Expr.power(b, .two)
            func rule(_ da: Expr, _ db: Expr) -> Expr { .divide(.add([.multiply([da, b]), .negative(.multiply([a, db]))]), square) }
            let name = "Quotient rule: $\\left(\\frac{u}{v}\\right)^{\\prime}=\\frac{u^{\\prime}v-uv^{\\prime}}{v^{2}}$. "
            var result: [(Expr, Mistake)] = [
                (.divide(da, db), Mistake(.quotientRule, name + "The derivative of a quotient is not the quotient of the derivatives.", weight: 3)),
                (.divide(.add([.multiply([a, db]), .negative(.multiply([da, b]))]), square), Mistake(.quotientRule, name + "The numerator is the wrong way round: $u^{\\prime}v$ comes first.", weight: 2)),
                (.divide(.add([.multiply([da, b]), .multiply([a, db])]), square), Mistake(.quotientRule, name + "There is a minus between the two parts.", weight: db.unsigned.isNegative ? 1 : 2)),
                (.divide(.add([.multiply([da, b]), .negative(.multiply([a, db]))]), b), Mistake(.quotientRule, name + "The denominator has to be squared.", weight: 2)),
                (.add([.multiply([da, b]), .negative(.multiply([a, db]))]), Mistake(.quotientRule, name + "The denominator $v^{2}$ is missing.", weight: 2)),
                (.divide(.add([.multiply([da, b]), .negative(.multiply([a, db]))]), .power(db, .two)), Mistake(.quotientRule, name + "The denominator is $v^{2}$, not the derivative squared.")),
                (.divide(.add([.multiply([da, db]), .negative(.multiply([a, b]))]), square), Mistake(.quotientRule, name)),
                (.divide(da, b), Mistake(.quotientRule, name + "This is the derivative of the numerator alone. The denominator \(b.inline) has to be differentiated as well.", weight: 3)),
            ]
            if !a.depends(on: x) {
                // -\frac{6}{(2x-1)^{2}} for \frac{1}{(2x-1)^{3}}
                if case .power(let u, let n) = b, let value = n.rational {
                    let m = Expr(-value), hint = "Power rule: $\\left(x^{n}\\right)^{\\prime}=nx^{n-1}$. \(Expr.quotient(.one, b).inline) is \(Expr.power(u, m).inline), and one less than \(m.inline) is \(m.lowered.inline)."
                    result.append((.negative(.divide(.multiply([a, n, d(u)]), .raise(u, n.lowered))), Mistake(.powerRule, hint, weight: 3)))
                }
                result.append((.divide(.multiply([a, db]), square), Mistake(.quotientRule, "The derivative of \(whole) starts with a minus: $\\left(\\frac{1}{v}\\right)^{\\prime}=-\\frac{v^{\\prime}}{v^{2}}$.", weight: 4)))
                result.append((.negative(.divide(a, square)), Mistake(.chainRule, "Multiply by the derivative of the denominator \(b.inline).", weight: 3)))
                result.append((.divide(a, db), Mistake(.quotientRule, "The derivative of \(whole) is not found by differentiating the denominator alone: $\\left(\\frac{1}{v}\\right)^{\\prime}=-\\frac{v^{\\prime}}{v^{2}}$.", weight: db.isOne ? 2 : 4)))
                result.append((.function(.ln, b), Mistake(.differentiatedInstead, "This is the integral of \(whole), not its derivative.", weight: 1)))
            }
            return result + inside(a) { rule($0, db) } + inside(b) { rule(da, $0) }
        case .power(let a, let n):
            if !n.depends(on: x) {
                let da = d(a), hasInner = !da.isOne
                var result: [(Expr, Mistake)] = []
                if hasInner {
                    result.append((.multiply([n, .raise(a, n.lowered)]), Mistake(.chainRule, "Chain rule: multiply by the derivative of the inside \(a.inline).", weight: 3)))
                    result.append((.multiply([n, .raise(da, n.lowered)]), Mistake(.chainRule, "Chain rule: keep the inside \(a.inline) as it is and multiply by its derivative.", weight: 2)))
                    result.append((.power(da, n), Mistake(.chainRule, "Chain rule: the derivative of \(whole) is not the power of the derivative.", weight: 1)))
                }
                result += insideChanged(a) { .multiply([n, .raise($0, n.lowered)]) }
                let rule = "Power rule: $\\left(x^{n}\\right)^{\\prime}=nx^{n-1}$. "
                let sign = n.rational?.isNegative == true
                result += [
                    (.multiply([n, a.raisedWritten(n), da]), Mistake(.powerRule, rule + "The exponent goes down by one: \(whole) becomes \(Expr.raise(a, n.lowered).inline).", weight: 2)),
                    (.multiply([.raise(a, n.lowered), da]), Mistake(.powerRule, rule + "The old exponent \(n.inline) comes to the front.", weight: 2)),
                    (.multiply([n.lowered, .raise(a, n.lowered), da]), Mistake(.powerRule, rule + "The old exponent \(n.inline) comes to the front, not the new one.", weight: 1)),
                    (.multiply([n, .raise(a, .add([n, .one])), da]), Mistake(.powerRule, rule + (sign ? "One less than \(n.inline) is \(n.lowered.inline)." : "The exponent goes down by one, not up."), weight: 1)),
                    (.divide(.multiply([.raise(a, .add([n, .one])), da]), .add([n, .one])), Mistake(.differentiatedInstead, "This is the integral of \(whole), not its derivative.", weight: 1)),
                ]
                // x^{\frac{2}{3}} gets x^{\frac{1}{3}}
                if let value = n.rational, !value.isNegative, value < .one { result.append((.multiply([n, .raise(a, n.lowered.negated.neat), da]), Mistake(.powerRule, rule + "One less than \(n.inline) is \(n.lowered.inline).", weight: 2))) }
                if let value = n.rational, value.isNegative { result.append((.multiply([.negative(n), .raise(a, n.lowered), da]), Mistake(.powerRule, rule + "The exponent \(n.inline) brings a minus to the front.", weight: 1))) }
                return result + inside(a) { .multiply([n, .raise(a, n.lowered), $0]) }
            }
            if !a.depends(on: x) {
                let dn = d(n), log: [Expr] = a == .e ? [] : [.function(.ln, a)]
                var result: [(Expr, Mistake)] = []
                result += insideChanged(n) { .multiply([.power(a, $0)] + log) }
                if !dn.isOne { result.append((.multiply([self] + log), Mistake(.chainRule, "Chain rule: multiply by the derivative of the exponent \(n.inline).", weight: 3))) }
                if !log.isEmpty {
                    result.append((.multiply([self, dn]), Mistake(.exponentialDerivative, "The derivative of $a^{x}$ is $a^{x}\\ln a$, so the factor \(Expr.function(.ln, a).inline) is missing.", weight: 2)))
                    result.append((.divide(.multiply([self, dn]), log[0]), Mistake(.exponentialDerivative, "The derivative of $a^{x}$ is $a^{x}\\ln a$: multiply by \(log[0].inline), do not divide.", weight: 1)))
                }
                let rule = "The power rule needs the variable in the base. " + (a == .e ? "The derivative of $e^{x}$ is $e^{x}$ itself." : "The derivative of $a^{x}$ is $a^{x}\\ln a$.")
                result.append((.multiply([n, .power(a, n.lowered), dn]), Mistake(.exponentialDerivative, rule, weight: 2)))
                result.append((.multiply([n, .power(a, n.lowered)]), Mistake(.exponentialDerivative, rule, weight: 2)))
                result.append((.power(a, dn), Mistake(.exponentialDerivative, "The exponent \(n.inline) stays as it is.", weight: 1)))
                return result + inside(n) { .multiply([self] + log + [$0]) }
            }
            let advice = "Write it as \(Expr.power(.e, .multiply([n, .function(.ln, a)])).inline) first."
            return [
                (.multiply([n, .raise(a, n.lowered), d(a)]), Mistake(.exponentialDerivative, "The exponent of \(whole) is not constant, so the power rule does not apply. " + advice)),
                (.multiply([self, .function(.ln, a), d(n)]), Mistake(.exponentialDerivative, "The base of \(whole) is not constant. " + advice)),
            ]
        case .root(let a, let index):
            guard index == .two else { return Expr.power(a, .quotient(.one, index)).misdifferentiated(by: x) }
            let da = d(a)
            var result: [(Expr, Mistake)] = [
                (.divide(.multiply([.two, da]), self), Mistake(.powerRule, "$\\sqrt{x}$ is $x^{\\frac{1}{2}}$, so its derivative is $\\frac{1}{2\\sqrt{x}}$: the $2$ goes below.", weight: 1)),
                (.divide(da, self), Mistake(.powerRule, "$\\sqrt{x}$ is $x^{\\frac{1}{2}}$, so its derivative is $\\frac{1}{2\\sqrt{x}}$: the factor $\\frac{1}{2}$ is missing.", weight: 1)),
                (.multiply([.quotient(.one, .two), self, da]), Mistake(.powerRule, "$\\sqrt{x}$ is $x^{\\frac{1}{2}}$, so its derivative is $\\frac{1}{2\\sqrt{x}}$: the root goes below.", weight: 1)),
            ]
            if !da.isOne {
                result.append((.divide(.one, .multiply([.two, self])), Mistake(.chainRule, "Chain rule: multiply by the derivative of the inside \(a.inline).", weight: 3)))
                result.append((.root(da, index: .two), Mistake(.chainRule, "The derivative of a root is not the root of the derivative.", weight: 1)))
                result.append((.divide(.one, .multiply([.two, .root(da, index: .two)])), Mistake(.chainRule, "Chain rule: keep the inside \(a.inline) and multiply by its derivative.")))
            }
            return result + insideChanged(a) { .divide(.one, .multiply([.two, .sqrt($0)])) } + inside(a) { .divide($0, .multiply([.two, self])) }
        case .integral(let a, let t, let from?, let to?) where t != x && !a.depends(on: x) && !from.depends(on: x):
            let end = a.replacing(t, with: to), du = d(to), rule = "$\\frac{d}{d\(x)}\\int_{a}^{\(x)}f(t)\\,dt=f(\(x))$"
            var result: [(Expr, Mistake)] = [
                (.add([.multiply([end, du]), .negative(a.replacing(t, with: from))]), Mistake(.derivative, "The lower bound \(from.inline) is a constant, so nothing comes from it: \(rule).", weight: 2)),
                (.multiply([a.differentiated(by: t).replacing(t, with: to), du]), Mistake(.derivative, "The function in the integral stays as it is: \(rule).", weight: 3)),
                (.multiply([.negative(end), du]), Mistake(.wrongSign, "The minus belongs to a lower bound that changes. Here it is the upper one: \(rule).", weight: 1)),
            ]
            if !du.isOne { result.append((end, Mistake(.chainRule, "Chain rule: the upper bound \(to.inline) also brings its derivative as a factor.", weight: 3))) }
            return result
        case .function(let name, let u):
            guard let slope = Expr.slope(of: name, at: u) else { return [] }
            let du = d(u), kind: MistakeKind = name.isTrigonometric || name.isInverseTrigonometric ? .trigDerivative : name == .ln || name == .log ? .logDerivative : name == .exp ? .exponentialDerivative : .derivative
            let x0 = Expr.variable("x"), plain = Expr.slope(of: name, at: x0) ?? .zero
            let fact = "The derivative of \(Expr.function(name, x0).inline) is \(plain.inline)"
            var result: [(Expr, Mistake)] = []
            if !du.isOne {
                result.append((slope, Mistake(.chainRule, "Chain rule: multiply by the derivative of the inside \(u.inline).", weight: 3)))
                result.append((Expr.slope(of: name, at: du) ?? .undefined, Mistake(.chainRule, "Chain rule: keep the inside \(u.inline) and multiply by its derivative.", weight: 1)))
                result.append((du, Mistake(.chainRule, "Chain rule: only the inside \(u.inline) was differentiated, but \(whole) needs the derivative of the outside as well.", weight: 1)))
            }
            result += insideChanged(u) { Expr.slope(of: name, at: $0) ?? .undefined }
            result.append((.multiply([.negative(slope), du]), Mistake(kind, fact + (slope.unsigned.isNegative ? ", with a minus." : ", without a minus."), weight: slope.unsigned.isNegative ? 2 : kind == .trigDerivative ? 1 : 0)))
            var others: [Expr] = []
            switch name {
            case .tan: others = [.function(.sec, u), .function(.cot, u), .quotient(.one, .function(.cos, u)), .multiply([.function(.sec, u), .function(.tan, u)]), .quotient(.one, .one + .power(u, .two))]
            case .sec: others = [.power(.function(.tan, u), .two), .power(.function(.sec, u), .two), .function(.tan, u)]
            case .cot: others = [.power(.function(.sec, u), .two), .function(.csc, u).negated]
            case .csc: others = [.power(.function(.cot, u), .two).negated, .multiply([.function(.sec, u), .function(.tan, u)])]
            case .ln: others = [.function(.exp, u), .quotient(.one, .function(.ln, u)), .one / .power(u, .two)]
            case .log: others = [.quotient(.one, u)]
            case .arcsin: others = [.quotient(.one, .sqrt(.one + .power(u, .two))), .quotient(.one, .one - .power(u, .two)), .function(.arccos, u), .power(.function(.cos, u), .minusOne)]
            case .arctan: others = [.quotient(.one, .sqrt(.one + .power(u, .two))), .quotient(.one, .one - .power(u, .two)), .power(.function(.sec, u), .minusOne * 2)]
            case .sin, .cos: others = [.function(.tan, u)]
            default: break
            }
            for other in others { result.append((.multiply([other, du]), Mistake(kind, fact + ".", weight: 1))) }
            if name == .log { result.append((.divide(du, .multiply([u, .function(.log, .number(10))])), Mistake(kind, fact + "."))) }
            return result + inside(u) { .multiply([slope, $0]) }
        case .log(let base, let u):
            let fact = "The derivative of $\\log_{b}x$ is $\\frac{1}{x\\ln b}$"
            return [
                (.divide(d(u), u), Mistake(.logDerivative, fact + ", so \(Expr.function(.ln, base).inline) is missing below.", weight: 2)),
                (.divide(.multiply([d(u), .function(.ln, base)]), u), Mistake(.logDerivative, fact + ": \(Expr.function(.ln, base).inline) goes below.", weight: 1)),
            ] + inside(u) { .divide($0, .multiply([u, .function(.ln, base)])) }
        case .apply(let name, let primes, let arguments) where arguments.count == 1 && arguments[0] != .variable(x):
            return [(.apply(name, primes: primes + 1, arguments), Mistake(.chainRule, "Chain rule: multiply by the derivative of the inside \(arguments[0].inline).", weight: 2))]
        default: return []
        }
    }

    /// `y^{2}` when differentiating by x: it is a constant.
    private func constantSlips(_ x: String) -> [(Expr, Mistake)] {
        if isZero || rational == nil && name == nil && variables.isEmpty { return [] }
        let hint = variables.isEmpty ? "The derivative of the constant \(inline) is $0$." : "\(inline) does not depend on $\(x)$, so its derivative is $0$."
        let own = variables.sorted().map { differentiated(by: $0) }.filter { !$0.isUndefined && $0 != .one }
        return [(self, Mistake(.constantRule, hint)), (.one, Mistake(.constantRule, hint, weight: -1))] + own.map { ($0, Mistake(.constantRule, hint, weight: 1)) }
    }

    /// `self^n` as it stands, also for an exponent of 0 or 1.
    private func raisedWritten(_ n: Expr) -> Expr { .power(self, n) }
}

private func * (a: Expr, n: Int) -> Expr { Expr((a.rational ?? .one) * Rational(n)) }
