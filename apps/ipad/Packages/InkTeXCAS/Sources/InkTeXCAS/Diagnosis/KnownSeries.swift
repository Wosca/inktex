import Foundation

/// The function behind a power series that is given: `e^{2x}` for `1+2x+\frac{(2x)^{2}}{2!}+\cdots`
struct KnownSeries {
    enum Kind { case geometric, geometricSlope, exponential, sine, cosine, hyperbolicSine, hyperbolicCosine, logarithm, arctangent }
    let kind: Kind
    let function: Expr
    private let own: [Complex]

    /// - Parameter own: The coefficients, as far as they are known.
    init?(_ own: [Complex], _ base: Expr) {
        let places = own.indices.filter { own[$0].size > 1e-14 }
        guard places.count > 2, own.allSatisfy({ abs($0.im) < 1e-14 }), case let i = places[0], case let m = places[1] - i else { return nil }
        self.own = own
        let a = own[i].re, r = own[i + m].re / a
        func power(_ k: Int) -> Expr { Expr.raise(base, Expr(k)) }
        /// `\frac{x}{2}` rather than `\frac{1}{2}x`
        func inner(_ factor: Double, _ k: Int) -> Expr {
            let (isNegative, size) = Solver.written(factor).unsigned
            var result = Expr.multiply([size, power(k)])
            if case .quotient(let p, let q) = size { result = .quotient(.multiply([p, power(k)]), q) }
            return isNegative ? .negative(result) : result
        }
        func oneMinus(_ factor: Double, _ k: Int) -> Expr { factor < 0 ? .one + inner(-factor, k) : .one - inner(factor, k) }
        /// Whether every coefficient is the one before it, multiplied by `r` and what `step` says for its number.
        func follows(_ step: (Double) -> Double) -> Bool {
            var value = a
            for k in own.indices where k >= i {
                guard (k - i) % m == 0 else { if own[k].size > 1e-14 { return false } else { continue } }
                if k > i { value *= r * step(Double((k - i) / m)) / step(1) }
                guard CoefficientDiagnosis.isSame(own[k], Complex(value)) else { return false }
            }
            return true
        }
        func whole(_ factor: Double, _ k: Int, _ f: Expr) -> Expr {
            let front = inner(factor, k)
            return front.isOne ? f : f.isOne ? front : front == .minusOne ? .negative(f) : front * f
        }
        let half = m / 2, isPaired = m % 2 == 0, wave = sqrt(abs(2 * r)), odd = sqrt(abs(6 * r)), arc = sqrt(abs(3 * r))
        if follows({ _ in 1 }) {
            (kind, function) = (.geometric, .quotient(whole(a, i, .one), oneMinus(r, m)))
        } else if follows({ 1 / $0 }) {
            (kind, function) = (.exponential, whole(a, i, .power(.e, inner(r, m))))
        } else if follows({ 1 / ($0 + 1) }), i >= m {
            (kind, function) = (.exponential, whole(a / (2 * r), i - m, .power(.e, inner(2 * r, m)) - .one))
        } else if follows({ ($0 + 1) / $0 }) {
            (kind, function) = (.geometricSlope, .quotient(whole(a, i, .one), .power(oneMinus(r / 2, m), .two)))
        } else if follows({ $0 / ($0 + 1) }), i >= m {
            (kind, function) = (.logarithm, whole(-a / (2 * r), i - m, .function(.ln, oneMinus(2 * r, m))))
        } else if isPaired, follows({ 1 / (2 * $0 * (2 * $0 - 1)) }) {
            (kind, function) = (r < 0 ? .cosine : .hyperbolicCosine, whole(a, i, .function(r < 0 ? .cos : .cosh, inner(wave, half))))
        } else if isPaired, i >= half, follows({ 1 / (2 * $0 * (2 * $0 + 1)) }) {
            (kind, function) = (r < 0 ? .sine : .hyperbolicSine, whole(a / odd, i - half, .function(r < 0 ? .sin : .sinh, inner(odd, half))))
        } else if isPaired, i >= half, r < 0, follows({ (2 * $0 - 1) / (2 * $0 + 1) }) {
            (kind, function) = (.arctangent, whole(a / arc, i - half, .function(.arctan, inner(arc, half))))
        } else { return nil }
    }

    /// Whether `f` is a function of the same kind, only with another argument or factor.
    private func isLike(_ f: Expr) -> Bool {
        f.contains { node in
            switch (kind, node) {
            case (.exponential, .function(.exp, _)), (.exponential, .power(.e, _)), (.sine, .function(.sin, _)), (.cosine, .function(.cos, _)), (.hyperbolicSine, .function(.sinh, _)), (.hyperbolicCosine, .function(.cosh, _)), (.logarithm, .function(.ln, _)), (.arctangent, .function(.arctan, _)): return true
            default: return false
            }
        }
    }

    /// `e^{u}` and its series
    private var rule: (name: String, start: String)? {
        switch kind {
        case .exponential: return ("e^{u}", "1+u+\\frac{u^{2}}{2!}+\\cdots")
        case .sine: return ("\\sin u", "u-\\frac{u^{3}}{3!}+\\cdots")
        case .cosine: return ("\\cos u", "1-\\frac{u^{2}}{2!}+\\cdots")
        case .hyperbolicSine: return ("\\sinh u", "u+\\frac{u^{3}}{3!}+\\cdots")
        case .hyperbolicCosine: return ("\\cosh u", "1+\\frac{u^{2}}{2!}+\\cdots")
        case .logarithm: return ("\\ln(1+u)", "u-\\frac{u^{2}}{2}+\\cdots")
        case .arctangent: return ("\\arctan u", "u-\\frac{u^{3}}{3}+\\cdots")
        case .geometric, .geometricSlope: return nil
        }
    }

    /// Why this is not the series of `f`, which has other coefficients.
    func mistake(_ f: Expr, _ other: [Complex]) -> Mistake {
        if let sign = onlySigns(f, other) { return sign }
        if isLike(f), let rule { return Mistake(.series, "Compare the terms with $\(rule.name)=\(rule.start)$. What stands for $u$ here, and is there a factor in front?", weight: 6) }
        return Mistake(.series, hint, weight: 6)
    }

    /// The signs alternate in one of the two series and not in the other one, and nothing else differs.
    func onlySigns(_ f: Expr, _ other: [Complex]) -> Mistake? {
        let places = own.indices.filter { $0 < other.count && (own[$0].size > 1e-14 || other[$0].size > 1e-14) }
        guard places.allSatisfy({ CoefficientDiagnosis.isSame(Complex(own[$0].size), Complex(other[$0].size)) }) else { return nil }
        func signs(_ c: [Complex], _ isAlternating: Bool) -> Bool { zip(places, places.dropFirst()).allSatisfy { (c[$0].re * c[$1].re < 0) == isAlternating } }
        if signs(own, true), signs(other, false) { return Mistake(.wrongSign, "The signs alternate here, but not in the series of \(f.inline).", weight: 6) }
        if signs(own, false), signs(other, true) { return Mistake(.wrongSign, "The signs do not alternate here, but they do in the series of \(f.inline).", weight: 6) }
        return nil
    }

    private var hint: String {
        switch kind {
        case .geometric: return "Every term is the one before times the same factor, so this is a geometric series. Its sum is $\\frac{a}{1-r}$."
        case .geometricSlope: return "The numbers $1, 2, 3$ in front come from a derivative: differentiate the geometric series term by term."
        case .exponential: return "The factorials in the denominator belong to an exponential function."
        case .sine: return "The factorials of odd numbers, with signs that alternate, belong to a sine."
        case .cosine: return "The factorials of even numbers, with signs that alternate, belong to a cosine."
        case .hyperbolicSine: return "The factorials of odd numbers, without a change of sign, belong to a hyperbolic sine."
        case .hyperbolicCosine: return "The factorials of even numbers, without a change of sign, belong to a hyperbolic cosine."
        case .logarithm: return "The denominators $1, 2, 3$ without factorials belong to a logarithm."
        case .arctangent: return "Odd numbers without factorials in the denominator, with signs that alternate, belong to an arctangent."
        }
    }
}
