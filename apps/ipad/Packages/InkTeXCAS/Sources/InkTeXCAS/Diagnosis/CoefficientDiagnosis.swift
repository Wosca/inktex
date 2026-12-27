import Foundation

/// Slips in a power series: `\sin x = x-\frac{x^{3}}{3}+\cdots`
struct CoefficientDiagnosis {
    /// The function, the letter, and the point around which it is expanded.
    let f: Expr
    let x: String
    var center = Expr.zero
    /// The right coefficients.
    let right: [Complex]

    static func isSame(_ a: Complex, _ b: Complex) -> Bool { (a - b).size <= 1e-8 * max(a.size, b.size) + 1e-14 }

    /// The first power up to `last` for which the coefficients differ.
    func gap(_ own: [Complex], upTo last: Int) -> Int? { (0...last).first { $0 < own.count && $0 < right.count && !Self.isSame(own[$0], right[$0]) } }

    /// What is wrong with the coefficient `own` of the power `k`.
    func mistake(_ own: Complex, _ k: Int) -> Mistake {
        let wanted = right[k], power = "$" + (k == 1 ? base.latex : Expr.power(base, Expr(k)).latex) + "$", factorial = (1...max(1, k)).reduce(1.0) { $0 * Double($1) }
        func isTimes(_ factor: Double) -> Bool { Self.isSame(own, wanted * Complex(factor)) }
        guard k > 0 else { return Mistake(.series, "For $\(x)=\(center.latex)$ the function is \(Self.written(wanted).inline), but here it is \(Self.written(own).inline).", weight: 5) }
        if wanted.size < 1e-14 {
            let others = right.indices.filter { right[$0].size > 1e-14 }, isEven = others.allSatisfy { $0 % 2 == 0 }, isOdd = others.allSatisfy { $0 % 2 == 1 }
            return Mistake(.series, "There is no term with \(power) here" + (center.isZero && (isEven || isOdd) && others.count > 1 ? ": \(f.inline) only has \(isEven ? "even" : "odd") powers." : "."), weight: 5)
        }
        if own.size < 1e-14 { return Mistake(.series, "The term with \(power) is missing.", weight: 5) }
        if isTimes(-1) { return Mistake(.wrongSign, "Check the sign of the term with \(power)." + (isAlternating ? " The signs alternate in this series." : ""), weight: 6) }
        if k > 1, let (inner, factor) = scale, Self.isSame(own * Complex(pow(factor, Double(k - 1))), wanted) || Self.isSame(own * Complex(pow(factor, Double(k))), wanted) {
            return Mistake(.series, "The power belongs to all of \(inner.inline): \(Expr.power(inner, Expr(k)).inline), not only to \(Expr.variable(x).inline).", weight: 6)
        }
        if k > 1, isTimes(factorial) { return Mistake(.series, "The coefficient of \(power) is the \(Self.ordinal(k)) derivative at \(center.inline), divided by $\(k)!$. Here the division is missing.", weight: 6) }
        if k > 2, k < 19, hasFactorials, isTimes(factorial / Double(k)) { return Mistake(.series, "The term with \(power) is divided by $\(k)!=\(Int(factorial))$, not by $\(k)$.", weight: 6) }
        if k > 2, !hasFactorials, isTimes(Double(k) / factorial) { return Mistake(.series, "In this series, \(power) is divided by $\(k)$, not by $\(k)!$.", weight: 6) }
        if k > 1, !hasFactorials, isTimes(1 / factorial) { return Mistake(.series, "There are no factorials in this series.", weight: 5) }
        return Mistake(.series, "The coefficient of \(power) should be \(Self.written(wanted).inline), not \(Self.written(own).inline).", weight: 4)
    }

    private var base: Expr { center.isZero ? .variable(x) : (.variable(x) - center).neat }

    private static func ordinal(_ k: Int) -> String { k < 7 ? ["", "first", "second", "third", "fourth", "fifth", "sixth"][k] : "$\(k)$th" }

    var isAlternating: Bool {
        let signs = right.filter { $0.size > 1e-14 }.prefix(5).map { $0.re > 0 }
        return signs.count > 2 && zip(signs, signs.dropFirst()).allSatisfy { $0 != $1 }
    }

    /// The series of `e^{x}`, `\sin x`, `\cosh x` have factorials in them. That of `\ln(1+x)` has none.
    private var hasFactorials: Bool {
        f.contains { node in
            switch node {
            case .function(let name, let u): return [.exp, .sin, .cos, .sinh, .cosh].contains(name) && u.depends(on: x)
            case .power(_, let n): return n.depends(on: x)
            default: return false
            }
        }
    }

    /// The `2x` in `e^{2x}`
    private var scale: (Expr, Double)? {
        guard center.isZero else { return nil }
        var found: (Expr, Double)?
        f.visit { node in
            guard found == nil, node.depends(on: x), node != .variable(x), node.size(limit: 12) < 12 else { return }
            var top = node
            if case .quotient(let p, _) = node { top = p }
            let factor = node.number([x: 1])
            if top.factors.contains(.variable(x)), factor.isFinite, abs(factor) != 1, factor != 0, abs(node.number([x: 2]) - 2 * factor) < 1e-12 { found = (node, factor) }
        }
        return found
    }

    static func written(_ z: Complex) -> Expr {
        if abs(z.im) < 1e-12 { return Solver.written(z.re) }
        let size = Expr.multiply([Solver.written(z.im), .i])
        return abs(z.re) < 1e-12 ? size : Solver.written(z.re) + size
    }

    /// The right terms up to the power `last`, with factorials if `likeFactorials` and the series is of that kind.
    func corrected(upTo last: Int, likeFactorials: Bool, ending: String?) -> String? {
        guard last < 10, last < right.count, right.allSatisfy({ abs($0.im) < 1e-14 }) else { return nil }
        var result: [Expr] = [], factorial = 1.0
        for k in 0...last {
            if k > 1 { factorial *= Double(k) }
            guard right[k].size > 1e-14 else { continue }
            let power = Expr.raise(base, Expr(k)), above = right[k].re * factorial
            // \frac{8x^{3}}{3!} for \frac{(2x)^{3}}{3!}, but x^{2} rather than \frac{2x^{2}}{2!}
            let root = pow(abs(above), 1 / Double(k)), isPower = abs(root - root.rounded()) < 1e-7
            if likeFactorials, hasFactorials, k > 1, isPower, abs(above) < 1e6 {
                let count = Int(clamped: above.rounded()), term = Expr.quotient(.multiply([Expr(abs(count)), power]), .function(.factorial, Expr(k)))
                result.append(count < 0 ? .negative(term) : term)
            } else {
                let (isNegative, size) = Solver.written(right[k].re).unsigned
                guard abs(size.number() - abs(right[k].re)) < 1e-9 * max(1, right[k].size) else { return nil }
                var term = Expr.multiply([size, power])
                if k > 0, case .quotient(let p, let q) = size { term = .quotient(.multiply([p, power]), q) }
                result.append(isNegative ? .negative(term) : term)
            }
        }
        return result.isEmpty ? nil : Expr.total(result).latex + (ending.map { "+" + $0 } ?? "")
    }
}
