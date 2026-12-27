import Foundation

/// `a = 5`, `b = 3`, `c = 4` and `e = \frac{4}{5}` for `\frac{x^{2}}{25}+\frac{y^{2}}{9} = 1`, and the same for a hyperbola
extension Judge {
    func partsOfConic(_ chain: Chain, _ before: Derivation) -> [KnownValue] {
        guard let name = chain.left?.expr.name, ["a", "b", "c", "e", "\\varepsilon"].contains(name) else { return [] }
        let lines = before.known + [before.origin, before.claim?.written].compactMap { $0?.chain } + [before.conic].compactMap { $0 }
        guard let line = lines.reversed().first(where: { $0.isEquation && $0.exprs.count == 2 && $0.variables == ["x", "y"] }), let (p, q) = squaresOfAxes(line) else { return [] }
        let isEllipse = p > .zero && q > .zero, long = isEllipse ? max(p, q) : max(p, q), short = isEllipse ? min(p, q) : -min(p, q)
        let focus = isEllipse ? long - short : long + short, wrong = isEllipse ? long + short : max(long, short) - min(long, short), rule = isEllipse ? "$c^{2}=a^{2}-b^{2}$ for an ellipse" : "$c^{2}=a^{2}+b^{2}$ for a hyperbola"
        func root(_ value: Rational) -> Expr { tidy(.sqrt(Expr(value))) }
        func squared(_ letter: String) -> String { "This is $\(letter)^{2}$. The root is still missing." }
        switch name {
        case "a": return [KnownValue(right: root(long), slips: [.init(Expr(long), .coordinates, squared("a"))], isGuess: true, isNamed: true)] + (isEllipse ? [KnownValue(right: root(short), isGuess: true)] : [])
        case "b": return [KnownValue(right: root(short), slips: [.init(Expr(short), .coordinates, squared("b"))], isGuess: true, isNamed: true)] + (isEllipse ? [KnownValue(right: root(long), isGuess: true)] : [])
        case "c": return [KnownValue(right: root(focus), slips: [.init(root(wrong), .coordinates, "It is \(rule)."), .init(Expr(focus), .coordinates, squared("c"))], isGuess: true, isNamed: true)]
        default: return [KnownValue(right: root(focus) / root(long), slips: [.init(root(long) / root(focus), .invertedWrongFraction, "This is upside down: $\(name)=\\frac{c}{a}$ is \(isEllipse ? "less" : "greater") than $1$ for \(isEllipse ? "an ellipse" : "a hyperbola").")], isGuess: true, isNamed: true)]
        }
    }

    /// 25 and 9 for `\frac{x^{2}}{25}+\frac{y^{2}}{9} = 1`, 25 and -9 with a minus
    private func squaresOfAxes(_ chain: Chain) -> (Rational, Rational)? {
        let gap = chain.exprs[0] - chain.exprs[1], zero: [String: Expr] = ["x": .zero, "y": .zero], (dx, dy) = (gap.differentiated(by: "x"), gap.differentiated(by: "y"))
        func number(_ e: Expr) -> Rational? { algebra.form(e)?.constant }
        guard algebra.form(gap)?.isPolynomial == true, let a = number(dx.differentiated(by: "x")), let b = number(dy.differentiated(by: "y")), number(dx.differentiated(by: "y"))?.isZero == true, a != b, let p = number(dx.replacing(zero)), let q = number(dy.replacing(zero)),
              let x = (-p).divided(by: a), let y = (-q).divided(by: b), let rest = number(gap.replacing(["x": Expr(x), "y": Expr(y)])), let long = (Rational(-2) * rest).divided(by: a), let short = (Rational(-2) * rest).divided(by: b), long > .zero || short > .zero, !long.isZero, !short.isZero else { return nil }
        return (long, short)
    }
}
