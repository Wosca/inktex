import Foundation

/// A circle, its centre and its radius: `M(-2|1)` and `r = 3` for `(x+2)^{2}+(y-1)^{2} = 9`, and the way back
extension Judge {
    private struct Circle {
        var center: [Rational]
        var square: Rational
    }

    private func circle(_ chain: Chain) -> Circle? {
        guard chain.isEquation, chain.exprs.count == 2, chain.variables == ["x", "y"], case let gap = chain.exprs[0] - chain.exprs[1], let form = algebra.form(gap), form.isPolynomial else { return nil }
        let zero: [String: Expr] = ["x": .zero, "y": .zero]
        func number(_ e: Expr) -> Rational? { algebra.form(e)?.constant }
        let (dx, dy) = (gap.differentiated(by: "x"), gap.differentiated(by: "y"))
        guard let a = number(dx.differentiated(by: "x")), let b = number(dy.differentiated(by: "y")), a == b, !a.isZero, number(dx.differentiated(by: "y"))?.isZero == true, let p = number(dx.replacing(zero)), let q = number(dy.replacing(zero)), let rest = number(gap.replacing(zero)) else { return nil }
        guard let x = (-p).divided(by: a), let y = (-q).divided(by: a), let half = (Rational(2) * rest).divided(by: a), case let square = x * x + y * y - half, square > .zero else { return nil }
        return Circle(center: [x, y], square: square)
    }

    /// `(x+2)^{2}` is zero for `x = -2`
    private func zeros(_ center: [Rational]) -> String {
        zip(center, ["x", "y"]).filter { !$0.0.isZero }.map { "$(\($1)\($0.isNegative ? "+" : "-")\($0.magnitude))^{2}$ is zero for $\($1)=\($0)$" }.joined(separator: ", and ")
    }

    /// `M(-2|1)` or `r = 3` below the equation of the circle
    func partsOfCircle(_ chain: Chain, _ first: Expr, _ before: Derivation) -> [KnownValue] {
        guard let name = chain.left?.expr.name, ["M", "C", "Z", "r", "R"].contains(name) else { return [] }
        let lines = before.known + [before.origin, before.claim?.written].compactMap { $0?.chain } + [before.conic].compactMap { $0 }
        guard let circle = lines.reversed().first(where: { $0.isEquation && $0.exprs.count == 2 && $0.variables == ["x", "y"] }).flatMap(circle) else { return [] }
        let square = Expr(circle.square)
        if name == "r" || name == "R" {
            let slips = [KnownValue.Slip(square, .coordinates, "This is $r^{2}$. The radius is its square root."), .init(tidy(square / Expr(2)), .coordinates, "The right side is $r^{2}$: take its square root, not half of it.")]
            return [KnownValue(right: tidy(.sqrt(square)), way: .sqrt(square), slips: slips, isGuess: true, isNamed: true)]
        }
        guard case .matrix = first else { return [] }
        func point(_ x: Rational, _ y: Rational) -> Expr { .matrix([[Expr(x)], [Expr(y)]]) }
        let (x, y) = (circle.center[0], circle.center[1]), right = point(x, y)
        let slips = [point(-x, -y), point(-x, y), point(x, -y)].filter { $0 != right }.map { KnownValue.Slip($0, .coordinates, "Look where the squares are zero: \(zeros(circle.center)).") }
        return [KnownValue(right: right, slips: slips, isGuess: true, isNamed: true)]
    }

    /// `(x-1)^{2}+(y+2)^{2} = 9` below `M(1|-2)` and `r = 3`
    func circleAround(_ chain: Chain, _ before: Derivation) -> Finding? {
        guard case let spots = before.spots.filter({ $0.place.count == 2 }), !spots.isEmpty, let own = circle(chain) else { return nil }
        let centers = spots.filter { ["M", "C", "Z"].contains($0.name) }, center = centers.count == 1 ? centers[0] : spots.count == 1 ? spots[0] : nil
        guard let center, case let place = center.place.compactMap({ algebra.form($0)?.constant }), place.count == 2 else { return nil }
        var square = ["r", "R"].lazyCompactMap { before.scope.values[$0] ?? before.found[$0] }.first.flatMap { algebra.form(.power($0, Expr(2)))?.constant }
        if square == nil, spots.count == 2, let other = spots.first(where: { $0 != center }) { square = algebra.form(.power(other.place[0] - center.place[0], Expr(2)) + .power(other.place[1] - center.place[1], Expr(2)))?.constant }
        guard let square else { return nil }
        if own.center == place, own.square == square { return .correct() }
        func part(_ x: String, _ a: Rational) -> String { a.isZero ? "\(x)^{2}" : "(\(x)\(a.isNegative ? "+" : "-")\(a.magnitude))^{2}" }
        let right = part("x", place[0]) + "+" + part("y", place[1]) + "=\(square)", title = center.name.map { "$\($0)$" } ?? "the centre"
        if own.center != place, zip(own.center, place).allSatisfy({ $0.magnitude == $1.magnitude }) {
            return .wrong(Mistake(.coordinates, "The squares have to be zero at \(title). Here \(zeros(own.center)).", weight: 7), correction: right)
        }
        guard own.center == place, own.square * own.square == square || own.square * own.square == Rational(4) * square else { return nil }
        return .wrong(Mistake(.coordinates, "The right side is $r^{2}$, the square of the radius.", weight: 7), correction: right)
    }
}
