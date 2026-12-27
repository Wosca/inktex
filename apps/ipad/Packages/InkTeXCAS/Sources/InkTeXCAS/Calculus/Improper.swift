import Foundation

/// A place between the bounds of an integral, or at one of them, where the area has no finite value.
struct Pole: Equatable {
    var x: String
    var at: Double
    /// Between the bounds rather than at one of them.
    var isInside: Bool
    var isEndless: Bool { at.isInfinite }
    /// The sign of the area next to it, if it is the same on both sides.
    var sign: Int?
    /// `\frac{1}{x}` goes to 0 for large x, only too slowly.
    var vanishes = false
}

extension Expr {
    /// Where a definite integral in this expression diverges, if that is plain: `\int_{-1}^{1}\frac{1}{x^{2}}\,dx` at 0.
    var divergence: (integrand: Expr, pole: Pole)? {
        if case .integral(let a, let x, let from?, let to?) = self { return a.pole(x, from, to).map { (a, $0) } }
        for child in children { if let found = child.divergence { return found } }
        return nil
    }

    /// `\int_{2}^{\infty}\frac{1}{x\ln x}\,dx`: the antiderivative grows for ever.
    func endlessArea(_ algebra: Algebra) -> (integrand: Expr, pole: Pole)? {
        guard case .integral(let a, let x, let from?, let to?) = self, from.isInfinite != to.isInfinite, !a.hasUnknownFunction, !a.usesCalculus, case let bound = from.isInfinite ? from : to,
              let f = a.antiderivative(by: x, algebra), let value = f.exactLimit(by: x, to: bound, side: 0, algebra), value.isInfinite else { return nil }
        return (a, Pole(x: x, at: bound == .infinity ? .infinity : -.infinity, isInside: false, sign: value == bound ? 1 : -1, vanishes: a.exactLimit(by: x, to: bound, side: 0, algebra)?.isZero == true))
    }

    private func pole(_ x: String, _ from: Expr, _ to: Expr) -> Pole? {
        guard variables == [x], !isComplex, !hasUnknownFunction, !usesCalculus, from.variables.isEmpty, to.variables.isEmpty, size(limit: 200) < 200 else { return nil }
        func bound(_ e: Expr) -> Double { e == .infinity ? .infinity : e == .negative(.infinity) ? -.infinity : e.number() }
        var (a, b) = (bound(from), bound(to))
        if a > b { swap(&a, &b) }
        guard !a.isNaN, !b.isNaN, a < b else { return nil }
        let isBounded = a.isFinite && b.isFinite
        for source in sources(x) {
            for root in Scan.run(source, x, Env()).roots where root > a - 1e-9 && root < b + 1e-9 {
                // How fast it grows on the way there: like h^{-s}. From s = 1 on there is no area.
                var signs: [Double] = [], isSimple = true
                for side in [-1.0, 1] where side < 0 ? root > a + 1e-6 : root < b - 1e-6 {
                    let near = number([x: root + side * 1e-7]), far = number([x: root + side * 1e-4])
                    guard near.isFinite, far.isFinite, far != 0, near != 0 else { continue }
                    if abs(near / far) > 933 { signs.append(near < 0 ? -1 : 1) }
                    if abs(near / far) > 1100 { isSimple = false }
                }
                // \int_{-\infty}^{\infty}\frac{\cos x}{x}\,dx = 0 is a principal value.
                guard let sign = signs.first, isBounded || !isSimple else { continue }
                return Pole(x: x, at: root, isInside: root > a + 1e-6 && root < b - 1e-6, sign: signs.allSatisfy { $0 == sign } ? Int(sign) : nil)
            }
        }
        return isBounded ? nil : tail(x, a, b)
    }

    /// `\int_{1}^{\infty}\frac{1}{x}\,dx`: from there on it goes to 0 like `\frac{1}{x}` or more slowly.
    private func tail(_ x: String, _ a: Double, _ b: Double) -> Pole? {
        // \int_{-\infty}^{\infty}\frac{x}{1+x^{2}}\,dx = 0 is a principal value.
        guard a.isFinite != b.isFinite, !hasWaves else { return nil }
        let side = b.isFinite ? -1.0 : 1, values = [1e4, 1e6, 1e8].map { number([x: side * $0]) }, sizes = values.map { abs($0) }
        guard !values.contains(where: \.isNaN), values.allSatisfy({ $0 != 0 && ($0 > 0) == (values[0] > 0) }) else { return nil }
        guard sizes[2].isInfinite || sizes[2] * 100 > sizes[1] * (1 - 1e-4) && sizes[1] * 100 > sizes[0] * (1 - 1e-2) else { return nil }
        return Pole(x: x, at: side * .infinity, isInside: false, sign: values[0] > 0 ? 1 : -1, vanishes: sizes[2] < sizes[1] * 0.9)
    }

    private var hasWaves: Bool { contains { if case .function(let name, _) = $0 { return name.isTrigonometric } else { return false } } }

    /// The parts whose zeros may be poles.
    private func sources(_ x: String) -> [Expr] {
        var result: [Expr] = []
        func add(_ e: Expr) {
            for factor in e.factors where factor.depends(on: x) {
                if case .power(let base, _) = factor { add(base) } else if case .root(let base, _) = factor { add(base) } else if !result.contains(factor), result.count < 6 { result.append(factor) }
            }
        }
        visit { node in
            switch node {
            case .quotient(_, let b): add(b)
            case .power(let base, let n) where n.unsigned.isNegative: add(base)
            case .function(let name, let u) where [.tan, .sec].contains(name): add(.function(.cos, u))
            case .function(let name, let u) where [.cot, .csc].contains(name): add(.function(.sin, u))
            default: break
            }
        }
        return result
    }
}

extension Identity {
    /// `\int_{1}^{\infty}\frac{1}{x^{2}}\,dx = \infty`, although this area is a number
    func tooMuch(_ old: Expr, _ new: Expr) -> Verdict? {
        guard new.isInfinite, case .integral(let a, let x, let from?, let to?) = old.unsigned.1, old.variables.isEmpty, !old.hasUnknownFunction, let value = result(old), !value.isInfinite, value.number().isFinite else { return nil }
        let hint = from.isInfinite || to.isInfinite ? "This integral is a finite number: \(a.inline) goes to $0$ fast enough for large $\(x)$." : "This integral is a finite number: \(a.inline) grows only slowly near the bound."
        return .different(Diagnosis(mistake: Mistake(.integral, hint, weight: 6), right: value))
    }

    /// An integral across a pole has no value, whatever an antiderivative gives at the bounds.
    func diverging(_ old: Expr, _ new: Expr) -> Verdict? {
        guard old.hasLongSum, let (integrand, pole) = old.divergence ?? old.endlessArea(algebra) else { return nil }
        if new == .quotient(.one, .zero) { return .equal }
        var new = new
        if let (a, x, to, side) = new.asLimit, let value = a.exactLimit(by: x, to: to, side: side, algebra), value.isInfinite { new = value }
        if new.isInfinite {
            guard case .integral = old, let sign = pole.sign else { return .unknown }
            return (sign > 0) == !new.unsigned.isNegative ? .equal : .unknown
        }
        if new.hasLongSum || new.contains(where: { if case .limit = $0 { return true } else { return false } }) { return algebra.form(old) == algebra.form(new) && algebra.form(old) != nil ? .equal : .unknown }
        let at = Solver.written(pole.at), place = "$\(pole.x)=\((algebra.form(at).map(algebra.expr) ?? at).latex)$"
        let hint = pole.isEndless ? "\(integrand.inline) \(pole.vanishes ? "goes to $0$ too slowly" : "does not go to $0$") as $\(pole.x)\\to \(pole.at < 0 ? "-" : "")\\infty$. So this integral has no finite value." : pole.isInside ? "\(integrand.inline) has no value at \(place), which lies between the bounds, and it grows too fast there. So this integral diverges, and $F(b)-F(a)$ says nothing."
            : "\(integrand.inline) has no value at the bound \(place), and it grows too fast there. So this integral diverges."
        return .different(Diagnosis(mistake: Mistake(.integral, hint, weight: 6), isOpen: true))
    }
}
