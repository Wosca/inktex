import Foundation

/// Two angles that do not have the same sine, cosine or tangent.
struct EqualAngles {
    let algebra: Algebra

    /// `\sin 400^{\circ} = \sin 50^{\circ}`: names the smallest angle with the same value.
    func explain(_ old: Expr, _ new: Expr) -> Mistake? {
        guard old.variables.isEmpty, new.variables.isEmpty, let a = angle(old), let b = angle(new), a.name == b.name, a.turns != b.turns else { return nil }
        let first = Expr.function(a.name, a.written), second = Expr.function(a.name, b.written)
        let values = Compare.values(first, second)
        guard !values.isEqual, !Compare.values(first, .negative(second)).isEqual else { return nil }
        let (isNegative, turns) = smallest(a.name, a.turns)
        guard turns != a.turns else {
            guard let p = Style.rounded(first.number(), digits: 3, isStandardForm: false), let q = Style.rounded(second.number(), digits: 3, isStandardForm: false), p != q else { return nil }
            return Mistake(.trigValue, "The angles are different: \(first.inline) is about \(p.inline), and \(second.inline) is about \(q.inline).", weight: 4)
        }
        let same = Expr.function(a.name, a.written.isDegrees ? .degrees(halfTurns: turns) : algebra.shown(.multiply([Expr(turns), .pi]))?.expr ?? .multiply([Expr(turns), .pi]))
        let result = isNegative ? Expr.negative(same) : same
        // Nothing but full turns was taken away.
        let isTurned = !isNegative && ((a.turns - turns) * share(a.name)).isInteger
        let start = !isTurned ? "Look at the unit circle" : a.name == .tan ? "Half a turn changes nothing for the tangent" : "A full turn changes nothing"
        // -\cos 45^{\circ} for \cos 120^{\circ}, but \sin 50^{\circ} in 12\sin 50^{\circ} for 12\sin 150^{\circ}
        let isWithin = old.terms.count == 1 && new.terms.count == 1 && old.unsigned.isNegative == new.unsigned.isNegative
        let wrong = old == first && new.unsigned.1 == second ? new : isWithin ? second : nil
        return Mistake(.trigValue, "\(start): \(first.inline) is \(result.inline)" + (wrong.map { ", not \($0.inline)." } ?? "."), weight: 5)
    }

    /// The only sine, cosine or tangent of a known angle, counted in half turns.
    private func angle(_ e: Expr) -> (name: MathFunction, written: Expr, turns: Rational)? {
        var found: (MathFunction, Expr)?, count = 0
        _ = e.contains {
            if case .function(let name, let u) = $0 { (found, count) = ((name, u), count + 1) }
            return count > 1
        }
        guard count == 1, let (name, u) = found, [.sin, .cos, .tan].contains(name), let turns = algebra.form(u / .pi)?.constant, abs(turns.double) < 1000 else { return nil }
        return (name, u, turns)
    }

    /// The sine and the cosine repeat after two half turns, the tangent after one.
    private func share(_ name: MathFunction) -> Rational { name == .tan ? .one : Rational(1, 2)! }

    /// `\sin 150^{\circ}` is `\sin 30^{\circ}`, and `\cos 200^{\circ}` is `-\cos 20^{\circ}`.
    private func smallest(_ name: MathFunction, _ turns: Rational) -> (isNegative: Bool, turns: Rational) {
        let period = Rational(name == .tan ? 1 : 2)
        var t = turns - period * Rational((turns * share(name)).floor), isNegative = false
        if name == .cos, t > .one { t = Rational(2) - t }
        if name == .sin, t > .one { (t, isNegative) = (t - .one, true) }
        guard t.double > 0.5 else { return (isNegative, t) }
        return (name == .sin ? isNegative : true, .one - t)
    }
}
