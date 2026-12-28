import Foundation

extension RowSlip {
    /// `Check row 2, column 3: 11-3\cdot 5 is -4, not 4.`
    func mistake(_ row: [Rational], in above: [[Rational]], at i: Int, _ algebra: Algebra) -> Mistake {
        let place = "row \(i + 1), column \(column + 1)", number = { (value: Rational) in algebra.number(value) }
        func times(_ factor: Rational, _ value: Rational) -> Expr { factor.isOne ? number(value) : Expr.product([number(factor), number(value)]) }
        guard parts.count == 2 else {
            let factor = parts[0].factor, isDivided = factor.magnitude < .one && (Rational.one.divided(by: factor)?.isInteger ?? false)
            let what = isDivided ? "divided by \(number(Rational.one.divided(by: factor)!).inline)" : "multiplied by \(number(factor).inline)"
            if kind == .notMultiplied { return Mistake(.matrixEntry, "Row \(parts[0].row + 1) was \(what), but column \(column + 1) was not.", weight: 6) }
            if factor.isOne { return Mistake(.matrixEntry, "Row \(i + 1) was not changed, but column \(column + 1) is different.", weight: 4) }
            return Mistake(.matrixEntry, "Row \(parts[0].row + 1) was \(what). Check column \(column + 1).", weight: 4)
        }
        let (other, own) = (parts[0], parts[1])
        let size = other.factor.magnitude, back = times(size, above[other.row][column])
        let terms: [Expr] = [times(own.factor, above[own.row][column]), other.factor.isNegative ? .negative(back) : back]
        let sum = Expr.sum(terms)
        let action = "\(size.isOne ? "" : "\(number(size).inline) times ")row \(other.row + 1)"
        switch kind {
        case .notMultiplied: return Mistake(.matrixEntry, "Check \(place): here \(action) was not \(other.factor.isNegative ? "taken away" : "added"). It has to be \(sum.inline).", weight: 6)
        case .otherSign: return Mistake(.matrixEntry, "Check \(place): in the other columns \(action) was \(other.factor.isNegative ? "taken away" : "added"), so it is \(sum.inline) here.", weight: 6)
        default: return Mistake(.matrixEntry, "Check \(place): \(sum.inline) is \(number(right[column]).inline), not \(number(row[column]).inline).", weight: 5)
        }
    }
}

/// Steps from one determinant to the next: `\begin{vmatrix}1&2\\3&4\end{vmatrix} = \begin{vmatrix}1&2\\0&-2\end{vmatrix}`.
struct DeterminantStep {
    let algebra: Algebra
    let budget: Budget

    /// - Parameter new: A determinant of the same size with another value.
    func explain(_ old: [[Rational]], _ new: [[Rational]]) -> Mistake? {
        guard old.count == new.count, old.count == old[0].count, new.allSatisfy({ $0.count == old.count }) else { return nil }
        let off = old.indices.filter { old[$0] != new[$0] }
        if off.count == 2, new[off[0]] == old[off[1]], new[off[1]] == old[off[0]] { return Mistake(.determinant, "Swapping two rows changes the sign of the determinant.", weight: 6) }
        guard let i = off.first else { return nil }
        if off.count == 1, let k = old[i].firstIndex(where: { !$0.isZero }), let factor = new[i][k].divided(by: old[i][k]), !factor.isZero, new[i] == old[i].map({ $0 * factor }) {
            let isDivided = Rational.one.divided(by: factor).map { $0.isInteger && !$0.magnitude.isOne } ?? false, size = isDivided ? Rational.one.divided(by: factor)! : factor
            return Mistake(.determinant, "\(isDivided ? "Dividing" : "Multiplying") row \(i + 1) by \(algebra.number(size).inline) does the same to the determinant, so \(algebra.number(isDivided ? size : Rational.one.divided(by: factor)!).inline) has to stand in front.", weight: 6)
        }
        // Several entries of one column: columns were combined, not rows.
        guard off.count == 1 || old.indices.filter({ k in old.indices.contains { old[$0][k] != new[$0][k] } }).count > 1 else { return nil }
        for i in off { if let slip = RowSlip.find(new[i], in: old, changed: i, budget: budget) { return slip.mistake(new[i], in: old, at: i, algebra) } }
        return nil
    }
}
