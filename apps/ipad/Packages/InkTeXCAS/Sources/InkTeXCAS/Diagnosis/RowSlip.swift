import Foundation

/// A row that is one number away from a multiple of another row, or from a sum of two:
/// `2x = 8` instead of `2x = 6` after adding `x+y = 5` and `x-y = 1`.
struct RowSlip {
    enum Kind { case notMultiplied, otherSign, sign, notCancelled, value }

    var kind: Kind
    var column: Int
    /// The rows it comes from, and what they are multiplied by.
    var parts: [(row: Int, factor: Rational)]
    /// The row as it should be.
    var right: [Rational]
    var weight: Int
    private var score: Int

    /// The slip that fits best.
    /// - Parameter changed: For matrices the row whose place the new one takes: a multiple of another row may be added to it.
    static func find(_ new: [Rational], in rows: [[Rational]], changed: Int? = nil, budget: Budget) -> RowSlip? {
        var best: RowSlip?
        for i in rows.indices where changed == nil || changed == i {
            if let slip = scaled(new, rows[i], i, changed != nil), slip.score > best?.score ?? 0 { best = slip }
        }
        for i in rows.indices {
            for j in rows.indices where changed.map({ $0 == j && i != j }) ?? (j > i) {
                guard budget.check() else { return best }
                if let slip = added(new, rows[i], rows[j], (i, j), changed != nil), slip.score > best?.score ?? 0 { best = slip }
            }
        }
        return best
    }

    /// Whether a row is a multiple of an old one, or an old one with a multiple of another added so that a zero comes out.
    static func isStep(_ new: [Rational], in rows: [[Rational]], changed: Int) -> Bool {
        let own = rows[changed]
        if let k = own.firstIndex(where: { !$0.isZero }), let factor = new[k].divided(by: own[k]), !factor.isZero, own.map({ $0 * factor }) == new { return true }
        for i in rows.indices where i != changed {
            for k in new.indices where new[k].isZero && !own[k].isZero {
                guard let factor = own[k].divided(by: rows[i][k]) else { continue }
                if zip(own, rows[i]).map({ $0 - factor * $1 }) == new { return true }
            }
        }
        return false
    }

    /// The only column in which two rows differ.
    private static func gap(_ a: [Rational], _ b: [Rational]) -> Int? {
        var at: Int?
        for i in a.indices where a[i] != b[i] {
            if at != nil { return nil }
            at = i
        }
        return at
    }

    /// Whether a row is another one with a single number changed, and no multiple or sum comes nearer to it.
    static func isCopy(_ new: [Rational], in rows: [[Rational]], _ budget: Budget) -> Bool {
        guard rows.contains(where: { gap(new, $0) != nil }) else { return false }
        return find(new, in: rows, budget: budget).map { $0.parts.count == 1 && $0.parts[0].factor.isOne } ?? true
    }

    /// Enough has to fit: a number that differs says nothing if there is hardly another one in the row.
    private static func isLike(_ new: [Rational], _ at: Int, _ isPlain: Bool) -> Bool {
        let shared = new.indices.filter { $0 != at && !new[$0].isZero }
        return isPlain ? !shared.isEmpty : shared.contains { $0 != new.count - 1 }
    }

    private static func scaled(_ new: [Rational], _ row: [Rational], _ i: Int, _ isMatrix: Bool) -> RowSlip? {
        var best: RowSlip?
        for factor in Set(new.indices.compactMap { new[$0].isZero ? nil : new[$0].divided(by: row[$0]) }) {
            let right = row.map { $0 * factor }
            guard let at = gap(new, right), new.indices.filter({ $0 != at && !new[$0].isZero }).count > 1, isLike(new, at, isMatrix) else { continue }
            let kind: Kind = new[at] == row[at] && !factor.isOne ? .notMultiplied : new[at] == -right[at] ? .sign : .value
            let weight = kind == .notMultiplied ? 6 : 3
            guard weight * 10 > best?.score ?? 0 else { continue }
            best = RowSlip(kind: kind, column: at, parts: [(i, factor)], right: right, weight: weight, score: weight * 10)
        }
        return best
    }

    private static func added(_ new: [Rational], _ a: [Rational], _ b: [Rational], _ rows: (Int, Int), _ isMatrix: Bool) -> RowSlip? {
        let last = new.count - 1
        var factors: [(Rational, Rational)] = isMatrix ? [] : [(1, 1), (1, -1), (-1, 1)]
        for k in 0...last where k < last || isMatrix {
            guard let ratio = b[k].divided(by: a[k]), !ratio.isZero else { continue }
            let (p, q) = (Rational(ratio.top), Rational(ratio.bottom))
            let one = Rational.one
            factors += [(-ratio, one), (-p, q), (p, -q)]
        }
        var best: RowSlip?
        for (p, q) in factors {
            let right = zip(a, b).map { p * $0 + q * $1 }
            let isPlain = p.magnitude.isOne && q.magnitude.isOne && !isMatrix
            // A zero that was not there before says enough.
            let isCleared = isMatrix && new.indices.contains { new[$0].isZero && !b[$0].isZero && right[$0].isZero }
            guard let at = gap(new, right) else { continue }
            let (u, v) = (p * a[at], q * b[at])
            // 5y = 21 for 2(2x+3y) = 24 and 4x-y = 3: with the other sign, 6y and y make 5y.
            let isTurned = at != last && !new[last].isZero && !u.isZero && !v.isZero && (new[at] == u - v || new[at] == v - u)
            guard isCleared || isTurned || isLike(new, at, isMatrix || isPlain) else { continue }
            let kind: Kind, weight: Int
            if new[at].isZero, at != last, !isMatrix { (kind, weight) = (.notCancelled, 6) }
            else if !u.isZero, !v.isZero, new[at] == u - v || new[at] == v - u, right[at] != -new[at] || !isMatrix { (kind, weight) = (.otherSign, 6) }
            else if isMatrix, new[at] == b[at], q.isOne { (kind, weight) = (.notMultiplied, 6) }
            else if new[at] == -right[at] { (kind, weight) = (.sign, 5) } else { (kind, weight) = (.value, 4) }
            // Small whole factors are likelier than others.
            let cost = [p, q].reduce(0) { $0 + ($1.magnitude.isOne ? 0 : $1.isInteger ? 1 : 2) }
            guard weight * 10 - cost > best?.score ?? 0 else { continue }
            best = RowSlip(kind: kind, column: at, parts: [(rows.0, p), (rows.1, q)], right: right, weight: weight, score: weight * 10 - cost)
        }
        return best
    }
}
