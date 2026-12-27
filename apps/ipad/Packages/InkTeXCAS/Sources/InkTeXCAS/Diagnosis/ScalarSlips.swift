import Foundation

/// Determinants, dot products and lengths: how they are worked out, and what typical slips make of them.
/// Kept as expressions, so that the same rules serve numbers and equations with an unknown entry.
struct ScalarSlips {
    typealias Slip = (value: Expr, mistake: Mistake)
    let algebra: Algebra

    private func rows(_ e: Expr) -> [[Expr]]? {
        if case .matrix(let rows) = e { return rows }
        guard e.hasMatrix, case .matrix(let rows)? = try? algebra.value(e) else { return nil }
        return rows.map { $0.map(algebra.expr) }
    }

    /// `(2-\lambda)(2-\lambda)-1\cdot 1` for a determinant, `2\cdot 3+k\cdot(-1)` for a dot product.
    func expanded(_ e: Expr) -> Expr {
        e.map { node in
            guard let parts = parts(node) else { return node }
            switch parts {
            case .determinant(let m): return determinant(m)
            case .dot(let u, let v): return .total(zip(u, v).map(times))
            case .length(let v): return .sqrt(.total(v.map(square)))
            }
        }
    }

    /// Every slip in one determinant, dot product or length of `e`, with the rest worked out.
    func slips(_ e: Expr) -> [Slip] {
        var result: [Slip] = []
        func walk(_ e: Expr, _ rebuild: @escaping (Expr) -> Expr) {
            // The distance of two points with their coordinates added
            if case .function(.abs, .sum(let all)) = e, all.count == 2, let i = all.firstIndex(where: \.unsigned.isNegative), let ends = rows(.sum([all[1 - i], all[i].unsigned.1])), ends[0].count == 1 {
                // \sqrt{(4-2)^{2}+\ldots} for 4 and -2
                if let gaps = rows(e.children[0]), case let own = [all[1 - i], all[i].unsigned.1].compactMap(rows), own.count == 2 {
                    for k in ends.indices {
                        guard let lost = own.map({ $0[k][0] }).first(where: \.unsigned.isNegative) else { continue }
                        let squares = ends.indices.map { square($0 == k ? ends[$0][0] : gaps[$0][0]) }
                        result.append((expanded(rebuild(.sqrt(.total(squares)))), Mistake(.vectorLength, "Subtracting $\(lost.latex)$ means adding $\(lost.unsigned.1.latex)$. Write the coordinate in brackets first.", weight: 7)))
                    }
                }
                result.append((expanded(rebuild(.sqrt(.total(ends.map { square($0[0]) })))), Mistake(.vectorLength, "Take the coordinates of the two points away from each other. Do not add them.", weight: 6)))
            }
            if let parts = parts(e) {
                result += slips(parts).map { (expanded(rebuild($0.value)), $0.mistake) }
                return
            }
            let children = e.children
            for i in children.indices where children[i].hasMatrix {
                walk(children[i]) { new in
                    var all = children
                    all[i] = new
                    return rebuild(e.with(all))
                }
            }
        }
        walk(e) { $0 }
        return result
    }

    /// How it is worked out, if no slip fits.
    func rule(_ e: Expr) -> Mistake? {
        switch parts(e) {
        case .determinant(let m) where m.count == 2:
            let terms = Expr.sum([.product([m[0][0], m[1][1]]), .negative(.product([m[0][1], m[1][0]]))])
            return Mistake(.determinant, "The determinant is $ad-bc$, here \(terms.inline).", weight: 2)
        case .determinant: return Mistake(.determinant, "Check the determinant: expand along a row with the signs $+,-,+$.", weight: 2)
        case .dot: return Mistake(.dotProduct, "The dot product multiplies matching entries and adds the results.", weight: 3)
        case .length: return Mistake(.vectorLength, "The length is the root of the sum of the squares of all entries.", weight: 2)
        case nil:
            guard case .apply(let name, 0, _) = e else { return nil }
            if name == "\\operatorname{tr}" { return Mistake(.matrixEntry, "The trace is the sum of the entries on the main diagonal.", weight: 4) }
            return name == "\\operatorname{rank}" ? Mistake(.matrixEntry, "The rank is the number of rows that are not zero after row reduction.", weight: 4) : nil
        }
    }

    // MARK: Parts

    private enum Parts { case determinant([[Expr]]), dot([Expr], [Expr]), length([Expr]) }

    private func parts(_ e: Expr) -> Parts? {
        switch e {
        case .determinant(let a), .function(.abs, let a):
            guard let m = rows(a), let width = m.first?.count else { return nil }
            if case .function = e, width == 1 { return .length(m.map { $0[0] }) }
            return width == m.count && (2...3).contains(width) ? .determinant(m) : nil
        case .product(let all) where all.count == 2:
            guard let u = rows(all[0]), let v = rows(all[1]), u.count == v.count, u.count > 1, u[0].count == 1, v[0].count == 1 else { return nil }
            return .dot(u.map { $0[0] }, v.map { $0[0] })
        default: return nil
        }
    }

    private func times(_ a: Expr, _ b: Expr) -> Expr { a.isZero || b.isZero ? .zero : a.isOne ? b : b.isOne ? a : a == b && a.rational == nil ? square(a) : a.rational == nil && b.rational != nil ? b * a : a * b }
    private func square(_ a: Expr) -> Expr { a ^ 2 }

    private func determinant(_ m: [[Expr]], _ signs: [Bool] = [true, false, true]) -> Expr {
        if m.count == 1 { return m[0][0] }
        let terms = m.indices.map { j -> Expr in
            if m[0][j].isZero { return .zero }
            let minor = m.dropFirst().map { row in m.indices.filter { $0 != j }.map { row[$0] } }
            let term = times(m[0][j], determinant(minor))
            return signs[j] ? term : term.negated
        }
        return .total(terms.contains { !$0.isZero } ? terms.filter { !$0.isZero } : [.zero])
    }

    // MARK: Slips

    private func slips(_ parts: Parts) -> [Slip] {
        switch parts {
        case .determinant(let m): return m.count == 2 ? two(m) : three(m)
        case .dot(let u, let v): return dot(u, v)
        case .length(let v): return length(v)
        }
    }

    private func two(_ m: [[Expr]]) -> [Slip] {
        let (a, b, c, d) = (m[0][0], m[0][1], m[1][0], m[1][1]), (ad, bc) = (times(a, d), times(b, c))
        let rule = "The determinant is $ad-bc$"
        func slip(_ value: Expr, _ text: String, _ weight: Int = 6) -> Slip { (value, Mistake(.determinant, rule + text, weight: weight)) }
        let isNegative = b.unsigned.isNegative != c.unsigned.isNegative
        let plus = isNegative ? ". Here $bc$ is negative, so taking it away makes the result larger." : ", with a minus."
        var all = [slip(ad + bc, plus), slip(bc - ad, ": the main diagonal comes first."), slip(times(a, b) - times(c, d), ": multiply along the diagonals."), slip(times(a, c) - times(b, d), ": multiply along the diagonals.")]
        if !bc.isZero, !ad.isZero { all.append(slip(ad, ". The product of the other diagonal is missing.")) }
        return all
    }

    private func three(_ m: [[Expr]]) -> [Slip] {
        let alternate = "The signs alternate when you expand along a row: $+,-,+$."
        var all: [Slip] = [(determinant(m, [true, true, true]), Mistake(.determinant, alternate, weight: 6))]
        for signs in [[false, true, false], [true, false, false], [false, false, true]] { all.append((determinant(m, signs), Mistake(.determinant, alternate, weight: 5))) }
        let minors = (0..<3).map { j -> (Expr, Expr) in
            let (k, l) = j == 0 ? (1, 2) : j == 1 ? (0, 2) : (0, 1)
            return (times(m[1][k], m[2][l]), times(m[1][l], m[2][k]))
        }
        let terms = (0..<3).map { j in times(m[0][j], minors[j].0 + minors[j].1) }
        all.append((terms[0] - terms[1] + terms[2], Mistake(.determinant, "Each of the smaller determinants is $ad-bc$, with a minus.", weight: 5)))
        let diagonal = Expr.multiply([m[0][0], m[1][1], m[2][2]])
        all.append((diagonal, Mistake(.determinant, "The product of the diagonal is only enough if all entries above it or all below it are zero.", weight: 5)))
        // Sarrus: three products along the diagonals, and three along the others
        let down = [diagonal, .multiply([m[0][1], m[1][2], m[2][0]]), .multiply([m[0][2], m[1][0], m[2][1]])]
        let up = [Expr.multiply([m[0][2], m[1][1], m[2][0]]), .multiply([m[0][0], m[1][2], m[2][1]]), .multiply([m[0][1], m[1][0], m[2][2]])]
        all.append((.total(down), Mistake(.determinant, "The three products along the other diagonals are missing: they are taken away.", weight: 5)))
        all.append((.total(down + up), Mistake(.determinant, "The products along the other diagonals are taken away, not added.", weight: 6)))
        all.append((.total(up + down.map(\.negated)), Mistake(.determinant, "The signs are the wrong way round: the products from the top left to the bottom right count as positive.", weight: 6)))
        return all
    }

    private func dot(_ u: [Expr], _ v: [Expr]) -> [Slip] {
        let terms = zip(u, v).map(times), rule = "The dot product multiplies matching entries and adds the results"
        var all: [Slip] = []
        for i in terms.indices where !terms[i].isZero {
            var turned = terms, fewer = terms
            turned[i] = terms[i].negated
            fewer.remove(at: i)
            let factors = Expr.sum([.product([u[i], v[i]])])
            // In 2\cdot 3+a\cdot(-4), only the second product has a sign to get wrong.
            all.append((.total(turned), Mistake(.dotProduct, "Check the sign of \(factors.inline) in the dot product.", weight: u[i].unsigned.isNegative || v[i].unsigned.isNegative ? 6 : 5)))
            all.append((.total(fewer), Mistake(.dotProduct, rule + ". Here \(factors.inline) is missing.", weight: 5)))
        }
        if u.count == 2 {
            let (across, down) = (times(u[0], v[1]), times(u[1], v[0]))
            all.append((across - down, Mistake(.dotProduct, rule + ": $u_{1}v_{1}+u_{2}v_{2}$.", weight: 5)))
            all.append((across + down, Mistake(.dotProduct, rule + ": $u_{1}v_{1}+u_{2}v_{2}$.", weight: 5)))
        }
        all.append((times(.total(u), .total(v)), Mistake(.dotProduct, rule + ". Do not add up each vector first.", weight: 5)))
        return all
    }

    private func length(_ v: [Expr]) -> [Slip] {
        let squares = v.map(square), sum = Expr.total(squares), rule = "The length is the root of the sum of the squares"
        var all: [Slip] = [
            (sum, Mistake(.vectorLength, rule + ". The root is missing.", weight: 6)),
            (.total(v), Mistake(.vectorLength, rule + ", not the sum of the entries.", weight: 6)),
            (.total(v.map { .function(.abs, $0) }), Mistake(.vectorLength, rule + ", not the sum of the entries.", weight: 6)),
            (.sqrt(.total(v)), Mistake(.vectorLength, rule + ". The squares are missing.", weight: 6)),
        ]
        for i in squares.indices where squares.count > 1 && !squares[i].isZero {
            var turned = squares, fewer = squares
            turned[i] = squares[i].negated
            fewer.remove(at: i)
            all.append((.sqrt(.total(turned)), Mistake(.vectorLength, rule + (v[i].unsigned.isNegative ? ", and squares are never negative." : ": add all of them."), weight: 6)))
            all.append((.sqrt(.total(fewer)), Mistake(.vectorLength, rule + " of all entries. \(v[i].inline) is missing.", weight: 5)))
        }
        return all
    }
}
