import Foundation

/// Vector equations with unknown letters on both sides, such as `Av = v`. They hold entry by entry.
extension Judge {
    /// `0.9p+0.2q = p` and `0.1p+0.8q = q` for `\begin{pmatrix}0.9&0.2\\0.1&0.8\end{pmatrix}\begin{pmatrix}p\\q\end{pmatrix} = \begin{pmatrix}p\\q\end{pmatrix}`.
    /// `nil` if the right side looks like a product that was worked out, perhaps with a slip.
    mutating func setEqual(_ chain: Chain, _ step: Step) -> Finding? {
        guard chain.isEquation, chain.exprs.count == 2, chain.exprs[0].name == nil, chain.exprs.allSatisfy({ !$0.variables.isEmpty }), state.scope.hasMatrices || chain.exprs.contains(where: \.hasMatrix) else { return nil }
        let sides = resolved(chain).exprs
        guard sides.allSatisfy({ $0.hasMatrix && !$0.variables.isEmpty && !$0.usesCalculus && !$0.hasOpenPart }), case .matrix(let a)? = try? algebra.value(sides[0]), case .matrix(let b)? = try? algebra.value(sides[1]), a.count == b.count, a[0].count == b[0].count, a.count * a[0].count > 1 else { return nil }
        let rows = zip(a.joined(), b.joined()).map { Chain(algebra.expr($0), .equal, algebra.expr($1)) }, open = rows.filter { $0.exprs[0] != $0.exprs[1] }
        guard !open.isEmpty, open.count <= 9, isSetEqual(sides, rows, agrees: open.count < rows.count) else { return nil }
        // 2 = 3 in the third row: there is no solution, and that is still to come.
        guard open.allSatisfy({ !$0.variables.isEmpty }) else { return .silent }
        nextSystem(chain)
        let equations = open.map { Claim.chain($0) }
        defer { state.ownLine = line }
        return follow(equations.count == 1 ? equations[0] : .all(equations), step)
    }

    /// `x = 1, y = -2` for `4x+y = 2x`, `2x+3y = 2y`: with zero on one side, a single vector that is not zero is what is wanted, such as an eigenvector.
    func isChosenVector(_ new: Claim, _ given: [Chain]) -> Bool { new.chains.contains { $0.right?.expr.isZero == false } && isHomogeneous(given) }

    /// Whether every equation holds for zero.
    func isHomogeneous(_ equations: [Chain]) -> Bool {
        let zero = Dictionary(uniqueKeysWithValues: equations.flatMap(\.exprs).variables.map { ($0, Expr.zero) })
        return !equations.isEmpty && equations.allSatisfy { fact in fact.isEquation && fact.exprs.allSatisfy { abs(number($0.replacing(zero))) < 1e-9 } }
    }

    private func isSetEqual(_ sides: [Expr], _ rows: [Chain], agrees: Bool) -> Bool {
        let isWritten = sides.map(\.isMatrix), names = sides.map(\.variables)
        func entries(_ i: Int) -> [Expr] { rows.map { $0.exprs[i] } }
        // (x, y) = (1, 2)+r(3, 4) says what x and y are.
        if sides.contains(where: { $0.lines.contains { $0.allSatisfy { $0.name != nil } } && $0.isMatrix }), !(isWritten[1] && !isWritten[0]) { return false }
        if isWritten[0] { return true }
        // v or 3v on one side, and more than a multiple of v on the other
        for i in 0...1 {
            let other = sides[1 - i], hasNumbers = entries(1 - i).contains { $0.terms.contains { $0.variables.isEmpty && !$0.isZero } }
            guard other.hasProductOfMatrices || hasNumbers else { continue }
            if other.lines.contains(where: { isMultiple(entries(i), of: $0) && !isMultiple(entries(1 - i), of: $0) }) { return true }
        }
        // p+ru = q+sw: no calculation brings in new letters.
        if !names[0].isSubset(of: names[1]), !names[1].isSubset(of: names[0]), !agrees || !isWritten[1] { return true }
        // AX = XA
        if !isWritten[1], sides.allSatisfy(\.hasProductOfMatrices) { return true }
        // 5 for 1+y: no calculation loses a letter.
        guard !agrees, rows.contains(where: { $0.exprs[0].variables.isEmpty != $0.exprs[1].variables.isEmpty }) else { return false }
        let table = EquationRows(rows, algebra)
        return table.isComplete && !RowSpace(table.rows.compactMap { $0 }).isContradiction
    }

    /// `(3x, 3y)` is a multiple of `(x, y)`, and so is `(\lambda x, \lambda y)`.
    private func isMultiple(_ entries: [Expr], of line: [Expr]) -> Bool {
        guard entries.count == line.count, zip(entries, line).allSatisfy({ $0.isZero == $1.isZero }) else { return false }
        let factors = zip(entries, line).filter { !$1.isZero }.map { algebra.form(.quotient($0, $1)) }
        guard let first = factors.first ?? nil, algebra.expr(first).variables.isDisjoint(with: line.variables) else { return false }
        return factors.allSatisfy { $0 == first }
    }
}

private extension Expr {
    var isMatrix: Bool { if case .matrix = self { return true } else { return false } }

    /// The entries of every column and row with letters in here, such as `x, y` or `p, 1-p`
    var lines: [[Expr]] {
        var result: [[Expr]] = []
        _ = contains { node in
            if case .matrix(let rows) = node, rows.count == 1 || rows[0].count == 1, case let all = Array(rows.joined()), all.count > 1, !all.variables.isEmpty { result.append(all) }
            return false
        }
        return result
    }

    /// `Av` with a matrix `A` of more than one row and column
    var hasProductOfMatrices: Bool {
        contains { node in
            guard case .product(let all) = node else { return false }
            return all.contains { if case .matrix(let rows) = $0 { return rows.count > 1 && rows[0].count > 1 } else { return false } } && all.filter(\.hasMatrix).count > 1
        }
    }
}
