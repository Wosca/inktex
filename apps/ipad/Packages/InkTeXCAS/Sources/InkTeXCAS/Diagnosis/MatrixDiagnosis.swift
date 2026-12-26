import Foundation

/// Slips with matrices, determinants and vectors.
struct MatrixDiagnosis {
    let algebra: Algebra

    private func rows(_ e: Expr) -> [[Fraction]]? {
        if case .matrix(let rows)? = try? algebra.value(e) { return rows }
        return nil
    }

    private func size(_ rows: [[Fraction]]) -> String { "$\(rows.count)\\times \(rows[0].count)$" }

    /// Why a product, sum or inverse does not exist.
    func impossible(_ e: Expr) -> Mistake? {
        var found: Mistake?
        func walk(_ e: Expr) {
            e.children.forEach(walk)
            guard found == nil else { return }
            switch e {
            case .product(let all):
                for (a, b) in zip(all, all.dropFirst()) {
                    guard let p = rows(a), let q = rows(b), p[0].count != q.count, !(p[0].count == 1 && q[0].count == 1) else { continue }
                    found = Mistake(.matrixShape, "A \(size(p)) matrix cannot be multiplied by a \(size(q)) one: the columns of the first must match the rows of the second.", weight: 6)
                }
            case .sum(let all):
                let shapes = all.compactMap(rows)
                if let first = shapes.first, let other = shapes.first(where: { $0.count != first.count || $0[0].count != first[0].count }) {
                    found = Mistake(.matrixShape, "A \(size(first)) and a \(size(other)) matrix cannot be added.", weight: 6)
                }
            case .determinant(let a): if let p = rows(a), p.count != p[0].count { found = Mistake(.matrixShape, "Only square matrices have a determinant. This one is \(size(p)).", weight: 6) }
            case .power(let a, let n):
                guard let p = rows(a), n.int ?? 0 < 0 else { return }
                if p.count != p[0].count { found = Mistake(.matrixShape, "Only square matrices have an inverse. This one is \(size(p)).", weight: 6) }
                else if (try? algebra.determinant(p))?.isZero == true { found = Mistake(.determinant, "The determinant is $0$, so there is no inverse.", weight: 6) }
            default: break
            }
        }
        walk(e)
        return found
    }

    func explain(_ old: Expr, _ new: Expr, _ a: Algebra.Value, _ b: Algebra.Value) -> Diagnosis {
        func done(_ mistake: Mistake) -> Diagnosis { Diagnosis(mistake: mistake, right: right(a)) }
        if case .scalar(let p) = a, case .scalar(let q) = b {
            if let mistake = determinant(old, q) { return done(mistake) }
            if case .product(let all) = old, let u = all.first.flatMap(rows), let v = all.last.flatMap(rows), all.count == 2, u[0].count == 1, u.count == v.count {
                if u.count == 2, let cross = try? algebra.subtract(algebra.multiply(u[0][0], v[1][0]), algebra.multiply(u[1][0], v[0][0])), cross == q { return done(Mistake(.matrixProduct, "The dot product multiplies matching entries and adds: $u_{1}v_{1}+u_{2}v_{2}$.", weight: 5)) }
                return done(Mistake(.matrixProduct, "The dot product multiplies matching entries and adds the results.", weight: 3))
            }
            if p == -q { return done(Mistake(.wrongSign, "Check the sign of this value.", weight: 3)) }
            return done(Mistake(.arithmetic, "Check this calculation.", weight: 1))
        }
        guard case .matrix(let p) = a, case .matrix(let q) = b else {
            return done(Mistake(.matrixShape, { if case .matrix = a { return "The result is a matrix, not a number." } else { return "The result is a number, not a matrix." } }(), weight: 4))
        }
        guard p.count == q.count, p[0].count == q[0].count else { return done(Mistake(.matrixShape, "The result has to be a \(size(p)) matrix, not \(size(q)).", weight: 5)) }
        if case .product(let all) = old, all.count == 2, let u = rows(all[0]), let v = rows(all[1]) {
            if u.count == v.count, u[0].count == v[0].count, let each = try? zip(u, v).map({ try zip($0, $1).map { try algebra.multiply($0, $1) } }), each == q {
                return done(Mistake(.matrixProduct, "Matrices are not multiplied entry by entry. Each entry is a row times a column.", weight: 6))
            }
            if u.count == v.count, let other = try? algebra.product(u[0].indices.map { j in u.map { $0[j] } }, v), other == q { return done(Mistake(.matrixProduct, "Go along the rows of the first matrix, not down its columns: each entry is a row times a column.", weight: 6)) }
            if v[0].count == u.count, let other = try? algebra.product(v, u), other == q { return done(Mistake(.matrixProduct, "This is the product the other way round. $AB$ and $BA$ are different.", weight: 6)) }
        }
        if case .power(let inner, let n) = old, let m = rows(inner) {
            if n.int == 2, let each = try? m.map({ try $0.map { try algebra.multiply($0, $0) } }), each == q { return done(Mistake(.matrixProduct, "Squaring a matrix is not squaring its entries. Multiply it by itself.", weight: 6)) }
            if n.int == -1, let d = try? algebra.determinant(m) {
                if m.count == 2 {
                    let hint = "$\\begin{pmatrix}a&b\\\\c&d\\end{pmatrix}^{-1}=\\frac{1}{ad-bc}\\begin{pmatrix}d&-b\\\\-c&a\\end{pmatrix}$. "
                    let adjoint = [[m[1][1], -m[0][1]], [-m[1][0], m[0][0]]]
                    if adjoint == q { return done(Mistake(.determinant, hint + "The factor \(Expr.quotient(.one, algebra.expr(d)).inline) is missing.", weight: 6)) }
                    func over(_ rows: [[Fraction]]) -> [[Fraction]]? { try? rows.map { try $0.map { try algebra.divide($0, d) } } }
                    if over([[m[1][1], m[0][1]], [m[1][0], m[0][0]]]) == q { return done(Mistake(.wrongSign, hint + "Two signs have to change.", weight: 6)) }
                    if over([[m[0][0], -m[0][1]], [-m[1][0], m[1][1]]]) == q { return done(Mistake(.matrixEntry, hint + "Swap the entries on the diagonal.", weight: 6)) }
                    if over(adjoint)?.map({ $0.map { -$0 } }) == q { return done(Mistake(.determinant, hint + "Check the sign of $ad-bc$.", weight: 6)) }
                }
                if let each = try? m.map({ try $0.map { try algebra.divide(.one, $0) } }), each == q { return done(Mistake(.matrixEntry, "The inverse is not found by inverting each entry.", weight: 6)) }
            }
        }
        if case .transpose = old, q == p[0].indices.map({ i in p.map { $0[i] } }) { return done(Mistake(.matrixEntry, "Rows become columns: this matrix has not been transposed.", weight: 5)) }
        if case .cross = old {
            if p.map({ $0.map { -$0 } }) == q { return done(Mistake(.crossProduct, "All signs are turned around: $a\\times b=-b\\times a$.", weight: 6)) }
            if zip(p, q).filter({ $0 != $1 }).count == 1, p[1][0] == -q[1][0] { return done(Mistake(.crossProduct, "Check the sign of the middle entry: $a_{3}b_{1}-a_{1}b_{3}$.", weight: 6)) }
        }
        // Single entries
        let wrong = p.indices.flatMap { i in p[0].indices.filter { p[i][$0] != q[i][$0] }.map { (i, $0) } }
        let isVector = p[0].count == 1
        func place(_ at: (Int, Int)) -> String { isVector ? "entry \(at.0 + 1)" : "row \(at.0 + 1), column \(at.1 + 1)" }
        if wrong.count == 1 {
            let (i, j) = wrong[0], hint = p[i][j] == -q[i][j] ? "Check the sign in \(place(wrong[0]))." : "Check \(place(wrong[0])): it is \(algebra.expr(p[i][j]).inline), not \(algebra.expr(q[i][j]).inline)."
            return done(Mistake(.matrixEntry, hint, weight: 4))
        }
        if wrong.count == p.count * p[0].count, p.count > 1 { return done(Mistake(.matrixEntry, "None of the entries fit. Check how they are worked out, starting with \(place(wrong[0])).", weight: 2)) }
        return done(Mistake(.matrixEntry, "Check " + wrong.prefix(3).map(place).joined(separator: "; ") + (wrong.count > 3 ? " and others." : "."), weight: 2))
    }

    private func right(_ a: Algebra.Value) -> Expr {
        switch a {
        case .scalar(let value): return algebra.expr(value)
        case .matrix(let rows): return .matrix(rows.map { $0.map(algebra.expr) })
        }
    }

    private func determinant(_ old: Expr, _ q: Fraction) -> Mistake? {
        guard case .determinant(let inner) = old, let m = rows(inner), m.count == m[0].count else { return nil }
        guard m.count == 2 else {
            // Sarrus and expansion both go wrong with a sign most often.
            if m.count == 3, let plus = try? (0..<3).reduce(Fraction.zero, { sum, j in
                let minor = m.dropFirst().map { row in (0..<3).filter { $0 != j }.map { row[$0] } }
                return try algebra.add(sum, try algebra.multiply(m[0][j], try algebra.determinant(minor)))
            }), plus == q { return Mistake(.determinant, "The signs alternate when you expand along a row: $+,-,+$.", weight: 6) }
            return Mistake(.determinant, "Check the determinant: expand along a row with the signs $+,-,+$.", weight: 2)
        }
        guard let ad = try? algebra.multiply(m[0][0], m[1][1]), let bc = try? algebra.multiply(m[0][1], m[1][0]) else { return nil }
        let rule = "The determinant is $ad-bc$"
        if (try? algebra.add(ad, bc)) == q { return Mistake(.determinant, rule + ", with a minus.", weight: 6) }
        if (try? algebra.subtract(bc, ad)) == q { return Mistake(.determinant, rule + ": the main diagonal comes first.", weight: 6) }
        if let ab = try? algebra.multiply(m[0][0], m[0][1]), let cd = try? algebra.multiply(m[1][0], m[1][1]), (try? algebra.subtract(ab, cd)) == q { return Mistake(.determinant, rule + ": multiply along the diagonals.", weight: 6) }
        return Mistake(.determinant, rule + ", here $\(Expr.product([algebra.expr(m[0][0]), algebra.expr(m[1][1])]).latex)-\(Expr.product([algebra.expr(m[0][1]), algebra.expr(m[1][0])]).latex)$.", weight: 2)
    }
}
