import Foundation

/// Slips with matrices, determinants and vectors.
struct MatrixDiagnosis {
    let algebra: Algebra
    let budget: Budget

    private func rows(_ e: Expr) -> [[Fraction]]? {
        if case .matrix(let rows)? = try? algebra.value(e) { return rows }
        return nil
    }

    private func constants(_ e: Expr) -> [[Rational]]? {
        guard let all = rows(e) else { return nil }
        let result = all.map { $0.compactMap(\.constant) }
        return zip(all, result).allSatisfy({ $0.count == $1.count }) ? result : nil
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

    /// Why something with matrices can be worked out.
    func possible(_ e: Expr) -> Mistake {
        switch e {
        case .power(let a, let n) where n.int ?? 0 < 0:
            if let p = rows(a), let value = try? algebra.determinant(p) { return Mistake(.determinant, "The determinant is \(algebra.expr(value).inline), not $0$, so there is an inverse.", weight: 6) }
        case .product(let all):
            if let a = all.first.flatMap(rows), let b = all.last.flatMap(rows), all.count == 2 { return Mistake(.matrixShape, "A \(size(a)) matrix can be multiplied by a \(size(b)) one: the columns of the first match the rows of the second.", weight: 6) }
        case .sum(let all) where all.allSatisfy({ rows($0) != nil }): return Mistake(.matrixShape, "These matrices have the same size, so this can be worked out.", weight: 6)
        case .determinant: return Mistake(.determinant, "This matrix is square, so it has a determinant.", weight: 6)
        default: break
        }
        return Mistake(.matrixShape, "This can be worked out.", weight: 3)
    }

    func explain(_ old: Expr, _ new: Expr, _ a: Algebra.Value, _ b: Algebra.Value) -> Diagnosis {
        func done(_ mistake: Mistake) -> Diagnosis { Diagnosis(mistake: mistake, right: right(a)) }
        if case .scalar(let p) = a, case .scalar(let q) = b {
            if case .determinant(let a) = old, case .determinant(let b) = new, let above = constants(a), let below = constants(b), let mistake = DeterminantStep(algebra: algebra, budget: budget).explain(above, below) { return done(mistake) }
            switch old {
            case .determinant(let inner), .function(.abs, let inner): if let mistake = DeterminantRules(algebra: algebra).explain(inner, q) { return done(mistake) }
            default: break
            }
            let slips = ScalarSlips(algebra: algebra)
            var best: Mistake?
            for slip in slips.slips(old) where slip.mistake.weight > best?.weight ?? 0 && algebra.form(slip.value) == q { best = slip.mistake }
            if let mistake = best ?? slips.rule(old) { return done(mistake) }
            if p == -q { return done(Mistake(.wrongSign, "Check the sign of this value.", weight: 3)) }
            // \frac{\vec a\cdot\vec b}{|\vec a||\vec b|} = \frac{4}{8}
            if case .quotient(let top, let bottom) = old, case .quotient(let above, let below) = new, case .scalar(let t)? = try? algebra.value(top), case .scalar(let b)? = try? algebra.value(bottom), let u = algebra.form(above), let v = algebra.form(below) {
                if t == u { return done(Mistake(.arithmetic, "The numerator is right. Check the denominator: it is \(algebra.expr(b).inline).", weight: 3)) }
                if b == v { return done(Mistake(.arithmetic, "The denominator is right. Check the numerator: it is \(algebra.expr(t).inline).", weight: 3)) }
            }
            return done(Mistake(.arithmetic, "Check this calculation.", weight: 1))
        }
        guard case .matrix(let p) = a, case .matrix(let q) = b else {
            if case .matrix = a, old.contains(where: { if case .cross = $0 { return true } else { return false } }) { return done(Mistake(.crossProduct, "The cross product is a vector, not a number.", weight: 6)) }
            let isSquare = { if case .power(let u, .number(2)) = old { return u.isColumn } else { return false } }()
            if isSquare || old.factors.count == 2 && old.factors.allSatisfy({ rows($0)?[0].count == 1 }) { return done(Mistake(.dotProduct, "The dot product is a number, not a vector: multiply matching entries and add up the results.", weight: 6)) }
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
        if let (mistake, _) = MatrixOrder.slip(in: old, { rows($0).map { $0 == q } ?? false }) { return done(mistake) }
        if case .power(let inner, let n) = old, let m = rows(inner) {
            if n.int == 2, let each = try? m.map({ try $0.map { try algebra.multiply($0, $0) } }), each == q { return done(Mistake(.matrixProduct, "Squaring a matrix is not squaring its entries. Multiply it by itself.", weight: 6)) }
            if n.int == -1, let d = try? algebra.determinant(m) {
                if m.count == 2 {
                    let hint = "$\\begin{pmatrix}a&b\\\\c&d\\end{pmatrix}^{-1}=\\frac{1}{ad-bc}\\begin{pmatrix}d&-b\\\\-c&a\\end{pmatrix}$. "
                    let adjoint = [[m[1][1], -m[0][1]], [-m[1][0], m[0][0]]], entries = adjoint.map { $0.map(algebra.expr) }
                    // -\frac{1}{2}(4,-2;-3,1) if the factor stays in front
                    func done(_ mistake: Mistake) -> Diagnosis {
                        guard let n = d.constant, n.isInteger, n.magnitude != .one, entries.joined().allSatisfy({ $0.fractionValue?.isInteger != false }), adjoint == q || { if case .matrix = new { return false } else { return true } }() else { return Diagnosis(mistake: mistake, right: right(a)) }
                        return Diagnosis(mistake: mistake, correction: algebra.neat(.quotient(.one, algebra.number(n))).latex + Expr.matrix(entries).latex, right: right(a))
                    }
                    if adjoint == q { return done(Mistake(.determinant, hint + "The factor \(Expr.quotient(.one, algebra.expr(d)).inline) is missing.", weight: 6)) }
                    func over(_ rows: [[Fraction]]) -> [[Fraction]]? { try? rows.map { try $0.map { try algebra.divide($0, d) } } }
                    if over([[m[1][1], m[0][1]], [m[1][0], m[0][0]]]) == q { return done(Mistake(.wrongSign, hint + "Two signs have to change.", weight: 6)) }
                    if over([[m[0][0], -m[0][1]], [-m[1][0], m[1][1]]]) == q { return done(Mistake(.matrixEntry, hint + "Swap the entries on the diagonal.", weight: 6)) }
                    if over(adjoint)?.map({ $0.map { -$0 } }) == q { return done(Mistake(.determinant, hint + "Check the sign of $ad-bc$.", weight: 6)) }
                    // \frac{1}{4+6} for \frac{1}{4-6}
                    let ratios = zip(q.joined(), adjoint.joined()).filter { !$0.1.isZero || !$0.0.isZero }.map { try? algebra.divide($0.0, $0.1) }
                    if let k = ratios.first??.constant, ratios.allSatisfy({ $0?.constant == k }), !k.isZero { return done(Mistake(.determinant, hint + "Here $ad-bc$ is $\(algebra.expr(d).latex)$.", weight: 6)) }
                }
                if let each = try? m.map({ try $0.map { try algebra.divide(.one, $0) } }), each == q { return done(Mistake(.matrixEntry, "The inverse is not found by inverting each entry.", weight: 6)) }
            }
        }
        if case .transpose = old, q == p[0].indices.map({ i in p.map { $0[i] } }) { return done(Mistake(.matrixEntry, "Rows become columns: this matrix has not been transposed.", weight: 5)) }
        if case .cross(let a, let b) = old {
            if let u = rows(a), let v = rows(b), let each = try? zip(u, v).map({ [try algebra.multiply($0[0], $1[0])] }), each == q { return done(Mistake(.crossProduct, "Matching entries belong to the dot product. The first entry of the cross product is $a_{2}b_{3}-a_{3}b_{2}$, and the others go on in the same way.", weight: 6)) }
            if p.map({ $0.map { -$0 } }) == q { return done(Mistake(.crossProduct, "All signs are turned around: $a\\times b=-b\\times a$.", weight: 6)) }
            if zip(p, q).filter({ $0 != $1 }).count == 1, p[1][0] == -q[1][0] { return done(Mistake(.crossProduct, "Check the sign of the middle entry: $a_{3}b_{1}-a_{1}b_{3}$.", weight: 6)) }
        }
        if case .sum(let all) = old, let whole = off(all), whole == q { return done(Mistake(.matrixEntry, "The identity matrix has zeros off the diagonal, so only the entries on the diagonal change.", weight: 6)) }
        // Single entries
        let wrong = p.indices.flatMap { i in p[0].indices.filter { p[i][$0] != q[i][$0] }.map { (i, $0) } }
        if case .sum(let all) = old, all.count == 2, all.contains(where: \.unsigned.isNegative), p.map({ $0.map { -$0 } }) == q { return done(Mistake(.wrongSign, "All signs are turned around. Check which of the two is taken away from the other.", weight: 5)) }
        let isVector = p[0].count == 1, isPoint = isVector && algebra.style.hasPoints, kind: MistakeKind = isPoint ? .coordinates : .matrixEntry
        // (5,8) for \vec{PQ} with P(1|2) and Q(4|6)
        if wrong.count > 1, case .sum(let all) = old, all.count == 2, all.filter(\.unsigned.isNegative).count == 1, let a = rows(all[0].unsigned.1), let b = rows(all[1].unsigned.1), a.count == b.count, let added = try? zip(a, b).map({ try zip($0, $1).map { try algebra.add($0, $1) } }), added == q {
            return done(Mistake(kind, "The \(isPoint ? "coordinates" : "entries") are subtracted here, not added.", weight: 5))
        }
        func place(_ at: (Int, Int)) -> String { isPoint ? "the \(["first", "second", "third", "fourth"][min(at.0, 3)]) coordinate" : isVector ? "entry \(at.0 + 1)" : "row \(at.0 + 1), column \(at.1 + 1)" }
        // The calculation behind each wrong entry
        if let work = entries(old), let result = entries(new), wrong.count <= 6 {
            let found = wrong.map { at in ExpressionDiagnosis(algebra: algebra, budget: budget).explain(work[at.0][at.1], result[at.0][at.1])?.mistake }
            if let first = found.first(where: { $0?.weight ?? 0 >= 3 }) ?? nil, let i = found.firstIndex(of: first) {
                // The same slip everywhere needs no place.
                let isEverywhere = wrong.count > 1 && found.allSatisfy { $0?.hint == first.hint }
                return done(Mistake(first.kind == .arithmetic ? kind : first.kind, (isEverywhere ? "" : "Look at \(place(wrong[i])). ") + first.hint, weight: 4))
            }
        }
        if wrong.count == 1 {
            let (i, j) = wrong[0], hint = p[i][j] == -q[i][j] ? "Check the sign in \(place(wrong[0]))." : "Check \(place(wrong[0])): it is \(algebra.expr(p[i][j]).inline), not \(algebra.expr(q[i][j]).inline)."
            return done(Mistake(kind, hint, weight: 4))
        }
        // \frac{1}{7}(3,4) for \frac{1}{5}(3,4)
        if p.count > 1, wrong.count == p.joined().filter({ !$0.isZero }).count, wrong.count > 1, let k = try? algebra.divide(q[wrong[0].0][wrong[0].1], p[wrong[0].0][wrong[0].1]).constant, !k.isZero,
           zip(p.joined(), q.joined()).allSatisfy({ a, b in (try? algebra.multiply(a, Fraction(Poly(k)))) == b }) {
            return done(Mistake(kind, "Every \(isPoint ? "coordinate" : "entry") is \(Expr(k).inline) times as large as it should be: check the factor in front.", weight: 4))
        }
        if wrong.count == p.count * p[0].count, p.count > 1 { return done(Mistake(kind, "None of the \(isPoint ? "coordinates" : "entries") fit. Check how they are worked out, starting with \(place(wrong[0])).", weight: 2)) }
        return done(Mistake(kind, "Check " + wrong.prefix(3).map(place).joined(separator: "; ") + (wrong.count > 3 ? " and others." : "."), weight: 2))
    }

    /// How each entry is worked out: `1\cdot 5+2\cdot 7`. `nil` for anything but sums, multiples and products of two matrices.
    private func entries(_ e: Expr) -> [[Expr]]? {
        switch e {
        case .matrix(let rows): return rows
        case .negative(let a): return entries(a)?.map { $0.map(\.negated) }
        case .cross(let a, let b):
            guard let u = entries(a), let v = entries(b), u.count == 3, v.count == 3, u[0].count == 1, v[0].count == 1 else { return nil }
            return (0..<3).map { i in
                let (j, k) = ((i + 1) % 3, (i + 2) % 3)
                return [.sum([.product([u[j][0], v[k][0]]), .negative(.product([u[k][0], v[j][0]]))])]
            }
        case .transpose(let a): return entries(a).map { rows in rows[0].indices.map { j in rows.map { $0[j] } } }
        case .sum(let all):
            let parts = all.compactMap { term -> [[Expr]]? in
                let (isNegative, size) = term.unsigned
                return entries(size).map { rows in isNegative ? rows.map { $0.map { .negative($0) } } : rows }
            }
            guard parts.count == all.count, let first = parts.first, parts.allSatisfy({ $0.count == first.count && $0[0].count == first[0].count }) else { return nil }
            return first.indices.map { i in first[0].indices.map { j in .sum(parts.map { $0[i][j] }) } }
        case .product(let all):
            let scalars = all.filter { !$0.hasMatrix }, parts = all.filter(\.hasMatrix).compactMap(entries)
            guard parts.count == all.count - scalars.count, let first = parts.first, parts.count <= 2 else { return nil }
            var result = first
            if parts.count == 2 {
                let second = parts[1]
                guard first[0].count == second.count else { return nil }
                result = first.map { row in second[0].indices.map { j in .total(row.indices.map { .product([row[$0], second[$0][j]]) }) } }
            }
            return scalars.isEmpty ? result : result.map { $0.map { .product(scalars + [$0]) } }
        default: return nil
        }
    }

    /// `A-2I` with 2 taken away from every entry.
    private func off(_ terms: [Expr]) -> [[Fraction]]? {
        guard let i = terms.firstIndex(where: { term in rows(term).map { m in m.count == m[0].count && m.indices.allSatisfy { i in m.indices.allSatisfy { m[i][$0] == (i == $0 ? m[0][0] : .zero) } } } ?? false }), let number = rows(terms[i])?[0][0], !number.isZero else { return nil }
        var rest = terms
        rest.remove(at: i)
        return try? rows(.total(rest))?.map { try $0.map { try algebra.add($0, number) } }
    }

    func right(_ a: Algebra.Value) -> Expr {
        switch a {
        case .scalar(let value): return algebra.expr(value)
        case .matrix(let rows): return .matrix(rows.map { $0.map(algebra.expr) })
        }
    }

}
