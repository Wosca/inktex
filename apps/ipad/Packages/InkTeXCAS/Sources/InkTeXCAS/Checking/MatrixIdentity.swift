import Foundation

/// Whether two expressions with matrices or vectors are equal.
extension Identity {
    func matrices(_ old: Expr, _ new: Expr, _ explains: Bool) -> Verdict {
        // Letters for matrices that nothing is known about say nothing.
        guard !(old.contains { $0.isMatrixLike && $0.name != nil } || new.contains { $0.isMatrixLike && $0.name != nil }) else { return .unknown }
        // x^{T}Ax is a number, although it comes out as a matrix with one entry.
        func plain(_ value: Algebra.Value) -> Algebra.Value { if case .matrix(let rows) = value, rows.count == 1, rows[0].count == 1 { return .scalar(rows[0][0]) } else { return value } }
        let a: Algebra.Value
        do { a = plain(try algebra.value(old)) } catch AlgebraFailure.undefined {
            // \begin{pmatrix}1&2\\2&4\end{pmatrix}^{-1} = \text{undefined}
            if new == .noValue { return old.variables.isEmpty ? .equal : .unknown }
            guard explains, new.hasMatrix && old.variables.isEmpty || new.variables.isEmpty && old.variables.isEmpty, let mistake = MatrixDiagnosis(algebra: algebra, budget: budget).impossible(old) else { return .unknown }
            return .different(Diagnosis(mistake: mistake))
        } catch { return .unknown }
        if new == .noValue {
            guard old.variables.isEmpty, old.steps > 0 else { return .unknown }
            let check = MatrixDiagnosis(algebra: algebra, budget: budget)
            return .different(Diagnosis(mistake: check.possible(old), right: check.right(a)))
        }
        guard let b = (try? algebra.value(new)).map(plain) else { return .unknown }
        if a == b { return .equal }
        // Ax = 0 means the zero vector.
        if case .matrix(let rows) = a, case .scalar(let q) = b, q.isZero, rows.joined().allSatisfy(\.isZero) { return .equal }
        // In Ly = b the letter y is a vector as well.
        func hasFactors(_ e: Expr) -> Bool { e.contains { if case .product(let all) = $0 { return all.contains(where: \.hasMatrix) && all.contains { !$0.hasMatrix && !$0.variables.isEmpty } } else { return false } } }
        if hasFactors(old) || hasFactors(new) {
            switch (a, b) {
            case (.matrix(let p), .matrix(let q)): if p.count != q.count || p[0].count != q[0].count { return .unknown }
            default: return .unknown
            }
        }
        // A bare matrix set equal to a number is a definition or another use of the brackets, not a result.
        func isBare(_ e: Expr) -> Bool {
            !e.contains { node in
                switch node {
                case .determinant, .cross: return true
                case .product(let all): return all.filter(\.hasMatrix).count > 1
                case .power(let a, .number(2)): return a.isColumn
                default: return false
                }
            }
        }
        // (a,b)(c,d) = (ac,bd) is a product of pairs.
        if case .scalar = a, case .matrix(let q) = b, q.count == 1 || q[0].count == 1, old.factors.count > 1 || !isBare(old), algebra.style.hasPairs { return .unknown }
        switch (a, b) {
        case (.matrix, .scalar), (.scalar, .matrix): if isBare(old) { return .unknown }
        default: break
        }
        // Entries with functions: fall back to values.
        if case .matrix(let p) = a, case .matrix(let q) = b, p.count == q.count, p[0].count == q[0].count {
            let same = zip(p.joined(), q.joined()).allSatisfy { Compare.values(algebra.expr($0), algebra.expr($1)).isEqual }
            if same { return .equal }
        }
        if case .scalar(let p) = a, case .scalar(let q) = b, Compare.values(algebra.expr(p), algebra.expr(q)).isEqual { return .equal }
        return .different(explains ? MatrixDiagnosis(algebra: algebra, budget: budget).explain(old, new, a, b) : nil)
    }
}
