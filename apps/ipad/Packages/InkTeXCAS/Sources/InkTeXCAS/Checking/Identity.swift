import Foundation

/// Whether one expression may stand for another, with an explanation if not.
struct Identity {
    enum Verdict: Equatable {
        case equal
        /// Fine for positive values only, or in one branch.
        case partly
        /// The digits do not settle it, or something is beyond the engine.
        case unknown
        /// An antiderivative without `+C`.
        case missingConstant
        case different(Diagnosis?)

        var isEqual: Bool { self == .equal }
    }

    let algebra: Algebra
    let budget: Budget

    /// `isWritten` is false if only the verdict matters.
    func compare(_ old: Expr, _ new: Expr, explains: Bool = true) -> Verdict {
        if old == new { return .equal }
        if old.contains(where: \.isMatrixNode) || new.contains(where: \.isMatrixNode) { return matrices(old, new, explains) }
        if old.hasIndefiniteIntegral || new.hasIndefiniteIntegral { return integrals(old, new, explains) }
        if let verdict = undefined(old, new) { return verdict }
        if old.hasLongSum || new.hasLongSum {
            // Sums and integrals with parameters are slow by the numbers and often quick in exact form.
            if let a = algebra.form(old), let b = algebra.form(new), a == b { return .equal }
            // Nothing can be said about \int G(x-y)F(y)\,dy with unknown functions.
            if old.hasUnknownFunction || new.hasUnknownFunction { return .unknown }
        }
        switch Compare.values(old, new) {
        case .equal: return .equal
        case .equalAfterRounding: return isLoose(old, new) ? .unknown : .equal
        case .equalInPart: return .partly
        case .tooCoarse: return .unknown
        case .unknown:
            // Beyond the numbers: the exact forms may still settle it.
            if let a = algebra.form(old), let b = algebra.form(new), a == b { return .equal }
            return old.usesCalculus && explains ? limitVerdict(old, new) : .unknown
        case .different:
            // One of the two values of \pm was chosen.
            if old.hasPlusMinus, !new.hasPlusMinus, [1, -1].contains(where: { Compare.values(old.withSign($0), new).isEqual }) { return .partly }
            // 27.3 and 27.3\%, where a factor of 100 stands for the sign
            if case .quotient(let value, .number(100)) = new, value.rational != nil, Compare.values(old, value).isEqual { return .equal }
            guard explains else { return .different(nil) }
            return .different(explain(old, new))
        }
    }

    func explain(_ old: Expr, _ new: Expr) -> Diagnosis? {
        var found = diagnosis(old, new)
        if found != nil, found!.right == nil { found!.right = result(old) }
        return found
    }

    /// The expression with everything worked out.
    func result(_ e: Expr) -> Expr? {
        let open = e.map { node -> Expr in
            switch node {
            case .derivative(let a, let x, let order): return (0..<order).reduce(a) { result, _ in result.differentiated(by: x) }
            case .integral(let a, let x, let from, let to):
                guard let f = a.antiderivative(by: x, algebra) else { return node }
                guard let from, let to else { return f + .variable("C") }
                return f.replacing(x, with: to) - f.replacing(x, with: from)
            case .limit(let a, let x, let to, let side): return a.exactLimit(by: x, to: to, side: side, algebra) ?? node
            case .evaluated(let a, let x, let from, let to): return from.map { a.evaluated(x, at: to) - a.evaluated(x, at: $0) } ?? a.evaluated(x, at: to)
            default: return node
            }
        }
        guard !open.usesCalculus, !open.isUndefined else { return nil }
        if open.isInfinite { return open }
        guard let f = algebra.form(open) else { return open == e ? nil : open }
        let plain = algebra.expr(f)
        return plain == e || plain.size(limit: 60) >= 60 ? nil : plain
    }

    private func diagnosis(_ old: Expr, _ new: Expr) -> Diagnosis? {
        let found = ExpressionDiagnosis(algebra: algebra, budget: budget).explain(old, new)
        if let found, found.mistake.weight > 0 { return found }
        // A plain difference is better than a far-fetched slip.
        if let mistake = Difference(algebra: algebra).describe(old, new), mistake.weight > found?.mistake.weight ?? Int.min {
            return Diagnosis(mistake: mistake, isExplained: mistake.weight > 1)
        }
        return found
    }

    /// `0.495 = 0.5` may be rounded or wrong: short decimals are usually exact.
    private func isLoose(_ old: Expr, _ new: Expr) -> Bool {
        guard new.decimalPlaces <= 1 || old.decimalPlaces <= 1 && old.hasDecimals, let a = algebra.form(old)?.constant, let b = algebra.form(new)?.constant else { return false }
        return a.decimalPlaces.map { $0 <= 4 } == true && b.decimalPlaces != nil && a != b
    }

    /// A limit that is infinite on both sides, or on one.
    private func limitVerdict(_ old: Expr, _ new: Expr) -> Verdict {
        guard case .limit(let a, let x, let to, let side) = old, let right = a.exactLimit(by: x, to: to, side: side, algebra) else { return .unknown }
        if right == new || algebra.form(right) != nil && algebra.form(right) == algebra.form(new) { return .equal }
        guard new.isInfinite || new.variables.isEmpty else { return .unknown }
        if new.usesCalculus { return .unknown }
        if right.isInfinite, new.isInfinite { return .different(Diagnosis(mistake: Mistake(.limitAtInfinity, "Check the sign: which way does \(a.inline) go?", weight: 4), right: right)) }
        let hint = right.isInfinite ? "\(a.inline) grows without bound here, so the limit is not a number." : new.isInfinite ? "This limit is a number, not infinite." : "What does each part of \(a.inline) do for \(Expr.variable(x).inline) towards \(to.inline)?"
        return .different(Diagnosis(mistake: Mistake(to.isInfinite ? .limitAtInfinity : .limit, hint, weight: 4), right: right))
    }

    private func undefined(_ old: Expr, _ new: Expr) -> Verdict? {
        func divides(_ e: Expr) -> Bool { e.variables.isEmpty && !e.usesCalculus && e.contains { if case .quotient(_, let b) = $0, b.variables.isEmpty, algebra.form(b)?.isZero == true { return true } else { return false } } }
        let isMarked = new == .quotient(.one, .zero)
        if divides(old) { return isMarked || divides(new) ? .equal : new.isInfinite ? .unknown : .different(Diagnosis(mistake: Mistake(.divisionByZero, "Dividing by $0$ is undefined.", weight: 6))) }
        if divides(new), !isMarked, !new.variables.isEmpty || Compare.values(old, .zero) != .unknown {
            return .different(Diagnosis(mistake: Mistake(.divisionByZero, "This divides by $0$, which is undefined. Look at the denominator again.", weight: 6)))
        }
        // \tan 90^{\circ}, \ln 0
        if isMarked, old.variables.isEmpty { return Compare.values(old, .zero) == .unknown ? .equal : .different(Diagnosis(mistake: Mistake(.divisionByZero, "\(old.inline) has a value.", weight: 3))) }
        if case .function(let name, let u) = old, let f = algebra.form(u)?.constant, !f.isInteger || f.isZero || f.isNegative, name == .ln || name == .log, f.isZero || f.isNegative, new.variables.isEmpty, !new.isComplex, !new.isInfinite {
            return .different(Diagnosis(mistake: Mistake(.logCancel, "The logarithm is only defined for positive numbers, so \(old.inline) has no value.", weight: 6)))
        }
        return nil
    }

    // MARK: Antiderivatives

    private func integrals(_ old: Expr, _ new: Expr, _ explains: Bool) -> Verdict {
        func variable(_ e: Expr) -> String? {
            var found: String?
            func walk(_ e: Expr) {
                if case .integral(_, let x, nil, nil) = e, found == nil { found = x }
                e.children.forEach(walk)
            }
            walk(e)
            return found
        }
        guard let x = variable(old) ?? variable(new) else { return .unknown }
        // \int f\,du after a substitution is another variable altogether.
        if let y = variable(new), let z = variable(old), y != z { return .unknown }
        // \int\frac{x}{r^{3}}\,dx = -\frac{1}{r}: something here depends on x without saying so.
        if !new.depends(on: x), !new.variables.isEmpty, new.variables.isSubset(of: old.variables) { return .unknown }
        let a = old.differentiated(by: x), b = new.differentiated(by: x)
        guard !a.isUndefined, !b.isUndefined else { return .unknown }
        let verdict = a == b ? .equal : Compare.values(a, b)
        switch verdict {
        case .equal, .equalInPart:
            // Whatever is not in the integrand counts as the constant.
            if new.hasIndefiniteIntegral || !old.hasIndefiniteIntegral { return .equal }
            let hasConstant = new.terms.contains { term in !term.depends(on: x) && !term.variables.isEmpty && !term.variables.isSubset(of: old.variables) } || new.contains { $0 == .variable("C") || $0 == .variable("c") || $0 == .variable("K") || $0 == .variable("k") }
            return hasConstant ? .equal : .missingConstant
        case .different:
            guard explains else { return .different(nil) }
            return .different(explainIntegral(old, new, x, a, b))
        default: return .unknown
        }
    }

    private func explainIntegral(_ old: Expr, _ new: Expr, _ x: String, _ slope: Expr, _ found: Expr) -> Diagnosis {
        // Compare without the constant.
        let body = Expr.add(new.terms.filter { $0.depends(on: x) || $0.contains(where: \.isIndefiniteIntegral) })
        let right = old.map { node -> Expr in if case .integral(let a, let y, nil, nil) = node, let f = a.antiderivative(by: y, algebra) { return f } else { return node } }
        let correction = right.hasIndefiniteIntegral ? nil : (algebra.form(right).map(algebra.expr) ?? right) + .variable("C")
        if case .integral(let a, _, nil, nil) = old {
            let target = body.differentiated(by: x)
            var best: Mistake?
            for (wrong, mistake) in ExpressionDiagnosis(algebra: algebra, budget: budget).misintegrated(a, x) where mistake.weight > best?.weight ?? Int.min && budget.check() {
                // The slip itself has no constant, so compare slopes.
                if Compare.values(wrong.differentiated(by: x), target) == .equal || Compare.values(wrong, body) == .equal { best = mistake }
            }
            if let best { return Diagnosis(mistake: best, right: correction) }
        } else if let known = ExpressionDiagnosis(algebra: algebra, budget: budget).explain(right, body), known.mistake.weight > 1 {
            return Diagnosis(mistake: known.mistake, right: correction)
        }
        let shown = algebra.form(found).map(algebra.expr) ?? found, wanted = algebra.form(slope).map(algebra.expr) ?? slope
        let hint = shown.size(limit: 40) < 40 && !shown.hasIndefiniteIntegral ? "Differentiating this gives \(shown.inline), not \(wanted.inline)." : "Differentiate this to check: it does not give back \(wanted.inline)."
        return Diagnosis(mistake: Mistake(.integral, hint, weight: 2), right: correction)
    }

    // MARK: Matrices

    private func matrices(_ old: Expr, _ new: Expr, _ explains: Bool) -> Verdict {
        // Letters for matrices that nothing is known about say nothing.
        guard !(old.contains { $0.isMatrixLike && $0.name != nil } || new.contains { $0.isMatrixLike && $0.name != nil }) else { return .unknown }
        // x^{T}Ax is a number, although it comes out as a matrix with one entry.
        func plain(_ value: Algebra.Value) -> Algebra.Value { if case .matrix(let rows) = value, rows.count == 1, rows[0].count == 1 { return .scalar(rows[0][0]) } else { return value } }
        let a: Algebra.Value
        do { a = plain(try algebra.value(old)) } catch AlgebraFailure.undefined {
            guard explains, new.hasMatrix && old.variables.isEmpty || new.variables.isEmpty && old.variables.isEmpty, let mistake = MatrixDiagnosis(algebra: algebra).impossible(old) else { return .unknown }
            return .different(Diagnosis(mistake: mistake))
        } catch { return .unknown }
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
        func isBare(_ e: Expr) -> Bool { !e.contains { if case .determinant = $0 { return true } else if case .product(let all) = $0 { return all.filter(\.hasMatrix).count > 1 } else { return false } } }
        // (a,b)(c,d) = (ac,bd) is a product of pairs.
        if case .scalar = a, case .matrix(let q) = b, q.count == 1 || q[0].count == 1, old.factors.count > 1 { return .unknown }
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
        return .different(explains ? MatrixDiagnosis(algebra: algebra).explain(old, new, a, b) : nil)
    }
}

extension Expr {
    /// A definite integral or sum.
    var hasLongSum: Bool {
        contains {
            switch $0 {
            case .integral, .series: return true
            default: return false
            }
        }
    }

    /// A node that only makes sense for matrices.
    var isMatrixNode: Bool {
        switch self {
        case .matrix, .transpose, .determinant, .cross: return true
        default: return false
        }
    }
}
