import Foundation

/// A division of polynomials written out row by row: `(x^{2}+5x+6):(x+2) = x+3`, then `-(x^{2}+2x)`, `3x+6`, `-(3x+6)`, `0`.
struct LongDivision: Equatable {
    var x: String
    var divisor: Expr
    /// What is still to be divided, as the student has it.
    var rest: Expr
    /// The row that is taken away next.
    var row: Expr?
    /// The row that should stand there, if there is a slip in it.
    var truth: Expr?
    /// The line with a slip that the rows go on from.
    var fault: Int?
    /// Nothing is written for the quotient yet.
    var isOpen = false
    /// The rows have begun, so what comes next is no other expression.
    var isGoing = false
    /// A row fits nowhere, and nothing can be said about those below it.
    var isLost = false
}

extension Judge {
    /// Notes a division that rows may follow. Any other line with a relation ends the rows.
    mutating func noteDivision(_ claim: Claim) {
        guard let chain = claim.chain, let first = chain.exprs.first else { return }
        if chain.sides.count > 1 {
            // = x+3 below the division itself
            guard chain.sides[0] != nil else {
                state.division?.isOpen = false
                return
            }
            state.division = nil
        }
        guard case .quotient(let above, let bottom) = first, case let top = state.scope.resolve(above), top.terms.count > 1, !top.usesCalculus, !bottom.variables.isEmpty else { return }
        for x in bottom.variables.sorted(by: { ($0 == "x" ? 0 : 1, $0) < ($1 == "x" ? 0 : 1, $1) }) {
            guard let p = coefficients(top, x), let q = coefficients(bottom, x), q.count > 1, p.count >= q.count, p.count > 2, q.last?.constant != nil else { continue }
            state.division = LongDivision(x: x, divisor: bottom, rest: top, isOpen: chain.sides.count == 1)
            return
        }
    }

    /// `(x^{2}+3x+5):(x+1) = x+2+\frac{4}{x+1}`, where the rest is another one
    mutating func wrongRest(_ left: Expr, _ right: Expr, _ step: Step) -> Finding? {
        guard case .quotient(let top, let bottom) = left, left.variables.count == 1, right.variables == left.variables, right.terms.count > 1, step.latex.contains(":") || step.latex.contains("\\div"), let x = left.variables.first,
              let p = coefficients(top, x), let q = coefficients(bottom, x), let back = coefficients(.product([bottom, right]), x), p != back, p.count == back.count, p.last == back.last, q.count > 1, let last = right.terms.last, case .quotient(let rest, bottom) = last.unsigned.1 else { return nil }
        let whole = Expr.add(right.terms.dropLast()), sum = Expr.add([.product([bottom, whole]), last.unsigned.isNegative ? rest.negated : rest])
        guard let parts = coefficients(.product([bottom, whole]), x) else { return nil }
        let own = trimmed(minus(p, parts)), (isNegative, size) = written(own, x).unsigned, part = Expr.quotient(size, bottom)
        let correction = own.count < q.count ? Chain(left, .equal, .add([whole, isNegative ? .negative(part) : part])).latex : nil
        state.expression = Strand(written: right, truth: left, fault: line, line: line)
        return .wrong(Mistake(.arithmetic, "Multiply back to check: $\(sum.latex)$ is $\(written(back, x).latex)$.", weight: 7), correction: correction)
    }

    /// The coefficients of a polynomial in x, the constant first and nothing above the highest one
    private func coefficients(_ e: Expr, _ x: String) -> [Poly]? {
        guard let f = algebra.form(e), f.isPolynomial else { return nil }
        let all = f.top.coefficients(in: algebra.atom(.variable(x)))
        guard all.allSatisfy({ $0.atoms.isDisjoint(with: f.top.atoms.filter { algebra.atoms[$0].depends(on: x) }) }) else { return nil }
        return all.last?.isZero == true ? [] : all
    }

    private func written(_ all: [Poly], _ x: String) -> Expr {
        let parts = all.enumerated().reversed().filter { !$0.element.isZero }.map { k, c -> Expr in
            guard c.terms.count > 1, k > 0 else { return algebra.expr(k == 0 ? c : c.multiplied(by: Monomial(atom: algebra.atom(.variable(x)), power: k))) }
            return .product([algebra.expr(c), .raise(.variable(x), Expr(k))])
        }
        return parts.isEmpty ? .zero : .add(parts)
    }

    /// Judges a line as the next row of the division above. `nil` if it is none.
    mutating func divisionRow(_ step: Step) -> Finding? {
        guard state.division != nil, step.conditions.isEmpty, let chain = step.claim.chain else { return nil }
        if chain.sides.count == 1 { return chain.left.flatMap { divisionRow($0.expr) } }
        // = 3x+6, and -(x^{2}+2x) = 3x+6 for two rows
        guard chain.sides.count == 2, chain.relations == [.equal], chain.sides[0] == nil ? state.division?.isGoing == true : chain.exprs[0].unsigned.isNegative else { return nil }
        let before = state
        var result: Finding?
        for e in chain.exprs {
            result = divisionRow(e)
            guard result?.rank == 1 else {
                state = before
                return nil
            }
        }
        return result
    }

    private mutating func divisionRow(_ side: Expr) -> Finding? {
        guard var division = state.division else { return nil }
        var e = side
        // Rows between lines are read as \overline{x^{2}+2x}.
        if case .function(.conjugate, let inner) = e { e = inner }
        let x = division.x
        guard let new = coefficients(e, x), let rest = coefficients(division.rest, x), let q = coefficients(division.divisor, x), let lead = q.last?.constant, e.variables.isSubset(of: division.rest.variables.union(division.divisor.variables)) else {
            if !division.isGoing { state.division = nil }
            return division.isGoing ? .silent : nil
        }
        if division.isLost { return .silent }
        let row = division.row.flatMap { coefficients($0, x) }, hasBrackets = e.unsigned.1.terms.count > 1 && e.unsigned.isNegative
        var finding: Finding?
        if let row {
            // -x^{2}-5x is right below -(x^{3}+x^{2}), too: the slip was only one in writing.
            if let truth = division.truth.flatMap({ coefficients($0, x) }), case let next = trimmed(minus(rest, truth)), isFront(new, of: next) {
                (division.rest, division.row, division.fault, finding) = (written(next, x), nil, nil, .correct())
            } else { finding = difference(new, rest, row, q, &division) }
            division.truth = nil
        } else if rest.count >= q.count {
            finding = product(new, rest, q.map { $0.scaled(by: lead.inverse!) }, hasBrackets: hasBrackets, &division)
        }
        guard let finding else {
            // -(x^{2}-x) can only be a row, too.
            guard division.isGoing || hasBrackets || new.count >= rest.count && !division.isOpen else {
                state.division = nil
                return nil
            }
            (division.isGoing, division.isLost) = (true, true)
            state.division = division
            return .silent
        }
        division.isGoing = true
        state.division = division.row == nil && (coefficients(division.rest, x)?.count ?? 0) < q.count ? nil : division
        return finding
    }

    /// The row that is taken away: the divisor times the next term of the quotient, with or without the minus sign.
    private func product(_ new: [Poly], _ rest: [Poly], _ unit: [Poly], hasBrackets: Bool, _ division: inout LongDivision) -> Finding? {
        let x = division.x, right = row(rest, unit), negative = right.map { -$0 }, done = division.fault.map { Finding.correct(follows: $0) } ?? .correct()
        if new == right || new == negative {
            division.row = written(right, x)
            return done
        }
        // Only the difference is written down.
        let next = trimmed(minus(rest, right))
        if division.isGoing, isFront(new, of: next) {
            division.rest = written(next, x)
            return done
        }
        // The first terms of the dividend once more, or one more term that is brought down
        if division.isGoing, !new.isEmpty, isFront(new, of: rest) { return done }
        guard new.count == right.count else { return nil }
        // -x^{3}-x^{2} for -(x^{3}-x^{2}): the line below shows how it is meant.
        if !hasBrackets, new.last == negative.last, new.dropLast() == right.dropLast() {
            division.row = written(right, x)
            return .silent
        }
        let isTurned = hasBrackets || new.last == negative.last, size = isTurned ? new.map { -$0 } : new, first = term(rest, rest.count - 1, x), hint: String
        if size == row(shifted([size.last!], by: size.count - 1), unit) {
            hint = "The first term of this row has to be \(first.inline), so that it cancels."
        } else {
            guard size.last == right.last, zip(size, right).filter({ $0 != $1 }).count == 1, let q = coefficients(division.divisor, x) else { return nil }
            hint = "Multiply every term of \(division.divisor.inline) by \(tidy(.quotient(first, term(q, q.count - 1, x))).inline) again."
        }
        (division.row, division.truth, division.fault) = (written(size, x), written(right, x), division.fault ?? line)
        return .wrong(Mistake(.partialDistribution, hint, weight: 6), correction: (isTurned ? Expr.negative(written(right, x)) : written(right, x)).latex)
    }

    /// What is left after a row is taken away, with as many terms as the next step needs.
    private func difference(_ new: [Poly], _ rest: [Poly], _ row: [Poly], _ q: [Poly], _ division: inout LongDivision) -> Finding? {
        let x = division.x, right = trimmed(minus(rest, row)), done = division.fault.map { Finding.correct(follows: $0) } ?? .correct()
        if isFront(new, of: right) {
            (division.rest, division.row) = (written(right, x), nil)
            return done
        }
        // 3x, 3x+6 and then -(3x+6): the second one may only have brought down the 6.
        if new == row || new == row.map({ -$0 }) { return done }
        // The next row without the line between them
        if right.count >= q.count, let lead = q.last?.constant {
            var other = division
            (other.rest, other.row) = (written(right, x), nil)
            let next = self.row(right, q.map { $0.scaled(by: lead.inverse!) })
            if new == next || new == next.map({ -$0 }) {
                other.row = written(next, x)
                division = other
                return done
            }
        }
        let low = new.firstIndex { !$0.isZero } ?? 0
        guard new.count < rest.count, low < max(new.count, right.count) else { return nil }
        let shown = shifted(Array(right.dropFirst(low)), by: low), wrong = (low..<max(new.count, right.count)).filter { at(new, $0) != at(right, $0) }
        // The student goes on with this row and brings the other terms down later.
        let own = trimmed((0..<max(new.count, right.count)).map { $0 < low ? at(right, $0) : at(new, $0) }), correction = written(shown, x).latex
        func wrongAt(_ hint: String, _ kind: MistakeKind) -> Finding {
            (division.rest, division.row, division.fault) = (written(own, x), nil, division.fault ?? line)
            return .wrong(Mistake(kind, hint, weight: 6), correction: correction)
        }
        let flipped = trimmed(minus(rest, row.enumerated().map { $0.offset == row.count - 1 ? $0.element : -$0.element })), lower = row.dropLast().lastIndex { !$0.isZero }
        if isFront(new, of: flipped), let lower { return wrongAt("The minus counts for the whole row, so \(term(row, lower, x).inline) is taken away as well.", .minusNotDistributed) }
        guard wrong.count == 1, let k = wrong.first, k < rest.count - 1 else { return nil }
        let (a, b) = (term(rest, k, x), term(row, k, x))
        if at(row, k).isZero { return wrongAt("The next term to bring down is \(a.inline).", .arithmetic) }
        return wrongAt("Subtract again: check $\(Expr.add([a, .negative(b)]).latex)$.", .arithmetic)
    }

    /// The divisor times what makes its first term the first one of the rest
    private func row(_ rest: [Poly], _ unit: [Poly]) -> [Poly] {
        let lead = rest.last!
        return shifted(unit.map { (try? Poly.times($0, lead)) ?? .zero }, by: rest.count - unit.count)
    }

    private func shifted(_ all: [Poly], by k: Int) -> [Poly] { Array(repeating: .zero, count: max(0, k)) + all }
    private func at(_ all: [Poly], _ k: Int) -> Poly { k < all.count ? all[k] : .zero }
    private func minus(_ a: [Poly], _ b: [Poly]) -> [Poly] { (0..<max(a.count, b.count)).map { at(a, $0) - at(b, $0) } }
    private func trimmed(_ all: [Poly]) -> [Poly] { Array(all[..<((all.lastIndex { !$0.isZero } ?? -1) + 1)]) }

    /// Whether these are all or the first terms of the whole, `-x^{2}-5x` of `-x^{2}-5x+6`.
    private func isFront(_ part: [Poly], of whole: [Poly]) -> Bool {
        guard let low = part.firstIndex(where: { !$0.isZero }) else { return whole.isEmpty }
        return part.count == whole.count && (low..<whole.count).allSatisfy { part[$0] == whole[$0] }
    }

    /// `-5x` for the term with the power k
    private func term(_ all: [Poly], _ k: Int, _ x: String) -> Expr { written(shifted([at(all, k)], by: k), x) }
}
