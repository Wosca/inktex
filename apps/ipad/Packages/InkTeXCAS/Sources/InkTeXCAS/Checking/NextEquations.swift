import Foundation

/// Equations below each other of which none comes from the other: the rows of a system, two lines, two curves.
extension Judge {
    /// Whether the line has a name that no line above has, such as `II:` below `I:`, `h:` below `g:` or `g:\ y = -4` below `p:\ y = x^2`. `III:` with fewer letters than there are equations for was worked out from them.
    func hasOwnName(_ step: Step?, _ claim: Claim, in before: Derivation? = nil, isDone: Bool = true) -> Bool {
        let state = before ?? state
        // Below x+y = 5 without a name, II:\ y = 3 is the second row all the same.
        guard let step, !step.isDerived, let name = step.name, !state.names.isEmpty || name == "ii" || name == "2", !state.names.contains(name), claim.chain?.isEquation == true else { return false }
        let known = state.known.filter(\.isEquation), isOpen = known.count < known.flatMap(\.exprs).variables.count
        if claim.variables.count < 2 {
            // S:\ x = 2 is a point, but E_{2}:\ z = 1 is a plane.
            guard let first = name.first, let x = claim.chain?.solvedName, known.contains(where: { $0.variables.count > 1 && $0.variables.contains(x) }) else { return false }
            if "EFGH".contains(first) { return ["x", "y", "z", "x_{1}", "x_{2}", "x_{3}"].contains(x) }
            // III:\ x = 2 is a result once there are as many equations as letters.
            if "ivABCD".contains(first) || first.isNumber { return isOpen }
            return first.isLowercase && ["x", "y"].contains(x) && known.contains { $0.variables == ["x", "y"] }
        }
        return isDone || isOpen
    }

    /// `y = 2x+6` below `x+y = 6`, `U = 15I` below `UI = 60`: the second equation is given in the form in which it is put into the first one. It is meant as a step only where it differs from the first one by what goes wrong when that is solved.
    func isSolvedRow(_ new: Chain, _ old: Chain) -> Bool {
        guard old.isEquation, new.isEquation, old.solvedName == nil, let name = new.solvedName, old.variables == new.variables, new.variables.count > 1, let value = new.right?.expr, isCollected(value) else { return false }
        // s = 4t below 4s = 12t can only be a slip: two equations like these have no solution but zero.
        if old.exprs.allSatisfy({ $0.terms.count == 1 && !$0.variables.isEmpty }), value.terms.count == 1 { return false }
        let table = EquationRows([old, new], algebra), atom = algebra.atom(.variable(name)), places = table.columns.indices.filter { table.columns[$0].power(of: atom) > 0 }
        if places.count == 1, table.columns[places[0]].degree == 1, let a = table.rows[0], let b = table.rows[1], !a[places[0]].isZero { return isAnotherRow(b, than: a, places[0], isTurned: value.terms.first?.variables.isEmpty == true) }
        return isAnotherFactor(value, for: name, in: old)
    }

    /// `3(-2b+8)+2b = 8` below `3a+2b = 8` and `a = -2b+8`: nobody puts a back into the equation that a came from. So the line above was the second equation, although it looks like the first one solved with a slip.
    mutating func putBack(_ new: Claim, _ current: Strand<Claim>, _ step: Step) -> Finding? {
        guard current.line == line - 1, current.fault == nil || current.fault == current.line, let row = current.written.chain, row.isEquation, let name = row.solvedName, let value = row.right?.expr, row.variables.count > 1, new.chain?.isEquation == true, !new.variables.contains(name) else { return nil }
        let given = state.known.filter { $0 != row }
        guard given.count == 1, let first = given.first, first.isEquation, first.exprs.count == 2, first.variables == row.variables, first.solvedName == nil else { return nil }
        let put = Claim.chain(Chain(first.exprs[0].replacing(name, with: value), .equal, first.exprs[1].replacing(name, with: value)))
        guard !isIdentity(put), fit(put, new) == .same else { return nil }
        cleared.pose(current.line)
        if current.fault == nil { return nil }
        (state.known, state.worked, state.found) = ([first, row], [], [:])
        state.claim = Strand(written: current.written, line: current.line)
        return system(new, state.claim!, step)
    }

    /// Whether `10x+3y = 20` below `5x+3y = 20\ |\cdot 2` is what was noted there, right or not. `5x-2y = 20` is the second equation: people write down all of them, each with its note, before they change them.
    func followsNote(_ new: Claim, _ old: Claim) -> Bool {
        guard state.page.hasOperation else { return false }
        guard let a = old.chain, let b = new.chain, isPlainRow(a), isPlainRow(b) else { return true }
        // |-3y takes a term away.
        guard let k = state.page.factor else { return b.exprs.flatMap(\.terms).count < a.exprs.flatMap(\.terms).count }
        let table = EquationRows([a, b], algebra)
        guard !k.isOne, let p = table.rows[0], let q = table.rows[1], p.indices.allSatisfy({ !p[$0].isZero || q[$0].isZero }) else { return false }
        let places = p.indices.filter { !p[$0].isZero }, done = places.filter { q[$0] == p[$0] * k }.count, kept = places.filter { q[$0] == p[$0] }.count
        return done > 0 && (done + kept == places.count || done + 1 == places.count)
    }

    /// `3z = 9` below `x+y+z = 6` and `2y+3z = 9`, or `-x+z = 0` below `2x-2y = 0` and `2x+2y-z = -3`: some letters are missing already in the rows that are given, so this one is given as well. What is worked out from rows with all letters has fewer of them, too.
    func isSparseRow(_ new: Claim) -> Bool {
        let given = state.known.filter { $0.isEquation && .chain($0) != new }, names = given.flatMap(\.exprs).variables
        guard state.worked.isEmpty, given.count > 1, names.count > given.count, given.contains(where: { $0.variables.count < names.count && !isSolved(.chain($0)) }), let chain = new.chain, !isSolved(new), chain.variables.isSubset(of: names), (given + [chain]).allSatisfy({ $0.isEquation && isPlainRow($0) }) else { return false }
        return RowSpace(EquationRows(given + [chain], algebra).rows.compactMap { $0 }).rank > given.count
    }

    /// `4a+2b+1 = 7` for `4a+2b = 8` below `4a+2b+c = 7` and `c = 1`: the row with the value put in, and `4a+2b = 6`, if the new line has the same left side and another number.
    func rowWithValue(_ new: Claim, _ given: [Chain]) -> (put: Chain, right: Chain)? {
        guard let chain = new.chain, chain.isEquation, chain.variables.count > 1, isPlainRow(chain) else { return nil }
        let values = given.reduce(into: state.found.filter { $0.value.variables.isEmpty }) { all, chain in if let name = chain.solvedName, chain.exprs[1].variables.isEmpty, !chain.exprs[1].hasPlusMinus { all[name] = chain.exprs[1] } }
        let known = values.filter { !chain.variables.contains($0.key) }
        // x+y = 8 once x, y and z are all there: the next exercise
        guard !chain.variables.isSubset(of: values.keys) else { return nil }
        for row in given where row.isEquation && !row.variables.isDisjoint(with: known.keys) && row.variables.subtracting(known.keys) == chain.variables && isPlainRow(row) {
            let put = row.replacing(known.filter { row.variables.contains($0.key) }), table = EquationRows([put, chain], algebra)
            guard let p = table.rows[0], let q = table.rows[1], let i = p.indices.dropLast().first(where: { !p[$0].isZero }), let k = q[i].divided(by: p[i]) else { continue }
            if p.indices.dropLast().allSatisfy({ q[$0] == p[$0] * k }), q.last! != p.last! * k { return (put, table.chain(p.map { $0 * k })) }
        }
        return nil
    }

    /// - Parameters:
    ///   - k: The column of the letter that the new row is solved for.
    ///   - isTurned: The number stands in front, as it does after `x+2y = 6` was turned into `x = 6-2y`.
    private func isAnotherRow(_ new: [Rational], than old: [Rational], _ k: Int, isTurned: Bool) -> Bool {
        let right = old.compactMap { $0.divided(by: old[k]) }, others = new.indices.filter { $0 != k && !(old[$0].isZero && new[$0].isZero) }, end = new.count - 1, letters = others.filter { $0 != end }
        func isSame(_ i: Int) -> Bool { new[i].magnitude == right[i].magnitude }
        let hasNumber = !old[end].isZero && !new[end].isZero
        // z = x+y below x+y+z = 6
        if new[end].isZero, !old[end].isZero { return letters.contains { new[$0] != right[$0] } }
        // The signs, or in 2x+3y = 12 a term that was not divided
        if others.allSatisfy(isSame) { return false }
        if hasNumber, !old[k].magnitude.isOne, others.allSatisfy({ isSame($0) || new[$0].magnitude == old[$0].magnitude }) { return false }
        // y = \frac{3}{2}x for 2x = 3y
        if letters.count == 1, let i = letters.first, isSame(end), !new[i].isInteger || !right[i].isInteger, !right[i].isZero, (new[i] * right[i]).magnitude.isOne { return false }
        if letters.count > 1 { return others.filter { !isSame($0) }.count > 1 }
        return !(isTurned && hasNumber && new[end] == right[end])
    }

    /// `y = x+1` and `y = 2x` below `xy = 6`, but not `y = 6x`, `y = \frac{x}{6}`, `y = \frac{6}{2x}` or `y = 6-x`
    private func isAnotherFactor(_ value: Expr, for name: String, in old: Chain) -> Bool {
        guard let k = old.exprs.firstIndex(where: { $0.variables.isEmpty && !$0.isZero }), old.exprs[1 - k].terms.count == 1, let whole = algebra.form(old.exprs[1 - k]), whole.top.terms.count == 1, whole.top.degree(in: algebra.atom(.variable(name))) > 0, let number = algebra.form(old.exprs[k])?.constant, let own = algebra.form(value) else { return false }
        guard own.top.terms.count == 1, own.bottom.terms.count == 1 else { return own.top.terms[.one]?.magnitude != number.magnitude || own.top.terms.count > 2 || !own.top.terms.values.contains { $0.magnitude.isOne } }
        // U = 10I below UI = 1000 does not take the number over.
        guard own.isPolynomial, old.variables.count == 2 else { return false }
        let factor = own.top.content.magnitude, taken = [number, whole.top.content, number * whole.top.content].map(\.magnitude)
        return factor.isOne || !taken.contains(factor) && !taken.contains { ($0 * factor).isOne }
    }

    /// `y = x-4` below `y = 4-x`
    func isCurveBelow(_ new: Chain, _ old: Chain) -> Bool {
        guard let name = new.solvedName, name == old.solvedName, let p = old.right?.expr, let q = new.right?.expr else { return false }
        return areTwoCurves(p, q)
    }

    /// `4x-4` and `x-4`, or `x^{2}+3` and `(x-2)^{2}+3`: with nothing left to collect or to multiply out in the first one, the second is no step from it.
    func areTwoCurves(_ a: Expr, _ b: Expr) -> Bool {
        guard let x = a.variables.first, a.variables == [x], b.variables == [x] else { return false }
        if isMovedCurve(a, b) { return true }
        guard isCollected(a), let f = algebra.form(a) else { return false }
        // x^{2}-4+2x is still on the way.
        let degrees = a.terms.compactMap { algebra.form($0)?.top.leading.key.degree }
        guard degrees == degrees.sorted(by: >) || degrees == degrees.sorted() else { return false }
        if isCollected(b) { return algebra.form(b) != f }
        // x^{2}-4x+5 = (x-2)^{2}+3 is a slip in completing the square.
        let atom = algebra.atom(.variable(x)), hasLinearTerm = f.top.terms.keys.contains { $0.power(of: atom) == 1 }
        return !hasLinearTerm && f.atoms == [atom] && b.terms.contains { term in term.factors.contains { if case .power(let u, .number) = $0 { return u.terms.count > 1 } else { return false } } }
    }

    /// `(x+1)^{2} = x^{2}+1` for `f(x) = (x+1)^{2}` and `g(x) = x^{2}+1`, or `h_{1} = h_{2}`: the equation asks where two different curves meet, whatever its two sides look like.
    func meeting(_ chain: Chain) -> Chain? {
        guard chain.isEquation, !chain.variables.isEmpty else { return nil }
        var formulas = state.scope.values.filter { $0.value.variables.count == 1 }
        for (name, f) in state.scope.functions where f.parameters.count == 1 { formulas[name] = f.body }
        guard formulas.count > 1 else { return nil }
        let sides = chain.exprs.map { side in side.name.flatMap { formulas[$0] } ?? state.scope.resolve(side) }
        /// The curves that a side stands for.
        func names(_ side: Expr) -> [String] { side.name.map { [$0] } ?? formulas.filter { $0.value == side || $0.value == state.scope.resolve(side) }.map(\.key) }
        let (a, b) = (names(chain.exprs[0]), names(chain.exprs[1]))
        guard a.contains(where: { name in formulas[name] != nil && b.contains { $0 != name && formulas[$0] != nil && formulas[$0] != formulas[name] } }) else { return nil }
        return Chain(sides[0], .equal, sides[1])
    }

    /// Whether nothing is left to multiply out or to collect: `x^{2}-4x`, `\frac{1}{2}x+3`
    func isCollected(_ e: Expr) -> Bool {
        guard !e.usesCalculus, !e.hasMatrix, !e.hasPlusMinus, let f = algebra.form(e), f.isPolynomial, f.top.terms.count == e.terms.count, f.atoms.allSatisfy({ algebra.atoms[$0].name != nil }) else { return false }
        return !e.terms.contains { term in term.contains { if case .sum = $0 { return true } else { return false } } }
    }
}
