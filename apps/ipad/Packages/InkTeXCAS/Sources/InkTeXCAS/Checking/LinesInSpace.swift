import Foundation

/// `\vec{x}`, and what the arrow to a point where things meet is called
private let runningNames = ["\\vec{x}", "\\vec{r}", "\\mathbf{x}", "\\mathbf{r}"], meetingNames = ["\\vec{OS}", "\\overrightarrow{OS}", "\\vec{s}"]

/// A line `\vec{x} = \vec{p}+t\vec{v}` that is put into the equation of a plane and the point where they meet.
extension Judge {
    /// `x = 1+t, y = 2, z = 3-t` for the line on the page, and the letter that runs
    private func path() -> (places: [String: Expr], t: String)? {
        guard state.scope.hasMatrices || state.scope.functions.values.contains(where: { $0.body.hasMatrix }) || state.scope.values["x"] != nil else { return nil }
        var places: [String: Expr] = [:]
        for name in runningNames {
            guard let e = state.scope.functions[name]?.body ?? state.scope.values[name], case .matrix(let rows)? = try? algebra.matrix(state.scope.resolve(e)), (2...3).contains(rows.count), rows[0].count == 1 else { continue }
            places = Dictionary(uniqueKeysWithValues: zip(["x", "y", "z"], rows.map { row in .total(row[0].terms.filter(\.variables.isEmpty) + row[0].terms.filter { !$0.variables.isEmpty }) }))
        }
        if places.isEmpty { for name in ["x", "y", "z"] { places[name] = state.scope.values[name] } }
        let letters = places.values.reduce(into: Set<String>()) { $0.formUnion($1.variables) }
        guard places.count > 1, letters.count == 1, let t = letters.first, places[t] == nil else { return nil }
        return (places, t)
    }

    /// `(1+t)+2+(3+t) = 8` for `x+y+z = 8`
    mutating func putIntoPlane(_ claim: Claim) -> Finding? {
        guard let chain = claim.chain, chain.isEquation, claim.variables.count == 1, let t = claim.variables.first, !isSolved(claim), !state.known.isEmpty, state.claim.map({ !$0.written.variables.contains(t) || $0.written.variables.count > 1 }) ?? true, let path = path(), path.t == t else { return nil }
        let planes = state.known.filter { $0.isEquation && $0.variables.count > 1 && $0.variables.isSubset(of: path.places.keys) }
        guard let plane = planes.last else { return nil }
        /// As it is put in, or simplified. With the same number on the right, the left side is the same as well.
        func follows(_ plane: Chain) -> Bool {
            let put = plane.replacing(path.places)
            return algebra.form(put.exprs[0] - put.exprs[1] - (chain.exprs[0] - chain.exprs[1]))?.isZero == true || chain.exprs[1] != plane.exprs[1] && Solver.isMultiple(put, chain)
        }
        for plane in planes.reversed() where follows(plane) {
            state.claim = Strand(written: claim, line: line)
            state.trail = Trail(claim, line: line)
            return .correct()
        }
        // The same number on the right and as many terms on the left: nothing but the line was put in.
        guard planes.count == 1, chain.exprs[1] == plane.exprs[1], chain.exprs[0].terms.count >= plane.exprs[0].terms.count else { return nil }
        let put = plane.replacing(path.places)
        var mistake = Mistake(.substitution, "Put the coordinates of the line into \(EquationDiagnosis.equation(plane.exprs[0], plane.exprs[1])) again, each one in brackets.")
        if case .different(let found?) = identity.compare(put.exprs[0], chain.exprs[0]), found.mistake.weight >= 5, found.mistake.kind != .unlikeTerms { mistake = found.mistake }
        fail(claim, Strand(written: .chain(put), line: line))
        return .wrong(mistake, correction: put.latex)
    }

    /// `2-s = 1+t` after `1+2s = 3-t`: two lines that are put equal give one equation for each coordinate, with one letter on each side. A step from one to the next keeps most of the terms, or a multiple of them.
    func isNextCoordinate(_ new: Chain, after given: [Chain]) -> Bool {
        func parts(_ chain: Chain) -> [String: Double]? {
            guard chain.isEquation, chain.exprs.count == 2, chain.solvedName == nil else { return nil }
            var all: [String: Double] = [:]
            for (i, side) in chain.exprs.enumerated() {
                guard side.variables.count == 1, let name = side.variables.first, side.terms.count < 3 else { return nil }
                for term in side.terms {
                    let place = "\(i)" + (term.variables.isEmpty ? "" : name), value = number(term.replacing(name, with: .one))
                    guard all[place] == nil, value.isFinite, value != 0, term.unsigned.1.factors.allSatisfy({ $0.name != nil || $0.variables.isEmpty }) else { return nil }
                    all[place] = value
                }
            }
            return all
        }
        guard !given.isEmpty, let own = parts(new), own.count > 2 else { return false }
        let letters = new.exprs.map(\.variables)
        return given.allSatisfy { old in
            guard old.exprs.map(\.variables) == letters, let other = parts(old) else { return false }
            // 3-3s = 6-3t below 3-3s = 3t: nobody adds a number to an equation like this.
            if own.count > other.count { return true }
            func size(_ all: [String: Double], _ side: Int) -> Double { abs(all["\(side)" + letters[side].first!]!) }
            func numbers(_ all: [String: Double]) -> [Double] { [all["0"] ?? 0, all["1"] ?? 0] }
            // 2s = 2+t below 1+2s = 3-t is the same line with a slip in the sign, as long as the numbers in front of the letters stay and the last one comes from the two others.
            if own.count < other.count || own.keys != other.keys {
                let k = size(own, 0) / size(other, 0), now = numbers(own), before = numbers(other)
                guard abs(size(own, 1) - k * size(other, 1)) < 1e-9 else { return true }
                // 2r = 8-3s below -2+2r = -6+3s would be two slips at once: another sign in front of s, and 8 for -4.
                func ratio(_ all: [String: Double]) -> Double { all["1" + letters[1].first!]! / all["0" + letters[0].first!]! }
                if ratio(own) * ratio(other) < 0 { return abs((now[1] - now[0]) / own["0" + letters[0].first!]! - (before[1] - before[0]) / other["0" + letters[0].first!]!) > 1e-9 }
                return ![before[0] - before[1], before[0] + before[1]].contains { abs(abs(now[0] - now[1]) - k * abs($0)) < 1e-9 }
            }
            // 1+2r = 3-2s below 2+4r = 6-2s was divided by 2. With the same numbers, or only other signs, there is nothing that was done.
            let ratios = own.map { $1 / other[$0]! }
            return ratios.allSatisfy { ratio in abs(abs(ratio) - 1) < 1e-9 && state.page.factor.map { abs($0.double - ratio) > 1e-9 } != false || ratios.filter { abs($0 - ratio) < 1e-9 }.count + 1 < own.count }
        }
    }

    /// `4 = 2+s` after `1+2s = 3-t`, `2-s = 1+t`
    func isThirdCoordinate(_ new: Claim) -> Bool {
        let given = state.known.filter { $0.isEquation && .chain($0) != new }
        guard given.count == 2, state.worked.isEmpty, let chain = new.chain, chain.isEquation, chain.exprs.count == 2, !isSolved(new), isNextCoordinate(given[1], after: [given[0]]) else { return false }
        return zip(chain.exprs, given[0].exprs).allSatisfy { $0.variables.isSubset(of: $1.variables) }
    }

    /// The last of two lines that were put equal whose letter is known
    private func solvedLine() -> (places: [String: Expr], t: String)? {
        guard let line = state.lines.all.last(where: { state.found[$0.letter] != nil }) else { return nil }
        return (Dictionary(uniqueKeysWithValues: zip(["x", "y", "z"], line.places.indices.map(line.place))), line.letter)
    }

    /// `S(2|2|4)` for `t = 1`
    mutating func meetingPoint(_ claim: Claim) -> Finding? {
        guard let chain = claim.chain, case .matrix(let rows)? = chain.exprs.last, rows[0].count == 1, rows.allSatisfy({ $0[0].variables.isEmpty }), chain.sides.count == 1 || chain.sides.count == 2 && chain.isEquation,
              let path = path().flatMap({ state.found[$0.t] == nil ? nil : $0 }) ?? solvedLine(), rows.count == path.places.count, let value = state.found[path.t], let last = state.claim?.written else { return nil }
        let name = chain.sides.count == 1 ? nil : chain.exprs[0].name, names = path.places.keys.sorted()
        // Between t = 1 and S(2|2|4) there may be a check with the third coordinate.
        guard single(last) == path.t && isSolved(last) || name?.hasPrefix("S") == true && last.variables.isSubset(of: state.found.keys) else { return nil }
        let isMeeting = name.map { $0.hasPrefix("S") || runningNames.contains($0) || meetingNames.contains($0) } ?? true
        guard isMeeting || name!.first!.isUppercase else { return nil }
        let right = names.map { tidy(path.places[$0]!.replacing(path.t, with: value)) }
        guard let i = right.indices.first(where: { !identity.compare(right[$0], rows[$0][0], explains: false).isEqual }) else { return .correct(follows: state.claim?.fault) }
        // Any other point may have a name as well.
        guard isMeeting, !rows[i][0].hasDecimals else { return nil }
        let t = Chain(.variable(path.t), .equal, value).latex
        return .wrong(Mistake(.substitution, "Put $\(t)$ into the equation of the line again and check the \(["first", "second", "third"][i]) coordinate.", weight: 3), correction: name?.first == "\\" ? Chain(.variable(name!), .equal, .matrix(right.map { [$0] })).latex : (name ?? "") + "\\left(\(right.map(\.latex).joined(separator: ",\\ "))\\right)", follows: state.claim?.fault)
    }
}
