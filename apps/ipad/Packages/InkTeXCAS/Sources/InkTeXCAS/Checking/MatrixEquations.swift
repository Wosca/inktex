import Foundation

/// Equations between vectors or matrices, which hold entry by entry, and answers that are written as points.
extension Judge {
    /// `x+2y = 5` and `3x+4y = 11` for `\begin{pmatrix}1&2\\3&4\end{pmatrix}\begin{pmatrix}x\\y\end{pmatrix} = \begin{pmatrix}5\\11\end{pmatrix}`.
    /// Only if one side is known: with letters on both sides it may just as well be a calculation.
    func entries(_ chain: Chain) -> Claim? {
        guard chain.isEquation, chain.exprs.contains(where: \.hasMatrix), chain.exprs[0].name == nil, chain.exprs[0].variables.isEmpty != chain.exprs[1].variables.isEmpty else { return nil }
        let sides = resolved(chain).exprs
        guard sides[0].variables.isEmpty != sides[1].variables.isEmpty, case .matrix(let a)? = try? algebra.value(sides[0]), case .matrix(let b)? = try? algebra.value(sides[1]), a.count == b.count, a[0].count == b[0].count else { return nil }
        let pairs = zip(a.joined(), b.joined()).filter { $0 != $1 }
        let equations = pairs.map { Claim.chain(Chain(algebra.expr($0), .equal, algebra.expr($1))) }
        guard !equations.isEmpty, equations.count <= 8, equations.allSatisfy({ !$0.variables.isEmpty }), !hasValues(chain.exprs.variables.union(equations.flatMap(\.exprs).variables)) else { return nil }
        return equations.count == 1 ? equations[0] : .all(equations)
    }

    /// `\det A = 2` or `A+B = \begin{pmatrix}...`, but not `A = \begin{pmatrix}...`
    func isAboutMatrices(_ chain: Chain) -> Bool {
        guard chain.isEquation, chain.exprs[0].name == nil, state.scope.hasMatrices || chain.exprs[0].hasMatrix else { return false }
        return state.scope.resolve(chain.exprs[0]).hasMatrix
    }



    /// Whether the page already says what all of these letters are, so that there is nothing left to find.
    private func hasValues(_ names: Set<String>) -> Bool { names.allSatisfy { state.found[$0] != nil || state.scope.values[$0]?.variables.isEmpty == true } }

    /// An unknown inside a determinant, dot product or length: `\begin{vmatrix}2-\lambda&1\\1&2-\lambda\end{vmatrix} = 0` goes on as `(2-\lambda)^{2}-1 = 0`.
    mutating func scalarEquation(_ chain: Chain) -> Finding? {
        guard chain.isEquation, state.scope.hasMatrices || chain.exprs.contains(where: \.hasMatrix) else { return nil }
        let sides = resolved(chain).exprs
        guard let i = sides.firstIndex(where: \.hasMatrix), sides[1 - i].variables.isEmpty, !sides[1 - i].hasMatrix, !sides[i].variables.isEmpty, case .scalar(let value)? = try? algebra.value(sides[i]), !algebra.expr(value).variables.isEmpty, !hasValues(sides[i].variables) else { return nil }
        let slips = ScalarSlips(algebra: algebra), left = slips.expanded(sides[i])
        guard !left.hasMatrix else { return nil }
        let claim = Claim.chain(Chain(left, .equal, sides[1 - i]))
        defer { state.source = .init(claim: claim, left: sides[i], right: sides[1 - i]) }
        guard let current = state.claim else {
            begin(claim)
            return .silent
        }
        return fit(current.written, claim) == .same ? accept(claim, current) : fresh(claim, current)
    }

    /// A slip in working out the determinant, dot product or length in the equation above.
    mutating func expansion(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard let source = state.source, source.claim == current.written, !new.variables.isEmpty, isSolved(new) || new.chain?.isEquation == true, new.variables.isSubset(of: current.written.variables) else { return nil }
        var best: Mistake?, rank = 0
        for slip in ScalarSlips(algebra: algebra).slips(source.left) where 2 * slip.mistake.weight + 1 > rank && budget.check() {
            // 6+4a = 0 has the terms of 6+4a and not those of -6-4a.
            let own = 2 * slip.mistake.weight + (algebra.form(slip.value) == new.chain.flatMap { algebra.form($0.exprs[0]) } ? 1 : 0)
            if own > rank, fit(.chain(Chain(slip.value, .equal, source.right)), new) == .same { (best, rank) = (slip.mistake, own) }
        }
        if best == nil, let m = source.matrix, let x = single(current.written) {
            if case .values(_, let values) = target(new) { best = eigenvalues(m, values) } else if let chain = new.chain { best = coefficients(m, chain.exprs[0] - chain.exprs[1], x) }
        }
        guard let best, case .chain(let right) = source.claim else { return nil }
        var correction = right.latex
        if isSolved(new), let x = single(new) { correction = solutions(source.claim, x) ?? correction }
        else if let chain = new.chain, !chain.exprs.contains(where: \.hasBrackets) { correction = Chain(tidy(right.exprs[0]), .equal, right.exprs[1]).latex }
        fail(new, current)
        return .wrong(best, correction: correction, follows: current.fault)
    }

    /// The answer of a system as a point, `(3, 2)` or `S = \{(3, 2)\}`, with its letters in alphabetical order.
    mutating func point(_ claim: Claim, _ step: Step) -> Finding? {
        guard state.known.count > 1 || !state.worked.isEmpty else { return nil }
        let names = state.known.flatMap(\.exprs).variables.sorted()
        guard (2...4).contains(names.count), !names.contains(where: { Expr.variable($0).isMatrixLike }) else { return nil }
        var points: [Claim] = [], letters: Set<String> = [], isSet = false
        func add(_ vector: Expr) -> Bool {
            guard case .matrix(let rows) = vector, rows.count == names.count, rows.allSatisfy({ $0.count == 1 && $0[0].variables.isEmpty }) else { return false }
            points.append(.all(zip(names, rows).map { .chain(Chain(.variable($0), .equal, $1[0])) }))
            return true
        }
        func collect(_ claim: Claim) -> Bool {
            switch claim {
            case .chain(let chain):
                if chain.sides.count == 1, let vector = chain.exprs.first { return add(vector) }
                // S_{1} = (3, 2)
                guard chain.isEquation, let name = chain.exprs[0].name, let letter = name.first, letter.isUppercase, state.scope.values[name] == nil else { return false }
                letters.insert(String(letter))
                return add(chain.exprs[1])
            case .any(let all), .all(let all):
                // (x, y) = (3, 2)
                let table = Dictionary(all.compactMap { part in part.chain.flatMap { chain in chain.solvedName.map { ($0, part) } } }) { a, _ in a }
                guard Set(table.keys) == Set(names), all.count == names.count, claim.exprs.allSatisfy({ $0.name != nil || $0.variables.isEmpty }) else { return all.allSatisfy(collect) }
                points.append(.all(names.map { table[$0]! }))
                return true
            default: return false
            }
        }
        switch claim {
        case .solutionSet(.finite(let all)), .member(_, .finite(let all), false):
            isSet = true
            guard all.allSatisfy(add) else { return nil }
        default: guard collect(claim), points.count > 1 || claim.chain != nil else { return nil }
        }
        guard !points.isEmpty else { return nil }
        // S and I are where graphs meet. C(3|1) below A(3|9) and B(-1|1) is the corner of a triangle.
        let isMeeting = letters.isSubset(of: ["S", "I"])
        if !isMeeting, let (_, all) = crossings(), all.allSatisfy(hasName), !points.contains(where: hasName) { return nil }
        if let finding = checkedPoints(points, isSure: isMeeting || points.count == 1 && isNextSolution(points[0]), isWhole: isSet) { return finding == .silent ? nil : finding }
        let before = state, finding = follow(points.count == 1 ? points[0] : .any(points), step)
        // Any other point may have a name as well.
        if !letters.isEmpty, !{ if case .correct = finding { return true } else { return false } }() {
            state = before
            return nil
        }
        return finding
    }
}

extension Judge {
    /// `B(-1|5)` below `x_{2} = -1`: the place of a solution that has no point yet, whatever the point is called.
    private func isNextSolution(_ point: Claim) -> Bool {
        // A(2|0) may as well be the foot of a height.
        guard let current = state.claim?.written, single(current) == "x", case let place = plainValues(point), Set(place.keys) == ["x", "y"], let x = place["x"], let height = place["y"], height != 0, let (_, all) = crossings() else { return false }
        let here = all.filter { $0["x"].map { abs(number($0.expr) - number(x)) < 1e-9 } == true }
        return here.count == 1 && !hasName(here[0])
    }

    /// Whether `A(3|9)` stands on the page for this solution.
    private func hasName(_ point: Solver.Point) -> Bool { hasName(point.mapValues(\.expr)) }

    private func hasName(_ point: Claim) -> Bool { hasName(plainValues(point)) }

    private func hasName(_ values: [String: Expr]) -> Bool {
        let place = values.sorted { $0.key < $1.key }.map { number($0.value) }
        return state.spots.contains { $0.place.count == place.count && zip($0.place, place).allSatisfy { abs(number($0) - $1) < 1e-9 } }
    }
}

private extension Expr {
    /// `(2-x)(3-x)` or `(2-x)^{2}`, which can be multiplied out.
    var hasBrackets: Bool {
        contains { node in
            switch node {
            case .product(let all): return all.contains { $0.terms.count > 1 }
            case .power(let a, _): return a.terms.count > 1
            default: return false
            }
        }
    }
}
