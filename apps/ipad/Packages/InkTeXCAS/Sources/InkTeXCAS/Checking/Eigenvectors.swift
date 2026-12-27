import Foundation

/// `(A-2I)v = 0`: the vectors `v` that a matrix makes zero.
struct VectorEquation: Equatable {
    let name: String
    let rows: [[Rational]]
    /// The rows above each other without the ones that follow from others, with a one in front of each.
    private let steps: [(column: Int, row: [Rational])]

    static func == (a: Self, b: Self) -> Bool { a.name == b.name && a.rows == b.rows }

    /// Whether the same vectors solve both.
    func isLike(_ other: Self) -> Bool { name == other.name && steps.count == other.steps.count && steps.allSatisfy { step in other.steps.contains { $0.column == step.column && $0.row == step.row } } }

    /// `nil` if only the zero vector solves it.
    init?(_ name: String, _ rows: [[Rational]]) {
        var steps: [(column: Int, row: [Rational])] = []
        for row in rows {
            var rest = row
            for step in steps { let k = rest[step.column]; rest = zip(rest, step.row).map { $0 - k * $1 } }
            guard let column = rest.firstIndex(where: { !$0.isZero }), let first = rest[column].inverse else { continue }
            rest = rest.map { $0 * first }
            steps = steps.map { step in (step.column, zip(step.row, rest).map { $0 - step.row[column] * $1 }) } + [(column, rest)]
        }
        guard steps.count < rows[0].count else { return nil }
        (self.name, self.rows, self.steps) = (name, rows, steps)
    }

    /// A solution, the same as `v` in as many entries as possible. `nil` if there are several directions.
    func solution(like v: [Rational]) -> [Rational]? {
        let free = v.indices.filter { i in !steps.contains { $0.column == i } }
        guard free.count == 1 else { return nil }
        let base = v.indices.map { i in i == free[0] ? .one : steps.first { $0.column == i }.map { -$0.row[free[0]] } ?? .zero }
        let sizes = v.indices.filter { !base[$0].isZero && !v[$0].isZero }.compactMap { v[$0].divided(by: base[$0]) }
        func matches(_ k: Rational) -> Int { v.indices.filter { base[$0] * k == v[$0] }.count }
        guard let k = sizes.max(by: { matches($0) < matches($1) }) else { return base }
        return base.map { $0 * k }
    }
}

/// How far the search for eigenvectors has got.
struct Eigen: Equatable {
    /// `\lambda = 2`, whatever its index is
    struct Place: Equatable {
        var name: String
        var value: Expr
    }

    var equation: VectorEquation?
    /// The last one with letters for the entries of the vector
    var system: VectorEquation?
    /// No solution stands below the equation yet.
    var isOpen = false
    var isSystemOpen = false
    /// There is one solution. Another vector may be a second one, or belong to the next equations.
    var isSystemSolved = false
    /// `Mx = x` is about what stays the same, and `x_{0}, x_{1}` may be the states before.
    var hasStates = false
    /// The last vector was given below equations for its entries. The next equations belong to another one.
    var hasVector = false
    var place: Place?
    /// Every `\lambda` on the page, by its name if it has one of its own
    var values: [String: Expr] = [:]
    var placeOfEquations: Place?
}

extension Judge {
    /// Eigenvectors: `v = \begin{pmatrix}1\\-2\end{pmatrix}` below `(A-2I)v = 0`, and the next such equation for the same letter.
    mutating func eigenvector(_ chain: Chain) -> Finding? {
        guard state.scope.hasMatrices || chain.exprs.contains(where: \.hasMatrix), chain.sides.count > 1, chain.relations.allSatisfy({ $0 == .equal }) else { return nil }
        if let equation = vectorEquation(chain) {
            // Av = 2v is a statement if the page says what v is.
            if state.scope.values[equation.name] != nil, state.eigen.equation?.name != equation.name { return nil }
            state.eigen.equation = equation
            state.scope.values[equation.name] = nil
            state.eigen.isOpen = true
            return .silent
        }
        guard conditions.allSatisfy({ plainValues($0).isEmpty }), let equation = openEquation(for: chain), let last = chain.exprs.last,
              case .matrix(let v)? = try? algebra.value(state.scope.resolve(last)), v.count == equation.rows.count, v[0].count == 1, !v.allSatisfy(\.[0].isZero), case .matrix(let result)? = try? algebra.value(.product([.matrix(equation.rows.map { $0.map { Expr($0) } }), .matrix(v.map { [algebra.expr($0[0])] })])) else { return nil }
        let wrong = result.firstIndex { !$0[0].isZero }
        if wrong != nil, !state.eigen.isOpen, state.eigen.isSystemSolved || state.eigen.hasStates && chain.left?.expr.name?.contains("_") == true { return nil }
        (state.eigen.isOpen, state.eigen.isSystemSolved) = (false, true)
        define(.chain(chain))
        guard let i = wrong, !isRounded(last, solving: equation) else { return .correct() }
        let values = v.compactMap(\.[0].constant)
        guard values.count == v.count else { return .silent }
        let terms = zip(equation.rows[i], values).filter { !$0.0.isZero }.map { Expr.product([Expr($0), Expr($1)]) }
        let names = equation.name.components(separatedBy: ","), entries = Claim.all(zip(names, values).map { .chain(Chain(.variable($0), .equal, Expr($1))) })
        let mistake = Mistake(.matrixProduct, "Put the vector into the equation above: row \(i + 1) gives $\(Expr.total(terms).latex)=\(algebra.expr(result[i][0]).latex)$, not $0$.", weight: 5)
        return .wrong(misfit(entries, state.known) ?? mistake, correction: equation.solution(like: values).map { Chain(chain.exprs[0], .equal, .matrix($0.map { [Expr($0)] })).latex })
    }

    /// The equation that the vector of this line is to solve: `(A-2I)v = 0` for the same letter, or the last one for the entries `x` and `y`.
    private func openEquation(for chain: Chain) -> VectorEquation? {
        guard let letter = chain.left?.expr.name?.prefix(while: { $0 != "_" }) else { return nil }
        if state.eigen.isOpen, let equation = state.eigen.equation, letter == equation.name.prefix(while: { $0 != "_" }) { return equation }
        return state.eigen.isSystemOpen && chain.sides.count == 2 && ["v", "u", "w", "\\vec{v}", "\\vec{u}", "\\vec{w}", "\\vec{x}"].contains(String(letter)) ? state.eigen.system : nil
    }

    /// `\begin{pmatrix}0.67\\0.33\end{pmatrix}` solves `0.1p = 0.2q` up to the digits that are written.
    private func isRounded(_ vector: Expr, solving equation: VectorEquation) -> Bool {
        guard case .matrix(let v) = vector, v.joined().contains(where: \.hasDecimals) else { return false }
        let entries = v.map { $0[0].number() }, units = v.map { $0[0].hasDecimals ? WrittenNumber($0[0])?.unit ?? 0 : 0 }
        return equation.rows.allSatisfy { row in
            let gap = zip(row, entries).reduce(0) { $0 + $1.0.double * $1.1 }, room = zip(row, units).reduce(1e-9) { $0 + abs($1.0.double) * $1.1 }
            return abs(gap) <= room
        }
    }

    /// `-x+y = 0` below `v_{1} = \begin{pmatrix}1\\-2\end{pmatrix}`, which came from `2x+y = 0`: the equation for the next vector.
    mutating func enterNextVector(_ claim: Claim) {
        if isVector(claim), isHomogeneous(state.known.filter { !isSolved(.chain($0)) }) { return state.eigen.hasVector = true }
        guard let chain = claim.chain, chain.isEquation, chain.exprs.count == 2, chain.variables.count > 1 else { return }
        defer { state.eigen.hasVector = false }
        guard state.eigen.hasVector, state.claim?.written.variables == chain.variables, isHomogeneous([chain]), !state.known.contains(where: { Solver.isMultiple($0, chain) }) else { return }
        startOver()
        (state.ownLine, state.eigen.isSystemOpen) = (line, false)
    }

    /// `v = \begin{pmatrix}1\\-2\end{pmatrix}` or `x = 1, y = -2`
    private func isVector(_ claim: Claim) -> Bool {
        if let chain = claim.chain, chain.left?.expr.name != nil, case .matrix(let rows)? = chain.right?.expr { return rows.count > 1 && rows[0].count == 1 && rows.joined().allSatisfy(\.variables.isEmpty) }
        let values = plainValues(claim)
        return values.count > 1 && values.keys.contains { state.claim?.written.variables.contains($0) == true }
    }

    /// `(A-2I)v = 0` or `Av = 2v` with numbers for everything but `v`
    private func vectorEquation(_ chain: Chain, as title: String? = nil) -> VectorEquation? {
        guard chain.sides.count == 2, chain.exprs.count == 2, case .product(let all) = chain.exprs[0], let v = all.last, let name = v.name, name.first?.isLowercase == true || name.first == "\\", !name.hasPrefix("\\lambda"), !name.hasPrefix("\\mu"), !all.dropLast().contains(where: { $0.depends(on: name) }) else { return nil }
        let right = chain.exprs[1]
        guard right.isZero || right.name == "\\vec{0}" || right.unsigned.1 == v || right.factors.last == v && right.factors.dropLast().allSatisfy({ !$0.hasMatrix }) || isZeroColumn(right) else { return nil }
        var own = self
        own.state.scope.values[name] = nil
        let values = conditions.map(plainValues).reduce(into: [:]) { $0.merge($1) { $1 } }
        for n in 2...4 {
            // Column i is what the unit vector i becomes.
            let columns = (0..<n).map { i -> [Rational]? in
                let unit = Expr.matrix((0..<n).map { [$0 == i ? .one : .zero] })
                let sides = own.resolved(chain.replacing(values)).exprs.map { $0.replacing(name, with: unit) }
                guard case .matrix(let a)? = try? algebra.value(sides[0]), a.count == n, a[0].count == 1 else { return nil }
                var entries = a.map { $0[0].constant }
                if sides[1].hasMatrix, !isZeroColumn(sides[1]) {
                    guard case .matrix(let b)? = try? algebra.value(sides[1]), b.count == n, b[0].count == 1 else { return nil }
                    entries = zip(entries, b).map { a, b in a.flatMap { a in b[0].constant.map { a - $0 } } }
                }
                let numbers = entries.compactMap { $0 }
                return numbers.count == n ? numbers : nil
            }.compactMap { $0 }
            if columns.count == n { return VectorEquation(title ?? name, (0..<n).map { i in columns.map { $0[i] } }) }
        }
        return nil
    }

    /// `\begin{pmatrix}-1&1\\2&-2\end{pmatrix}\begin{pmatrix}x\\y\end{pmatrix} = 0` after the same with another matrix is about another vector.
    mutating func nextSystem(_ chain: Chain) {
        guard chain.sides.count == 2, chain.exprs.count == 2, case .product(let all) = chain.exprs[0], let column = all.last, case .matrix(let names) = column, names.allSatisfy({ $0.count == 1 && $0[0].name != nil }) else { return }
        // Av = v, Av = -v and Av = 2v
        let v = Expr.variable("\\vec{v}"), right = chain.exprs[1].map { $0 == column ? v : $0 }
        guard let equation = vectorEquation(Chain(.product(all.dropLast() + [v]), .equal, right), as: names.compactMap(\.[0].name).joined(separator: ",")) else { return }
        if let old = state.eigen.system, old.name == equation.name, !old.isLike(equation) { startOver() }
        (state.eigen.system, state.eigen.isSystemOpen, state.eigen.isSystemSolved, state.eigen.hasStates, state.eigen.hasVector) = (equation, true, false, right == v, false)
    }

    private func isZeroColumn(_ e: Expr) -> Bool {
        if case .matrix(let rows) = e { return rows.allSatisfy { $0.count == 1 && $0[0].isZero } } else { return false }
    }

    /// `\lambda_{1} = 2: 2x+y = 0` and then `\lambda_{2} = 5: -x+y = 0`: another equation for the same letters.
    mutating func enterCase(_ claim: Claim, _ step: Step) {
        func base(_ name: String) -> String { String(name.prefix { $0 != "_" }) }
        let named = isSolved(claim) ? plainValues(claim) : [:], values = step.conditions.map(plainValues).reduce(into: named) { $0.merge($1) { $1 } }
        let places = ([claim] + step.conditions).flatMap(\.chains).filter { $0.isEquation && $0.solvedName?.hasPrefix("\\lambda") == true && $0.exprs[1].variables.isEmpty }
        // \lambda = 1, 3 says nothing about their order.
        for (i, chain) in places.enumerated() { state.eigen.values[places.filter { $0.solvedName == chain.solvedName }.count > 1 ? "\(i)" : chain.solvedName!] = chain.exprs[1] }
        if values.count == 1, let (name, value) = values.first {
            let new = Eigen.Place(name: base(name), value: value)
            if new != state.eigen.place { state.eigen.isOpen = false }
            state.eigen.place = new
        } else if claim.variables.contains(where: { $0.hasPrefix("\\lambda") }) { state.eigen.place = nil }
        guard let place = state.eigen.place, claim.contains(where: { (r: Relation) in r == .equal }), claim.variables.count > 1, !claim.variables.contains(where: { base($0) == place.name }) else { return }
        if let old = state.eigen.placeOfEquations, old.name == place.name, old.value != place.value, state.claim?.written.variables == claim.variables { startOver() }
        state.eigen.placeOfEquations = place
    }
}
