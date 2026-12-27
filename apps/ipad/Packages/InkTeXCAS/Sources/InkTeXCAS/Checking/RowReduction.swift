import Foundation

extension Derivation {
    /// The last matrix of a row reduction.
    struct Rows: Equatable {
        var written: [[Rational]]
        /// Set once a slip was made.
        var truth: [[Rational]]?
        var fault: Int?
        var line: Int
        /// The unknowns of the columns if the matrix belongs to a system. The last column holds the right sides.
        var names: [String] = []
        /// The matrix that the reduction started from.
        var start: [[Rational]]
    }
}

/// Row reduction: matrices of systems and of vectors, step by step.
extension Judge {
    /// `nil` if the matrices on the line are something else, such as the result of a calculation.
    mutating func reduce(_ line: Line) -> Finding? {
        let isSingle = line.tables.count == 1 && line.tables[0].join != .arrow
        let all = line.tables.map { table in table.rows.map { $0.compactMap { algebra.form($0)?.constant } } }
        guard zip(all, line.tables).allSatisfy({ $0.map(\.count) == $1.rows.map(\.count) }) else {
            // Letters in the matrix: out of reach, but the system above still counts.
            guard line.tables.contains(where: { $0.join == .arrow }) else { return nil }
            state.rows = nil
            return .silent
        }
        // = \begin{pmatrix}...\end{pmatrix} is the result of a calculation, unless a matrix stands above.
        let isBelow = state.rows.map { $0.line == self.line - 1 && $0.written[0].count == all[0][0].count } ?? false
        if isSingle, line.tables[0].join == .equal, !isBelow { return nil }
        if isSingle, line.tables[0].join == .start, !isBelow, line.tables[0].name == nil, let above = state.expression, above.line == self.line - 1, above.written.hasMatrix || above.written.variables.contains(where: { Expr.variable($0).isMatrixLike }), !isOfSystem(all[0]) { return nil }

        var result = Finding.silent
        for (table, rows) in zip(line.tables, all) {
            let current = state.rows
            if table.name != nil {
                if case .chain(let chain)? = line.steps.first?.claim { define(.chain(chain)) }
                state.rows = isSingle ? state.rows : nil
            }
            var finding = Finding.silent
            if table.name == nil, let current = state.rows, current.written[0].count == rows[0].count, table.join != .start || isBelow {
                guard let found = step(from: current, to: rows, table.join) else { return nil }
                finding = found
            } else if table.name != nil || !isKnown(rows) {
                if let found = compare(withSystem: rows) { finding = found } else {
                    state.rows = .init(written: rows, line: self.line, start: rows)
                }
            } else { state.rows?.line = self.line }
            if state.rows == current, isSingle, table.name != nil { return nil }
            keepRows()
            result = Finding.worse(result, finding)
        }
        if isSingle, line.tables[0].name != nil, result == .silent { return nil }
        state.expression = line.tables.last.map { Strand(written: $0.matrix, line: self.line) }
        return result
    }

    private func isKnown(_ rows: [[Rational]]) -> Bool { state.rows?.written == rows }

    // MARK: The matrix of a system

    /// The equations above in the order of their letters, as rows with the right side at the end.
    private func system(_ names: [String]) -> [[Rational]]? {
        let given = state.known.filter(\.isEquation)
        // l_{21} = \frac{3}{2} is an entry of a matrix and no unknown.
        guard given.count > 1, given.count == state.known.count, !names.contains(where: { $0.hasSuffix("}") && $0.split(separator: "{").last.map { $0.count == 3 && $0.dropLast().allSatisfy(\.isNumber) } == true }) else { return nil }
        let atoms = names.map { algebra.atom(.variable($0)) }
        return zip(given, given).reduce(into: [[Rational]]?.some([])) { all, pair in
            guard let f = algebra.form(pair.0.exprs[0] - pair.0.exprs[1]), f.isPolynomial, f.top.terms.keys.allSatisfy({ $0.degree < 2 }) else { all = nil; return }
            all?.append(atoms.map { atom in f.top.coefficients(in: atom).dropFirst().first?.constant ?? .zero } + [-(f.top.terms[.one] ?? .zero)])
        }
    }

    private var unknowns: [String] {
        state.known.flatMap(\.exprs).variables.sorted { a, b in a.count == b.count ? a < b : a.count < b.count }
    }

    /// Whether the matrix has the size of the system above.
    private func isOfSystem(_ rows: [[Rational]]) -> Bool {
        let names = unknowns
        return names.count > 1 && rows.count == state.known.count && (rows[0].count == names.count + 1 || rows[0].count == names.count)
    }

    /// The matrix of the system above, or `nil` if it is another one.
    private mutating func compare(withSystem rows: [[Rational]]) -> Finding? {
        let names = unknowns
        guard isOfSystem(rows), names.count < 6, let expected = system(names) else { return nil }
        let isWhole = rows[0].count > names.count
        func begin(_ names: [String], _ truth: [[Rational]]? = nil) {
            if isWhole { state.rows = .init(written: rows, truth: truth, fault: truth == nil ? nil : line, line: line, names: names, start: truth ?? rows) }
            else { state.rows = .init(written: rows, line: line, start: rows) }
        }
        let orders = names.count < 4 ? permutations(Array(names.indices)) : [Array(names.indices)]
        for order in orders {
            let turned = expected.map { row in order.map { row[$0] } + (isWhole ? [row[names.count]] : []) }
            if isWhole ? RowSpace(turned).isSame(as: RowSpace(rows)) : turned == rows {
                begin(order.map { names[$0] })
                return .correct()
            }
        }
        var off: [(row: Int, column: Int)] = []
        for i in rows.indices { for j in rows[i].indices where rows[i][j] != expected[i][j] { off.append((i, j)) } }
        guard let first = off.first, off.count == 1 || off.count == 2 && isWhole && rows.count > 1, rows.count * rows[0].count > 2 * off.count else { return nil }
        let right = expected[first.row][first.column], place = "row \(first.row + 1), column \(first.column + 1)", equation = EquationDiagnosis.equation(state.known[first.row].exprs[0], state.known[first.row].exprs[1])
        let hint: String
        if first.column == names.count { hint = "The last column holds the right sides. Check \(place) against \(equation)." }
        else if right.isZero { hint = "There is no \(Expr.variable(names[first.column]).inline) in \(equation), so \(place) is $0$." }
        else { hint = "Check \(place): the coefficient of \(Expr.variable(names[first.column]).inline) in \(equation) is \(algebra.number(right).inline)." }
        begin(names, expected)
        if !isWhole { state.rows?.written = expected }
        return .wrong(Mistake(.matrixEntry, hint, weight: 5), correction: matrix(expected.map { isWhole ? $0 : Array($0.dropLast()) }))
    }

    func permutations(_ all: [Int]) -> [[Int]] {
        guard all.count > 1 else { return [all] }
        return all.flatMap { first in permutations(all.filter { $0 != first }).map { [first] + $0 } }
    }

    private func matrix(_ rows: [[Rational]]) -> String { Expr.matrix(rows.map { $0.map(algebra.number) }).latex }

    /// The rows count as equations from now on, also if there is a slip in them.
    private mutating func keepRows() {
        guard let rows = state.rows, rows.names.count + 1 == rows.written[0].count, !rows.names.isEmpty else { return }
        let chains = rows.written.filter { !$0.dropLast().allSatisfy(\.isZero) }.map { equation($0, rows.names) }
        if rows.fault == nil { state.worked.removeAll { $0.fault != nil } }
        state.worked = state.worked.suffix(5) + [.init(claim: .all(chains.map(Claim.chain)), fault: rows.fault)]
    }

    private func equation(_ row: [Rational], _ names: [String]) -> Chain {
        let terms = zip(row, names).filter { !$0.0.isZero }.map { value, name in
            value.isOne ? Expr.variable(name) : value == -Rational.one ? .negative(.variable(name)) : value.isNegative ? .negative(algebra.number(-value) * .variable(name)) : algebra.number(value) * .variable(name)
        }
        return Chain(.total(terms), .equal, algebra.number(row[row.count - 1]))
    }

    /// Letters for the columns of a matrix that stands alone, once an answer such as `x = 2, y = 1` names them.
    mutating func nameColumns(_ claim: Claim) {
        let isVerdict = claim == .noSolution || claim == .allReals
        guard let rows = state.rows, rows.names.isEmpty, state.known.isEmpty || state.claim == nil, claim.chains.contains(where: \.isEquation) || isVerdict else { return }
        let count = rows.written[0].count - 1
        guard count > 1, count < 6 else { return }
        let sets = [["x", "y", "z"], ["a", "b", "c", "d"], (1...count).map { "x_{\($0)}" }].filter { $0.count >= count }.map { Array($0.prefix(count)) }
        let own = claim.variables
        guard let names = own.count == count && claim.chains.allSatisfy({ $0.solvedName != nil }) ? own.sorted() : sets.first(where: { own.isSubset(of: $0) && (!own.isEmpty || isVerdict) }) else { return }
        state.rows?.names = names
        state.known = rows.start.filter { !$0.allSatisfy(\.isZero) }.map { equation($0, names) }
        state.claim = Strand(written: .all(state.known.map(Claim.chain)), line: rows.line)
        keepRows()
    }

    // MARK: One step

    /// `nil` if the two are no steps of a row reduction.
    private mutating func step(from current: Derivation.Rows, to rows: [[Rational]], _ join: Table.Join) -> Finding? {
        func go(_ fault: Int?, truth: [[Rational]]?) { state.rows = .init(written: rows, truth: truth, fault: fault, line: line, names: current.names, start: current.start) }
        let old = RowSpace(current.written), new = RowSpace(rows), width = rows[0].count
        if rows == current.written {
            go(current.fault, truth: current.truth)
            return .correct(follows: current.fault)
        }
        let isSame = old.isSame(as: new)
        if join == .equal {
            guard isSame, old.rank < width || isNatural(rows, current.written) else { return nil }
            go(current.fault, truth: current.truth)
            return .incomplete(Mistake(.matrixEntry, "These two matrices are not equal. Write $\\sim$ or an arrow between the steps of a row reduction.", isNotation: true))
        }
        if isSame {
            // As many independent rows as columns: then every such matrix leads to every other.
            let isTelling = old.rank < width || isNatural(rows, current.written)
            go(current.fault, truth: current.truth)
            return isTelling ? .correct(follows: current.fault) : .silent
        }
        if let truth = current.truth, RowSpace(truth).isSame(as: new) {
            go(nil, truth: nil)
            return .correct()
        }
        guard rows.count == current.written.count, let mistake = explain(rows, current, old, new, join) else {
            state.rows = .init(written: rows, line: line, start: rows)
            return .silent
        }
        go(current.fault ?? line, truth: current.truth ?? current.written)
        return .wrong(mistake.0, correction: matrix(mistake.right), follows: current.fault)
    }

    private func isNatural(_ rows: [[Rational]], _ old: [[Rational]]) -> Bool {
        rows.count == old.count && rows.indices.allSatisfy { old.contains(rows[$0]) || RowSlip.isStep(rows[$0], in: old, changed: $0) }
    }

    private func explain(_ rows: [[Rational]], _ current: Derivation.Rows, _ old: RowSpace, _ new: RowSpace, _ join: Table.Join) -> (Mistake, right: [[Rational]])? {
        let above = current.written, off = rows.indices.filter { !old.contains(rows[$0]) }
        let isShared = rows.contains { row in above.contains(row) && row.contains { !$0.isZero } }
        guard let first = off.first else {
            guard isShared || !current.names.isEmpty else { return nil }
            return (Mistake(.matrixEntry, "A row got lost: these rows say less than the ones above. Change only one row at a time, and use the new row from then on.", weight: 4), above)
        }
        var right = rows, found: RowSlip?
        for i in off {
            let slip = RowSlip.find(rows[i], in: above, changed: i, budget: budget)
            if let slip { right[i] = slip.right } else if off.count > 1 { return nil }
            if i == first { found = slip }
        }
        if let slip = found, isShared || slip.weight > 3 || !current.names.isEmpty { return (slip.mistake(rows[first], in: above, at: first, algebra), right) }
        guard isShared, rows.count > 1 else { return nil }
        right[first] = above[first]
        return (Mistake(.matrixEntry, "Row \(first + 1) does not come from the rows above. Do the same in every column.", weight: 3), right)
    }
}

extension RowSpace {
    /// Whether two matrices lead to each other by changing rows.
    func isSame(as other: RowSpace) -> Bool { rank == other.rank && other.rows.allSatisfy(contains) }
}
