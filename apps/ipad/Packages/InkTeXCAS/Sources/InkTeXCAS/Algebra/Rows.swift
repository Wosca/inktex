import Foundation

/// The span of some rows of numbers: the equations of a linear system with the right side at the end, or the rows of a matrix.
struct RowSpace {
    /// In reduced echelon form, without rows of zeros.
    private(set) var rows: [[Rational]] = []
    private(set) var pivots: [Int] = []

    init(_ all: [[Rational]]) { for row in all { add(row) } }

    var rank: Int { rows.count }
    /// `0 = 1` follows from these equations.
    var isContradiction: Bool { pivots.last.map { $0 == rows[0].count - 1 } ?? false }

    mutating func add(_ row: [Rational]) {
        let rest = rest(of: row)
        guard let pivot = rest.firstIndex(where: { !$0.isZero }), let factor = Rational.one.divided(by: rest[pivot]) else { return }
        let new = rest.map { $0 * factor }
        for i in rows.indices where !rows[i][pivot].isZero {
            let c = rows[i][pivot]
            rows[i] = zip(rows[i], new).map { $0 - c * $1 }
        }
        let at = pivots.firstIndex { $0 > pivot } ?? pivots.count
        rows.insert(new, at: at)
        pivots.insert(pivot, at: at)
    }

    /// What is left of a row after taking away multiples of these.
    func rest(of row: [Rational]) -> [Rational] {
        var row = row
        for (known, pivot) in zip(rows, pivots) where !row[pivot].isZero {
            let c = row[pivot]
            row = zip(row, known).map { $0 - c * $1 }
        }
        return row
    }

    func contains(_ row: [Rational]) -> Bool { rest(of: row).allSatisfy(\.isZero) }
}

/// Equations as rows of numbers, with a column for every product of unknowns: `2x^{2}+xy = 3` has the row `2, 1 | 3`.
struct EquationRows {
    let algebra: Algebra
    let columns: [Monomial]
    /// `nil` for an equation that is no polynomial.
    let rows: [[Rational]?]
    /// Which equations follow from which: `x+y = 5` stays as it is in every search that takes it together with another line.
    let answers = Answers()

    final class Answers {
        var known: [[Expr]: Bool] = [:]
    }

    init(_ chains: [Chain], _ algebra: Algebra) {
        let forms = chains.map { chain -> Poly? in
            guard chain.isEquation, let f = algebra.form(chain.exprs[0] - chain.exprs[1]), f.isPolynomial else { return nil }
            return f.top
        }
        let all = Set(forms.compactMap { $0 }.flatMap(\.terms.keys)).subtracting([.one])
        let columns = all.sorted(by: Monomial.precedes)
        self.algebra = algebra
        self.columns = columns
        rows = forms.map { form in form.map { p in columns.map { p.terms[$0] ?? .zero } + [-(p.terms[.one] ?? .zero)] } }
    }

    var isLinear: Bool { columns.allSatisfy { $0.degree == 1 } }

    /// Whether nothing but letters and numbers is in the equations, so that the rows say all about them. In `x-\sqrt{a} = 0`, the root goes with a letter that may have a column of its own.
    var isComplete: Bool { isLinear && !rows.contains { $0 == nil } && columns.allSatisfy { $0.powers.allSatisfy { algebra.atoms[$0.atom].name != nil } } }

    /// The term in a column, such as `-3y`, or the number on the right.
    func term(_ column: Int, _ value: Rational) -> Expr {
        column < columns.count ? algebra.expr(Poly(columns[column], value)) : algebra.number(value)
    }

    /// `6x+4y = 32`
    func chain(_ row: [Rational]) -> Chain {
        var p = Poly.zero
        for (monomial, value) in zip(columns, row) { p.add(monomial, value) }
        return Chain(algebra.expr(p), .equal, algebra.number(row[columns.count]))
    }
}
