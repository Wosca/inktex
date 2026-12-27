import Foundation

/// A line `\vec{x} = \vec{p}+r\vec{u}` with numbers: where it starts, and by how much each coordinate changes with `r`.
struct RunningLine: Equatable {
    var letter: String
    var places: [(start: Rational, step: Rational)]

    static func == (a: Self, b: Self) -> Bool { a.letter == b.letter && a.places.elementsEqual(b.places, by: ==) }

    /// `2+3r`
    func place(_ i: Int) -> Expr {
        .total([Expr(places[i].start), Expr(places[i].step) * .variable(letter)].filter { !$0.isZero }).neat
    }
}

/// The lines of a page that may be put equal.
struct RunningLines: Equatable {
    /// The last two with letters of their own
    var all: [RunningLine] = []
    /// The coordinates that stand on the page already
    var written: Set<Int> = []
}

/// Two lines that are put equal: one equation for each coordinate, `2+3r = 5-s` for the first one.
extension Judge {
    private static let names = ["\\vec{x}", "\\vec{r}", "\\mathbf{x}", "\\mathbf{r}"], order = ["first", "second", "third"]

    /// Keeps the last two lines of the page that have letters of their own.
    mutating func noteLine(_ name: String, _ value: Expr) {
        guard Self.names.contains(name), let new = runningLine(value) else { return }
        state.lines = RunningLines(all: state.lines.all.filter { $0.letter != new.letter }.suffix(1) + [new])
    }

    private func runningLine(_ e: Expr) -> RunningLine? {
        guard !e.usesCalculus, !e.hasOpenPart, case .matrix(let rows)? = try? algebra.matrix(state.scope.resolve(e)), (2...3).contains(rows.count), rows.allSatisfy({ $0.count == 1 }), let letter = rows.joined().first(where: { !$0.variables.isEmpty })?.variables.first else { return nil }
        let places = rows.compactMap { linear($0[0], [letter]) }
        return places.count == rows.count ? RunningLine(letter: letter, places: places.map { ($0[0], $0[1]) }) : nil
    }

    /// The number and the factors of the letters: `2, 3` for `2+3r`
    private func linear(_ e: Expr, _ letters: [String]) -> [Rational]? {
        guard e.variables.isSubset(of: letters), let form = algebra.form(e), form.bottom.isOne else { return nil }
        let atoms = letters.map { algebra.atom(.variable($0)) }, rest = form.top.terms.filter { $0.key != .one }
        guard rest.allSatisfy({ $0.key.degree == 1 }) else { return nil }
        return [form.top.terms[.one] ?? .zero] + atoms.map { atom in rest.first { $0.key.power(of: atom) == 1 }?.value ?? .zero }
    }

    /// `-2-2r = -5+s` for the second coordinate of two lines. What follows is worked out with these equations.
    mutating func coordinate(_ claim: Claim, _ step: Step) -> Finding? {
        guard case .chain(let chain) = claim, chain.isEquation, chain.exprs.count == 2, !step.isDerived else { return nil }
        if chain.exprs.allSatisfy({ $0.hasMatrix || state.scope.hasMatrices && $0.name == nil && !$0.variables.isEmpty }), let a = runningLine(chain.exprs[0]), let b = runningLine(chain.exprs[1]), a.letter != b.letter {
            state.lines = RunningLines(all: [a, b])
            return nil
        }
        let all = state.lines.all
        guard all.count == 2, all[0].places.count == all[1].places.count, !claim.variables.isEmpty, !isSolved(claim) else { return nil }
        let letters = all.map(\.letter), rows = Array(zip(all[0].places, all[1].places))
        /// The row that says the same, in any form
        func row(_ chain: Chain) -> Int? {
            guard chain.isEquation, chain.exprs.count == 2, let new = linear(chain.exprs[0] - chain.exprs[1], letters) else { return nil }
            return rows.indices.first { i in
                let right = [rows[i].0.start - rows[i].1.start, rows[i].0.step, -rows[i].1.step]
                guard let at = right.firstIndex(where: { !$0.isZero }), let k = new[at].divided(by: right[at]), !k.isZero else { return false }
                return zip(new, right).allSatisfy { $0 == $1 * k }
            }
        }
        // Below the vector equation itself, the rows follow from it.
        let isBelow = !Set(state.known.compactMap(row)).isSubset(of: state.lines.written) || state.known.contains { $0.exprs.contains(where: \.hasMatrix) }
        if let i = row(chain) {
            guard state.lines.written.insert(i).inserted, !isBelow else { return nil }
            add(claim)
            return .correct()
        }
        // As it is copied from the two lines, with one number or sign that is different
        let others = (state.known + state.worked.flatMap(\.claim.chains)).filter { !$0.exprs.contains(where: \.hasMatrix) && !$0.variables.isDisjoint(with: letters) }
        guard others.allSatisfy({ row($0) != nil }), let next = rows.indices.first(where: { !state.lines.written.contains($0) }) else { return nil }
        for (a, b) in [(0, 1), (1, 0)] {
            guard let left = linear(chain.exprs[0], [letters[a]]), let right = linear(chain.exprs[1], [letters[b]]) else { continue }
            let (p, q) = (all[a].places[next], all[b].places[next]), wanted = [p.start, p.step, q.start, q.step], off = zip(left + right, wanted).filter { $0 != $1 }
            guard off.count == 1 else { continue }
            let isSign = off[0].0 == -off[0].1, truth = Chain(all[a].place(next), .equal, all[b].place(next))
            state.lines.written.insert(next)
            if !isBelow { add(claim) }
            state.claim = Strand(written: claim, truth: .chain(truth), fault: line, line: line)
            return .wrong(Mistake(isSign ? .wrongSign : .vectors, "Look at the \(Self.order[next]) coordinates of both lines again: one \(isSign ? "sign" : "number") is different here.", weight: 6), correction: truth.latex)
        }
        return nil
    }

    private mutating func add(_ claim: Claim) {
        if let current = state.claim { _ = fresh(claim, current) } else { begin(claim) }
    }
}
