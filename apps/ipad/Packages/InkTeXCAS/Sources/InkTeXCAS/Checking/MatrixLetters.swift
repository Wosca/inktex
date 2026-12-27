import Foundation

/// What a page says about capital letters without entries.
struct MatrixLetters: Equatable {
    /// They are certainly matrices: `A^{T}`, `\det A`, `A\vec{x}`, `X = A^{-1}B`.
    var areMatrices = false
    /// Something is divided by one of them, so they are numbers.
    var areNumbers = false
    /// How the identity matrix is written.
    var unit = "E"
    /// Letters with a property that the calculation may rest on, such as `P` in `P^{2} = P`.
    var special: Set<String> = []
    /// Capital letters that are multiplied with each other, so `B(A-E)` is a product and no value of a function `B`.
    var names: Set<String> = []
    /// The last equation with only one of them, such as `A^{2} = E`
    var relation: Chain?
    /// `AB = BA`
    var commute = false

    /// Letters that are hardly ever used for numbers when several of them are multiplied. `PV = nRT` and `Q = CU` have others.
    private static let usual: Set<String> = ["A", "B", "C", "D", "M", "N", "P", "X", "Y", "E", "I"]

    /// The identity matrix
    static let units: Set<String> = ["E", "I", "\\mathbf{E}", "\\mathbf{I}"]

    /// `A`, `A_{1}`, `\mathbf{A}`
    static func isName(_ name: String) -> Bool {
        let base = name.hasPrefix("\\mathbf{") ? name.dropFirst(8) : name[...]
        guard let first = base.first, first.isUppercase, first.isASCII else { return false }
        return base.count == 1 || base.dropFirst().first == "_" || base.count == 2 && base.last == "}" || base.last == "'"
    }

    /// Whether a line only says that letters are matrices: `A, B \in \mathbb{R}^{2\times 2}` or "Let A and B be matrices". `false` if it says more about them, such as that they commute.
    static func areAnnounced(_ latex: String) -> Bool? {
        guard !latex.contains("\\begin"), latex.contains("atri") || latex.contains("\\in") && (latex.contains("\\mathbb{") || latex.contains("_")) else { return nil }
        let words = Set(latex.lowercased().split { !$0.isLetter }.map(String.init)).filter { $0.count > 1 }
        if words.contains(where: { $0.hasPrefix("matri") }) { return words.isSubset(of: plainWords) }
        return latex.contains("\\in") && (latex.contains("\\mathbb{") && latex.contains("^{") && latex.contains("\\times") || latex.contains("\\in M_") || latex.contains("\\in GL")) ? !latex.contains(":") : nil
    }

    private static let plainWords: Set<String> = ["text", "matrix", "matrices", "matrizen", "matriz", "matrice", "matrici", "let", "and", "be", "are", "is", "with", "given", "the", "square", "invertible", "regular", "of", "same", "size", "real",
                                                  "seien", "sei", "und", "sind", "mit", "gegeben", "quadratische", "invertierbare", "soient", "et", "des", "sean", "las", "siano", "le", "mathbb", "times", "in"]

    static func isVector(_ name: String) -> Bool { name.hasPrefix("\\vec{") || name.hasPrefix("\\mathbf{") && !isName(name) }

    /// Whether the letters of a line may be matrices.
    func mayBeMatrices(_ names: Set<String>) -> Bool { areMatrices || names.filter(Self.isName).isSubset(of: Self.usual) }

    /// Looks for signs of matrices in a line.
    mutating func note(_ exprs: [Expr], hasEntries: Bool) {
        let capitals = exprs.variables.filter(Self.isName)
        let isUsual = capitals.isSubset(of: Self.usual)
        defer { if capitals.count > 1, areMatrices || isUsual && capitals.contains("X") { names.formUnion(capitals.subtracting(MatrixLetters.units)) } }
        guard !capitals.isEmpty, !areMatrices else { return }
        let hasColumn = exprs.variables.contains { ["x", "y", "b", "c", "v"].contains($0) }
        var isDivided = false
        areMatrices = hasEntries
        for e in exprs {
            e.visit { node in
                switch node {
                case .transpose(let a), .determinant(let a): if a.variables.contains(where: Self.isName) { areMatrices = true }
                case .apply("\\operatorname{tr}", 0, let all): if all[0].variables.contains(where: Self.isName) { areMatrices = true }
                case .quotient(_, let below): if below.contains(where: { $0.name.map(Self.isName) == true }) { isDivided = true }
                case .power(let base, let n):
                    // (AB)^{-1}, X = A^{-1}B, x = A^{-1}b
                    if n.int == -1, isUsual, base.variables.contains(where: Self.isName), capitals.count > 1 || hasColumn { areMatrices = true }
                case .product(let all):
                    // A\vec{x}
                    if all.contains(.variable("A")), all.contains(where: { $0.name.map(Self.isVector) == true }) { areMatrices = true }
                    // \mathbf{A}\mathbf{X}, but q\mathbf{B} and \mathbf{E}\cdot\mathbf{B} may be vectors
                    let bold = all.compactMap(\.name).filter { $0.hasPrefix("\\mathbf{") && Self.isName($0) }
                    if bold.count > 1, bold.contains("\\mathbf{X}") { areMatrices = true }
                    // (A-E)X, A(3E-A)
                    func isUnit(_ term: Expr) -> Bool { Expr.times(term.unsigned.1.factors.filter { !$0.variables.isEmpty }).name.map(Self.units.contains) == true }
                    if isUsual, all.contains(where: { part in part.terms.count > 1 && part.terms.contains(where: isUnit) }), all.contains(where: { $0.name.map(Self.isName) == true }) { areMatrices = true }
                    // A = LU, A = QR
                    if exprs.contains(.variable("A")), all == [.variable("L"), .variable("U")] || all == [.variable("Q"), .variable("R")] { areMatrices = true }
                    // P^{-1}AP
                    if all.count > 2, let first = all.first, let last = all.last, first.isInverse != last.isInverse, first.base == last.base, first.base.name.map(Self.isName) == true { areMatrices = true }
                default: break
                }
            }
        }
        // X = \frac{B}{A} is what people write for matrices as well.
        areNumbers = !areMatrices && (isDivided && !(isUsual && capitals.contains("X")) || exprs.contains(where: Self.isAboutNumbers))
    }

    /// `\sqrt{AB}`, `\ln A` and `\mu nlI`: nobody writes this about matrices.
    private static func isAboutNumbers(_ e: Expr) -> Bool {
        func hasCapital(_ e: Expr) -> Bool { e.variables.contains(where: isName) }
        return e.contains { node in
            switch node {
            case .root(let a, _): return hasCapital(a)
            case .function(let f, let u): return (f.isTrigonometric || f == .ln || f == .log) && hasCapital(u)
            case .log(_, let u): return hasCapital(u)
            case .product(let all):
                let scalars = Set(all.compactMap(\.name).filter { name in !isName(name) && !isVector(name) && (name.first?.isLowercase == true || name.hasPrefix("\\")) && !["x", "y", "z", "u", "v", "w", "b", "e", "\\lambda"].contains(name) })
                return scalars.count > 1 && all.contains(where: hasCapital)
            default: return false
            }
        }
    }
}

/// Steps with letters for matrices: `AX+B = C`, `X = A^{-1}(C-B)`. They are tried with random matrices, for which the order matters.
extension Judge {
    /// `nil` leaves the line to the rules for numbers.
    mutating func matrixLetters(_ chain: Chain) -> Finding? {
        let names = capitals(chain)
        guard !names.isEmpty, chain.relations.allSatisfy({ $0 == .equal }) else { return nil }
        let known = names.filter(hasEntries)
        state.letters.note(chain.exprs + (state.claim?.written.exprs ?? []), hasEntries: !known.isEmpty)
        // A = -2 and Q = 1 are numbers.
        if state.scope.values.contains(where: { MatrixLetters.isName($0.key) && !MatrixLetters.units.contains($0.key) && $0.value.rational.map { $0 != 0 } == true }) { (state.letters.areNumbers, state.letters.areMatrices) = (true, false) }
        // E = P\cdot t = 2\cdot 3 is a number.
        if !state.letters.areMatrices, chain.exprs.contains(where: \.hasOrder), chain.exprs.contains(where: { $0.variables.isEmpty && !$0.isZero && $0.rational != 1 && !$0.hasMatrix }) { state.letters.areNumbers = true }
        // Pt = E and Pt = E^{2}: with a small letter next to it, E is an energy.
        let all = chain.exprs + (state.claim?.written.exprs ?? [])
        func isScaled(_ e: Expr) -> Bool { e.unsigned.1.factors.count > 1 && e.unsigned.1.factors.allSatisfy { $0.name != nil } && e.variables.contains { $0.count == 1 && $0.first!.isLowercase } }
        if !state.letters.areMatrices, all.contains(where: { if case .power(let base, let n) = $0.unsigned.1 { return base.name.map(MatrixLetters.units.contains) == true && n.int ?? 0 > 1 } else { return false } }), all.contains(where: isScaled) { state.letters.areNumbers = true }
        // Blocks in \begin{pmatrix}A&B\\0&D\end{pmatrix} are no numbers.
        if state.letters.mayBeMatrices(names), chain.exprs.contains(where: Self.hasBlocks) { return .silent }
        guard !state.letters.areNumbers, !state.letters.commute, state.letters.mayBeMatrices(names), known.count < names.count, chain.exprs.allSatisfy({ $0.size(limit: 80) < 80 }) else { return nil }
        let first = chain.sides[0] ?? state.expression.map { Side($0.written) }, sides = [first].compactMap { $0 } + chain.sides.dropFirst().compactMap { $0 }
        guard sides.count == chain.sides.count, sides.count > 1, !isAboutNumbers(chain) else { return nil }
        let exprs = sides.map(\.expr), current = chain.sides[0] == nil ? nil : state.claim, old = current?.written.chain.flatMap { $0.isEquation && $0.sides.count == 2 ? $0 : nil }
        guard mayHaveOrder(exprs + (old?.exprs ?? [])) else { return nil }
        let marked = (sides + (old?.sides.compactMap { $0 } ?? [])).contains { $0.latex.contains("I") }
        if marked { state.letters.unit = "I" }
        let order = MatrixOrder(letters: state.letters, scope: state.scope, old: old, exprs: exprs, hasUnit: marked)
        // A(x+1)+B(x-1) = 2x
        if !state.letters.areMatrices, !names.contains("X"), !order.fit(exprs) {
            state.letters.areNumbers = true
            return nil
        }
        for i in exprs.indices.dropLast() {
            let link = Chain(exprs[i], .equal, exprs[i + 1])
            let verdicts = [order.verdict(link, given: nil), order.verdict(link, given: old)]
            if verdicts.contains(true) { continue }
            if verdicts.contains(nil) { return .silent }
            return failing(link, order, isFirst: i == 0 && chain.sides[0] != nil, isChain: exprs.count > 2, last: exprs[exprs.count - 1], current)
        }
        // Every link holds.
        let last = exprs[exprs.count - 1], whole = Claim.chain(Chain(exprs[0], .equal, last))
        define(whole)
        if let current, let old, exprs[0].name != nil || !order.holds(whole.chain!, given: nil) || old == whole.chain {
            advance(whole, current)
            state.expression = Strand(written: last, line: line)
            return .correct(follows: current.fault)
        }
        let fault = chain.sides[0] == nil ? state.expression?.fault : nil
        state.expression = Strand(written: last, fault: fault, line: line)
        return .correct(follows: fault)
    }

    /// Whether the order of factors can matter. In `C = \frac{A}{d}\epsilon` nothing says that `A` and `C` are matrices, and it would not matter if they were.
    private func mayHaveOrder(_ exprs: [Expr]) -> Bool {
        guard exprs.contains(where: \.hasOrder) else { return false }
        if state.letters.areMatrices { return true }
        func isCapital(_ e: Expr) -> Bool { e.variables.contains(where: MatrixLetters.isName) }
        return exprs.contains { e in
            e.contains { node in
                switch node {
                case .product(let all): return all.filter(isCapital).count > 1 || all.contains { $0.name.map(MatrixLetters.isVector) == true }
                case .sum(let all): return all.contains { !$0.variables.isDisjoint(with: MatrixLetters.units) }
                case .power(let a, _): return isCapital(a)
                case .transpose, .determinant, .apply("\\operatorname{tr}", 0, _): return true
                default: return false
                }
            }
        }
    }

    /// `\det(A-\lambda E) = (2-\lambda)^{2}` below `\det(A-\lambda E) = (2-\lambda)(3-\lambda)-(2-\lambda)`: only numbers change.
    private func isAboutNumbers(_ chain: Chain) -> Bool {
        guard let left = chain.left?.expr, case .determinant = left else { return false }
        let old = state.claim?.written.chain.flatMap { capitals($0).isEmpty ? nil : $0 }
        guard old == nil || old?.left?.expr == left else { return false }
        return (chain.exprs.dropFirst() + (old?.exprs.dropFirst() ?? [])).allSatisfy { capitals($0.variables).isEmpty && !$0.hasMatrix }
    }

    /// A link that does not hold for matrices. If it would be fine with numbers, the order is to blame.
    private mutating func failing(_ link: Chain, _ order: MatrixOrder, isFirst: Bool, isChain: Bool, last: Expr, _ current: Strand<Claim>?) -> Finding? {
        let a = link.exprs[0], isSame = order.holds(link, given: nil, asNumbers: true)
        let isStep = !isSame && isFirst && order.old != nil && order.holds(link, given: order.old, asNumbers: true)
        let isSure = state.letters.areMatrices && !state.hasGap && state.letters.special.isDisjoint(with: link.variables)
        let rule = isSure ? order.rule(link) : nil
        // The statement itself may be a fact about these matrices.
        if isFirst, !isStep, rule == nil, !link.variables.contains(where: { state.scope.values[$0] != nil }), isFact(link, order, isSame: isSame, isCalculation: isChain) { return .silent }
        let other = isSure && !isSame && !isStep && isFirst ? order.sign(link) ?? order.solution(link) : nil
        guard isSame || isStep || rule != nil || other != nil else { return nil }
        // Without an example that fits the equation above, nothing is known about the order.
        if isStep, rule == nil, !order.isSolved(for: link) { return .silent }
        if isStep, order.isRearranged(link), let current { return fresh(.chain(link), current) }
        let slip = !isSure ? nil : rule ?? other ?? order.explain(link)
        defer { state.expression = Strand(written: last, truth: slip == nil ? nil : a, fault: slip == nil ? nil : line, line: line) }
        guard let slip else {
            if isStep, let current { advance(.chain(link), current) }
            return .silent
        }
        if slip.mistake.isNotation {
            if isStep, let current { advance(.chain(slip.right ?? link), current) }
            return .incomplete(slip.mistake, correction: slip.right?.latex)
        }
        let isNext = isStep || other != nil, right = slip.right.flatMap { $0.exprs[0] == $0.exprs[1] ? nil : $0.latex }
        if isNext, let current { fail(.chain(Chain(a, .equal, last)), current) }
        return .wrong(slip.mistake, correction: right, follows: isNext ? current?.fault : nil)
    }

    /// A matrix with products of capital letters, or with several of them next to a zero
    private static func hasBlocks(_ e: Expr) -> Bool {
        e.contains { node in
            guard case .matrix(let rows) = node, rows.count > 1, rows[0].count > 1 else { return false }
            return rows.joined().contains { $0.contains { if case .product(let all) = $0 { return all.filter { $0.name.map(MatrixLetters.isName) == true }.count > 1 } else { return false } } }
        }
    }

    /// The capital letters without `E` and `I`
    private func capitals(_ chain: Chain) -> Set<String> { capitals(chain.variables) }
    private func capitals(_ names: Set<String>) -> Set<String> { names.filter { MatrixLetters.isName($0) && !MatrixLetters.units.contains($0) } }

    /// Whether the page says what is in the matrix `name`. The determinant `D = \begin{vmatrix}2&1\\5&3\end{vmatrix}` is a number.
    private func hasEntries(_ name: String) -> Bool {
        guard let value = state.scope.values[name], value.hasMatrix else { return false }
        if case .matrix = value { return true }
        if case .matrix? = try? algebra.value(value) { return true }
        return false
    }

    /// What the rules for numbers found in a line with matrix letters.
    mutating func amongMatrices(_ finding: Finding, _ chain: Chain) -> Finding {
        // A+B \geq 2\sqrt{AB}
        guard !chain.relations.contains(where: \.isInequality), !state.letters.areNumbers, !state.letters.commute, state.letters.mayBeMatrices(chain.variables), mayHaveOrder(chain.exprs), capitals(chain).contains(where: { !hasEntries($0) }), !isAboutNumbers(chain) else { return finding }
        // AX = B, where A and B have entries
        if state.letters.areMatrices, finding == .silent, state.claim == nil, chain.isEquation, chain.sides.count == 2 { state.claim = Strand(written: .chain(chain), line: line) }
        // It is right for numbers, but matrixLetters could not say so for matrices.
        if case .correct = finding { return .silent }
        // What they write instead has products in any order.
        guard state.letters.areMatrices, case .wrong(let mistake, _?, let follows) = finding else { return finding }
        return .wrong(mistake, follows: follows)
    }

    /// Notes `AB = BA`, `P^{2} = P`, `A^{T} = A` and `A^{2} = E`, which are properties that a problem gives.
    private mutating func isFact(_ link: Chain, _ order: MatrixOrder, isSame: Bool, isCalculation: Bool) -> Bool {
        let (a, b) = (link.exprs[0], link.exprs[1]), names = link.variables.subtracting(MatrixLetters.units)
        if isSame, case .product(let p) = a, case .product(let q) = b, p.count == 2, q == p.reversed(), p.allSatisfy({ $0.name != nil }) {
            state.letters.commute = true
            return true
        }
        // A = 2E says what A is.
        let isDefinition = link.exprs.contains { names.contains($0.name ?? "") } && link.exprs.contains { $0.variables.isDisjoint(with: names) }
        // (A^{T}+B)^{T} = A+B works something out.
        let isResult = isCalculation || a.hasCompound && !b.hasCompound
        guard isSame && state.letters.areMatrices && !isResult || names.count == 1 && !isDefinition, order.isMatrix(a), order.fit([a, b]) else { return false }
        state.letters.special.formUnion(names)
        if names.count == 1 { state.letters.relation = link }
        return true
    }

    /// Properties in a list, such as `A^{T} = A, B^{T} = B`
    mutating func noteFacts(_ claims: [Claim]) {
        for case .chain(let chain) in claims where chain.isEquation && chain.sides.count == 2 && chain.variables.contains(where: MatrixLetters.isName) {
            state.letters.note(chain.exprs, hasEntries: false)
            let order = MatrixOrder(letters: state.letters, scope: state.scope, old: nil, exprs: chain.exprs, hasUnit: chain.latex.contains("I"))
            if !order.holds(chain, given: nil) { _ = isFact(chain, order, isSame: order.holds(chain, given: nil, asNumbers: true), isCalculation: false) }
        }
    }
}

extension Expr {
    var isInverse: Bool { if case .power(_, let n) = self { return n.int == -1 } else { return false } }
    fileprivate var base: Expr { if case .power(let base, _) = self { return base } else { return self } }

    /// A sum or product in brackets that something is done to: `(AB)^{T}`, `A(B+C)`
    fileprivate var hasCompound: Bool {
        contains { node in
            switch node {
            case .transpose(let a), .power(let a, _): return a.terms.count > 1 || a.factors.count > 1
            case .product(let all): return all.contains { $0.terms.count > 1 }
            default: return false
            }
        }
    }

    /// Whether the order of factors can matter here.
    fileprivate var hasOrder: Bool {
        func isMatrix(_ e: Expr) -> Bool { e.variables.contains { MatrixLetters.isName($0) || MatrixLetters.isVector($0) } }
        return contains { node in
            switch node {
            case .product(let all): return Set(all.filter { isMatrix($0) || $0.name?.first?.isLowercase == true }).count > 1 && all.contains(where: isMatrix)
            case .power(let a, let n): return isMatrix(a) && (n.int ?? 0 < 0 || a.factors.count > 1 || a.terms.count > 1)
            case .transpose, .determinant, .apply("\\operatorname{tr}", 0, _): return true
            default: return false
            }
        }
    }
}
