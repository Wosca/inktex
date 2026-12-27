import Foundation

/// Tries statements about matrix letters with random matrices, and says where the order went wrong.
struct MatrixOrder {
    let letters: MatrixLetters
    let scope: Scope
    /// The equation above
    let old: Chain?
    /// `I` is on the page, which the parser reads as 1.
    let hasUnit: Bool
    /// Which small letters can be columns, as in `Ax = b`, and not numbers, as in `aA+bB`: every choice that fits the equation above, or the line itself. The one with most columns comes first.
    private var kinds: [Set<String>] = [[]]

    init(letters: MatrixLetters, scope: Scope, old: Chain?, exprs: [Expr], hasUnit: Bool) {
        (self.letters, self.scope, self.old, self.hasUnit) = (letters, scope, old, hasUnit)
        let start = old?.exprs ?? exprs, small = Array(names(in: start + exprs).filter { !MatrixLetters.isName($0) && !MatrixLetters.isVector($0) }.sorted().prefix(6))
        let all = (0..<(1 << small.count)).map { bits in Set(small.indices.filter { bits & (1 << $0) != 0 }.map { small[$0] }) }
        let fitting = all.filter { fits(start, $0) }.sorted { ($1.count, $0.sorted().joined()) < ($0.count, $1.sorted().joined()) }
        if !fitting.isEmpty { kinds = fitting }
    }

    // MARK: Trying it out

    private func names(in exprs: [Expr]) -> Set<String> {
        var names = exprs.variables
        for name in names { names.formUnion(scope.values[name]?.variables ?? []) }
        return names
    }

    private func sample(_ names: Set<String>, _ round: Int, _ columns: Set<String>, asNumbers: Bool = false) -> MatrixSample {
        // What depends on the size, such as \det(2A) = 8\det A, holds for one of two sizes only.
        let known = names.sorted().lazyCompactMap { if case .matrix(let rows)? = scope.values[$0], rows.count == rows[0].count { return rows.count } else { return nil } }.first
        let n = asNumbers ? 1 : known ?? 3 - round
        var result = MatrixSample(size: n, readsOneAsUnit: hasUnit)
        for name in names.sorted() {
            var random = SeededRandom(Env.hash(name) &+ UInt64(round) &* 977)
            func rows(_ width: Int) -> MatrixSample.Rows { (0..<n).map { _ in (0..<width).map { _ in Double.random(in: -2...2, using: &random) } } }
            if MatrixLetters.units.contains(name) { result.values[name] = .unit(1) }
            else if MatrixLetters.isName(name) { result.values[name] = .matrix(rows(n)) }
            else if MatrixLetters.isVector(name) || columns.contains(name) || asNumbers { result.values[name] = .matrix(rows(1)) }
            else { result.values[name] = .number(Double.random(in: 0.5...2, using: &random)) }
        }
        for name in names.sorted() { if let value = scope.values[name], !(asNumbers && value.hasMatrix), !value.depends(on: name), let known = result.value(value) { result.values[name] = known } }
        return result
    }

    private func fits(_ exprs: [Expr], _ columns: Set<String>) -> Bool {
        let sample = sample(names(in: exprs), 0, columns)
        return exprs.dropFirst().allSatisfy { sample.areEqual(exprs[0], $0) != nil }
    }

    /// Whether these can be equal with matrices for the capital letters.
    func fit(_ exprs: [Expr]) -> Bool { kinds.contains { fits(exprs, $0) } }

    /// Whether the value is a matrix, and not a number such as `\det A`.
    func isMatrix(_ e: Expr) -> Bool { if case .matrix? = sample(names(in: [e]), 0, []).value(e) { return true } else { return false } }

    /// Whether `link` is true for all matrices, or for those that fit the equation above. `nil` if that depends on what is a column.
    ///
    /// - Parameter asNumbers: Whether every matrix has only one entry, so that the order does not matter.
    func verdict(_ link: Chain, given old: Chain?, asNumbers: Bool = false) -> Bool? {
        let names = names(in: link.exprs + (old?.exprs ?? []))
        guard names.count < 10 else { return false }
        // Nothing is certain without the numbers in a matrix that the page gives.
        let start = sample(names, 0, kinds[0])
        if names.contains(where: { name in scope.values[name].map { $0.hasMatrix && start.value($0) == nil } == true }) { return nil }
        func holds(_ columns: Set<String>) -> Bool {
            (0..<2).allSatisfy { round in
                var sample = sample(names, round, columns, asNumbers: asNumbers)
                guard old.map({ fill(&sample, $0, for: link) }) ?? true else { return false }
                return sample.areEqual(link.exprs[0], link.exprs[1]) == true
            }
        }
        if asNumbers || holds(kinds[0]) { return asNumbers ? holds([]) : true }
        return kinds.dropFirst().contains(where: holds) ? nil : false
    }

    /// Chooses one letter so that the equation above holds.
    private func fill(_ sample: inout MatrixSample, _ old: Chain, for link: Chain) -> Bool {
        // A letter on its own is easiest to find.
        func rank(_ name: String) -> (Int, String) { ([old, link].firstIndex { $0.exprs.contains(.variable(name)) } ?? 2, name) }
        let free = old.variables.filter { !MatrixLetters.units.contains($0) && scope.values[$0]?.hasMatrix != true }.sorted { rank($0) < rank($1) }
        // A = QR, where the page says what all three are
        if free.isEmpty { return sample.areEqual(old.exprs[0], old.exprs[1]) == true }
        return free.contains { sample.solve(old.exprs[0], old.exprs[1], for: $0) }
    }

    /// Whether there are matrices for the equation above. `B+1` in it has no value at all, which says nothing about them.
    func isSolved(for link: Chain) -> Bool {
        guard let old else { return true }
        let names = names(in: link.exprs + old.exprs)
        return kinds.contains { columns in
            (0..<2).allSatisfy { round in
                var sample = sample(names, round, columns)
                return sample.areEqual(old.exprs[0], old.exprs[1]) == nil || fill(&sample, old, for: link)
            }
        }
    }

    func holds(_ link: Chain, given old: Chain?, asNumbers: Bool = false) -> Bool { verdict(link, given: old, asNumbers: asNumbers) == true }

    private func holds(_ a: Expr, _ b: Expr) -> Bool { holds(Chain(a, .equal, b), given: old) }

    /// Whether `link` is the equation above with the factors on one side in another order, as in a list of questions: `AX = B`, `XA = B`.
    func isRearranged(_ link: Chain) -> Bool {
        guard let old, old.exprs.contains(link.exprs[0]) || old.exprs.contains(link.exprs[1]) || link.exprs[0].terms.count == old.exprs[0].terms.count else { return false }
        func leaves(_ e: Expr) -> [String] {
            var own = e.name.map { [$0] } ?? []
            if case .transpose = e { own = ["T"] } else if e.isInverse { own = ["-1"] }
            return own + e.children.flatMap(leaves)
        }
        return !link.exprs.contains { $0.name.map(MatrixLetters.isName) == true && !old.exprs.contains($0) } && zip(link.exprs, old.exprs).allSatisfy { leaves($0).sorted() == leaves($1).sorted() }
    }

    // MARK: Explaining

    /// What is wrong with a link that would be right with numbers.
    func explain(_ link: Chain) -> (mistake: Mistake, right: Chain?)? {
        let (a, b) = (link.exprs[0], link.exprs[1])
        if let found = rule(link) { return found }
        func written(_ side: Int, _ e: Expr) -> Chain { side == 0 ? Chain(e, .equal, b) : Chain(a, .equal, e) }
        func test(_ side: Int, _ e: Expr) -> Bool { side == 0 ? holds(e, b) : holds(a, e) }
        for side in [1, 0] {
            for (e, inverse, isLeft) in undivided(link.exprs[side]) where test(side, e) {
                return (Mistake(.matrixProduct, "Matrices cannot be divided. Multiply both sides by \(inverse.inline) from the \(isLeft ? "left" : "right").", weight: 7), written(side, e))
            }
        }
        if link.exprs.contains(where: { !undivided($0).isEmpty }) { return (Mistake(.matrixProduct, "Matrices cannot be divided. Multiply by the inverse, and mind the side.", weight: 6), nil) }
        var numbers: [Expr] = []
        let marked = [a, b].map { withUnit($0, &numbers) }
        if let number = numbers.first, holds(marked[0], marked[1]) {
            let unit = Expr.variable(letters.unit)
            return (Mistake(.matrixShape, "A number cannot be added to a matrix or taken away from it. Write \((number.isOne ? unit : number * unit).inline) instead of \(number.inline).", isNotation: true), Chain(marked[0], .equal, marked[1]))
        }
        for side in [1, 0] {
            for (e, factors) in reordered(link.exprs[side]) where test(side, e) {
                var hint = "The order matters with matrices: $AB$ and $BA$ are different."
                if let inverse = factors.first(where: \.isInverse) ?? factors.last(where: \.isInverse), factors.count > 1 {
                    let isLeft = factors[0] == inverse
                    if isLeft || factors[factors.count - 1] == inverse { hint = "The order matters with matrices: \(inverse.inline) comes from the \(isLeft ? "left" : "right") on both sides." }
                }
                return (Mistake(.matrixProduct, hint, weight: 7), written(side, e))
            }
        }
        if let found = sign(link) { return found }
        func hasFactor(_ e: Expr) -> Bool { e.contains { if case .product(let all) = $0 { return all.contains { $0.terms.count > 1 } } else { return false } } }
        var hint = "The order matters with matrices: $AB$ and $BA$ are different."
        // A^{T}A-2A^{T}B+B^{T}B
        if b.terms.contains(where: { $0.unsigned.1.factors[0].int == 2 }), hasFactor(a) { hint = "$AB$ and $BA$ are different matrices, so such products cannot be put together." }
        else if hasFactor(b), !hasFactor(a) { hint = "A matrix can only be taken out if it stands on the same side of every product." }
        return (Mistake(.matrixProduct, hint, weight: 6), a.name.flatMap(isolated).map { Chain(a, .equal, $0) })
    }

    /// A term with the wrong sign, or an inverse too many.
    func sign(_ link: Chain) -> (mistake: Mistake, right: Chain?)? {
        if let found = copied(link) { return found }
        for side in [1, 0] {
            let versions: [(Expr, Expr)] = link.exprs[side].changed { node in
                if case .power(let base, _) = node, node.isInverse { return [(base, node)] }
                let terms = node.terms
                return terms.indices.map { i in
                    let (isNegative, size) = terms[i].unsigned
                    return (.total(terms[..<i] + [isNegative ? size : .negative(size)] + terms[(i + 1)...]), terms[i])
                }
            }
            for (new, term) in versions.prefix(20) where !new.contains(where: { if case .power(_, let n) = $0 { return n.isOne } else { return false } }) {
                let right = side == 0 ? Chain(new, .equal, link.exprs[1]) : Chain(link.exprs[0], .equal, new)
                guard holds(right, given: old) else { continue }
                if term.isInverse { return (Mistake(.matrixProduct, "Check the sign of the exponent in \(term.inline).", weight: 7), right) }
                let hasMoved = old?.exprs.contains { $0.terms.contains(term) } == true, size = term.unsigned.1
                return (Mistake(.signOnMoving, hasMoved ? EquationDiagnosis.signHint(size) : "Check the sign of \(size.inline).", weight: 7), right)
            }
        }
        return nil
    }

    /// `A^{-1}\vec v = 2\vec v` or `A^{2}\vec v = 2\vec v` below `A\vec v = 2\vec v`, and `\det A^{-1} = 2` below `\det A = 2`: what holds for `A` was copied.
    private func copied(_ link: Chain) -> (mistake: Mistake, right: Chain?)? {
        guard let old, case let (a, b, value, wrong) = (old.exprs[0], link.exprs[0], old.exprs[1], link.exprs[1]) else { return nil }
        func raised(_ c: Expr, _ n: Int) -> Expr { c.rational?.raised(to: n).map { Expr($0) } ?? (n == -1 ? .quotient(.one, c) : .power(c, Expr(n))) }
        if case .determinant(let m) = a, case .determinant(.power(m, let k)) = b, let n = k.int, value == wrong, !value.isZero {
            return (Mistake(.determinant, n == -1 ? "$\\det A^{-1}=\\frac{1}{\\det A}$." : "$\\det A^{\(n)}=(\\det A)^{\(n)}$.", weight: 7), Chain(b, .equal, raised(value, n)))
        }
        guard case .product(let p) = a, case .product(let q) = b, p.count == 2, q.count == 2, p[1] == q[1], case .power(p[0], let k) = q[0], let n = k.int, n == -1 || n > 1 else { return nil }
        let (m, v, own) = (p[0], p[1], q[0])
        /// `-3` for `-3\vec v`
        func factor(_ e: Expr) -> Expr? {
            var rest = e.unsigned.1.factors
            guard let i = rest.firstIndex(of: v) else { return nil }
            rest.remove(at: i)
            return e.unsigned.isNegative ? Expr.times(rest).negated : .times(rest)
        }
        guard let c = factor(value) else {
            guard n == -1, value == wrong else { return nil }
            return (Mistake(.matrixProduct, "\(own.inline) from the left on both sides takes \(m.inline) away from \(v.inline). It stays on the other side.", weight: 7), Chain(v, .equal, .multiply([own, value])))
        }
        guard !c.isOne, let d = factor(wrong), d == c || c.rational != nil && [.multiply([Expr(n), c]), raised(c, n).negated].contains(where: { $0.rational == d.rational }) else { return nil }
        let start = "Multiplying by \(m.inline) brings the factor \(c.inline)"
        let hint = n == -1 ? start + ", and \(own.inline) undoes that: divide by \(c.inline) here." : start + " every time, and \(own.inline) does it $\(n)$ times: $\(Expr.power(c, k).latex)$."
        return (Mistake(.matrixProduct, hint, weight: 7), Chain(b, .equal, .multiply([raised(c, n), v])))
    }

    /// A wrong result for a letter of the equation above.
    func solution(_ link: Chain) -> (mistake: Mistake, right: Chain?)? {
        guard let name = link.exprs[0].name, let old, link.variables.subtracting(MatrixLetters.units).isSubset(of: old.variables), let right = isolated(name) else { return nil }
        // Q = \begin{pmatrix}...\end{pmatrix} below A = QR says what Q is as long as nothing is known about R.
        if link.exprs[1].variables.isEmpty, right.variables.contains(where: { scope.values[$0] == nil && !MatrixLetters.units.contains($0) }) { return nil }
        let chain = Chain(link.exprs[0], .equal, right)
        if let (mistake, _) = Self.slip(in: right, { holds(Chain($0, .equal, link.exprs[1]), given: nil) }) { return (mistake, chain) }
        return (Mistake(.differentSolution, old.exprs[0] == link.exprs[0] ? "This is not the same as in the line above." : "Put this into the line above to check. The two sides differ."), chain)
    }

    /// What the equation above gives for `name`, with every product in its order: `X = A^{-1}(C-B)`.
    func isolated(_ name: String) -> Expr? {
        guard let old else { return nil }
        func isIn(_ e: Expr) -> Bool { e.variables.contains(name) }
        func negative(_ e: Expr) -> Expr { e.unsigned.isNegative ? e.unsigned.1 : .negative(e) }
        func isScalar(_ e: Expr) -> Bool { !e.variables.contains { MatrixLetters.isName($0) || MatrixLetters.isVector($0) } }
        func inverse(_ all: [Expr]) -> [Expr] { all.isEmpty ? [] : [.power(.times(all), .minusOne)] }
        /// `AX+X` as `(A+E)X`
        func collected(_ terms: [Expr]) -> Expr? {
            guard terms.count > 1 else { return terms.first }
            let x = Expr.variable(name)
            func coefficients(_ rest: ([Expr]) -> ArraySlice<Expr>?) -> Expr? {
                var result: [Expr] = []
                for term in terms {
                    let (isNegative, size) = term.unsigned
                    guard let others = rest(size.factors), !others.contains(where: isIn) else { return nil }
                    let factors = others.allSatisfy(isScalar) ? others + [.variable(letters.unit)] : others
                    result.append(isNegative ? .negative(.times(Array(factors))) : .times(Array(factors)))
                }
                return .total(result)
            }
            if let left = coefficients({ $0.last == x ? $0.dropLast() : nil }) { return .product([left, x]) }
            return coefficients { $0.first == x ? $0.dropFirst() : nil }.map { .product([x, $0]) }
        }
        let (left, right) = (old.exprs[0].terms, old.exprs[1].terms)
        guard var side = collected(left.filter(isIn) + right.filter(isIn).map(negative)) else { return nil }
        let others = (right.filter { !isIn($0) } + left.filter { !isIn($0) }.map(negative)).filter { !$0.isZero }
        var rest = Expr.total(others)
        for _ in 0..<12 where side.name != name {
            switch side {
            case .negative(let a): (side, rest) = (a, .total(rest.terms.map(negative)))
            case .sum(let all):
                guard let new = collected(all.filter(isIn)) else { return nil }
                (side, rest) = (new, .total(rest.terms + all.filter { !isIn($0) }.map(negative)))
            case .product(let all):
                guard let i = all.firstIndex(where: isIn), !all[(i + 1)...].contains(where: isIn) else { return nil }
                let scalars = all.filter(isScalar), before = all[..<i].filter { !isScalar($0) }, after = all[(i + 1)...].filter { !isScalar($0) }
                let factor = Expr.times(scalars), inverted = factor.rational.flatMap { Rational(1).divided(by: $0) }.map { Expr($0) } ?? .quotient(.one, factor)
                rest = .times((scalars.isEmpty ? [] : [inverted]) + inverse(before) + rest.factors + inverse(after))
                side = all[i]
            case .quotient(let a, let b):
                guard isScalar(b) else { return nil }
                (side, rest) = (a, .times(b.factors + rest.factors))
            case .transpose(let a): (side, rest) = (a, .transpose(rest))
            case .power(let a, let n):
                guard n.int == -1 else { return nil }
                (side, rest) = (a, .power(rest, .minusOne))
            default: return nil
            }
        }
        return side.name == name && holds(Chain(side, .equal, rest), given: old) ? rest : nil
    }

    /// A rule for numbers that was used for matrices.
    func rule(_ link: Chain) -> (mistake: Mistake, right: Chain?)? {
        let (a, b) = (link.exprs[0], link.exprs[1])
        let known = old.flatMap { old in old.exprs[0].name.map { a.replacing($0, with: old.exprs[1]) } }
        for start in [a, known ?? scope.resolve(a)] {
            if let (mistake, right) = Self.slip(in: start, { holds(Chain($0, .equal, b), given: nil) }) { return (mistake, Chain(a, .equal, right)) }
        }
        // The size is not known for \det(2A) = 2\det A.
        if case .determinant(.product(let all)) = a, let c = all[0].int, abs(c) > 1, b == .product([all[0], .determinant(.times(Array(all.dropFirst())))]) {
            return (Mistake(.determinant, "$\\det(cA)=c^{n}\\det A$: each of the $n$ rows brings the factor with it.", weight: 7), Chain(a, .equal, .product([.power(all[0], .variable("n"))] + b.factors.dropFirst())))
        }
        return nil
    }

    /// `A-\lambda E` for `A-\lambda`, with the numbers that the identity matrix was missing from
    private func withUnit(_ e: Expr, _ numbers: inout [Expr]) -> Expr {
        let unit = Expr.variable(letters.unit)
        return e.map { node in
            guard case .sum(let all) = node, case let isMatrix = all.map({ $0.variables.contains(where: MatrixLetters.isName) }), isMatrix.contains(true), isMatrix.contains(false) else { return node }
            return .sum(zip(all, isMatrix).map { term, isMatrix in
                let (isNegative, size) = term.unsigned
                guard !isMatrix, !size.variables.contains(where: MatrixLetters.isVector) else { return term }
                numbers.append(size)
                let new = size.isOne ? unit : size * unit
                return isNegative ? .negative(new) : new
            })
        }
    }

    /// `A^{-1}B` and `BA^{-1}` for `\frac{B}{A}`, with the inverse and whether it stands on the left.
    private func undivided(_ e: Expr) -> [(Expr, Expr, Bool)] {
        guard case .quotient(let a, let b) = e, b.variables.contains(where: MatrixLetters.isName) else { return [] }
        let inverse = Expr.power(b, .minusOne)
        return [(.product([inverse] + a.factors), inverse, true), (.product(a.factors + [inverse]), inverse, false)]
    }

    /// The same products with their factors in another order.
    private func reordered(_ e: Expr) -> [(Expr, [Expr])] {
        Array(e.changed { node in
            guard case .product(let all) = node, all.count < 5 else { return [] }
            return Self.orders(all).dropFirst().map { (.product($0), $0) }
        }.prefix(60))
    }

    private static func orders(_ all: [Expr]) -> [[Expr]] {
        guard all.count > 1 else { return [all] }
        return all.indices.flatMap { i -> [[Expr]] in
            var rest = all
            let first = rest.remove(at: i)
            return orders(rest).map { [first] + $0 }
        }
    }

    // MARK: Rules

    /// A rule for numbers in `e` that does not hold for matrices, if `gives` says that this is what was written.
    static func slip(in e: Expr, _ gives: (Expr) -> Bool) -> (mistake: Mistake, right: Expr)? {
        var found: (Mistake, Expr)?
        func walk(_ node: Expr, _ rebuild: (Expr) -> Expr) {
            for (wrong, right, hint) in rules(node) where found == nil && gives(rebuild(wrong)) { found = (Mistake(.matrixProduct, hint, weight: 7), rebuild(right)) }
            let children = node.children
            for i in children.indices where found == nil {
                walk(children[i]) { new in
                    var all = children
                    all[i] = new
                    return rebuild(node.with(all))
                }
            }
        }
        walk(e) { $0 }
        return found
    }

    /// What people write for `node`, what it is, and why.
    private static func rules(_ node: Expr) -> [(wrong: Expr, right: Expr, hint: String)] {
        switch node {
        case .power(.sum(let all), let n) where all.count == 2 && n.int == 2:
            let (a, b) = (all[0], all[1].unsigned.1), isMinus = all[1].unsigned.isNegative, sign = isMinus ? "-" : "+"
            func term(_ e: Expr) -> Expr { isMinus ? .negative(e) : e }
            let squares: [Expr] = [.power(a, .two), .power(b, .two)], right = Expr.sum([squares[0], term(.product([a, b])), term(.product([b, a])), squares[1]])
            let rule = "$(A\(sign)B)^{2}=A^{2}\(sign)AB\(sign)BA+B^{2}$", missing = "The middle terms are missing: \(rule)."
            return [(.sum([squares[0], term(.product([.two, a, b])), squares[1]]), right, "$AB$ and $BA$ are different matrices, so the two middle terms cannot be put together: \(rule)."),
                    (.sum(squares), right, missing)] + (isMinus ? [(.sum([squares[0], .negative(squares[1])]), right, missing)] : [])
        case .power(.product(let all), let n) where n.int == -1:
            let parts = all.map { Expr.power($0, n) }
            return [(.product(parts), .product(parts.reversed()), "Undoing a product turns the order around: $(AB)^{-1}=B^{-1}A^{-1}$.")]
        case .power(.product(let all), let n) where n.int ?? 0 > 1:
            return [(.product(all.map { .power($0, n) }), .product((0..<n.int!).flatMap { _ in all }), "$(AB)^{2}$ is $ABAB$. The factors cannot change places to make $A^{2}B^{2}$ of it.")]
        case .power(.sum(let all), let n) where n.int == -1:
            return [(.sum(all.map { .power($0, n) }), node, "The inverse of a sum is not the sum of the inverses. Add first, then invert.")]
        case .transpose(.product(let all)):
            let parts = all.map(Expr.transpose)
            return [(.product(parts), .product(parts.reversed()), "Transposing a product turns the order around: $(AB)^{T}=B^{T}A^{T}$.")]
        case .product(let all) where all.count == 2 && all.filter({ $0.terms.count > 1 }).count == 1:
            // A(B+C) = AB+C
            let i = all[0].terms.count > 1 ? 1 : 0, factor = all[i], terms = all[1 - i].terms
            func product(_ term: Expr) -> Expr {
                let (isNegative, size) = term.unsigned, whole = Expr.product(i == 0 ? [factor] + size.factors : size.factors + [factor])
                return isNegative ? .negative(whole) : whole
            }
            return terms.indices.map { k in (.sum(terms.enumerated().map { $0 == k ? product($1) : $1 }), .sum(terms.map(product)), "\(factor.inline) multiplies every term in the brackets.") }
        case .product(let all):
            // (A+B)(A-B)
            guard all.count == 2, case .sum(let p) = all[0], case .sum(let q) = all[1], p.count == 2, q.count == 2, p[0] == q[0], p[1].unsigned.1 == q[1].unsigned.1, p[1].unsigned.isNegative != q[1].unsigned.isNegative else { return [] }
            let (a, b) = (p[0], p[1].unsigned.1), squares: [Expr] = [.power(a, .two), .negative(.power(b, .two))]
            func term(_ e: Expr, _ isNegative: Bool) -> Expr { isNegative ? .negative(e) : e }
            let right = Expr.sum([squares[0], term(.product([a, b]), q[1].unsigned.isNegative), term(.product([b, a]), p[1].unsigned.isNegative), squares[1]])
            return [(.sum(squares), right, "The middle terms $AB$ and $BA$ are different matrices, so they do not cancel.")]
        case .determinant(.sum(let all)):
            return [(.sum(all.map { $0.unsigned.isNegative ? .negative(.determinant($0.unsigned.1)) : .determinant($0) }), node, "The determinant of a sum is not the sum of the determinants.")]
        case .apply(let name, 0, let all) where name == "\\operatorname{tr}" && all[0].factors.count > 1:
            return [(.product(all[0].factors.map { .apply(name, primes: 0, [$0]) }), node, "The trace of a product is not the product of the traces.")]
        default: return []
        }
    }
}
