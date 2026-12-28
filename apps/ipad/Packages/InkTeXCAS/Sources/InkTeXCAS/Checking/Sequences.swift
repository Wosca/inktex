import Foundation

/// Sequences: what `a_{n} = 3n+2` says about `a_{5}`, `a_{n+1}-a_{n}` and `\lim a_{n}`, and what `a_{n+1} = 2a_{n}+1` says about the next term.
struct NumberSequence: Equatable {
    /// The letter that counts.
    var letter: String
    /// `n+1` for `a_{n+1} = 2a_{n}+1`
    var index: Expr
    var body: Expr
    /// Other terms stand in the formula, as in `a_{n} = a_{1}+(n-1)d`.
    var needsTerms: Bool
    /// The terms that stood on the page before the formula.
    var given: Set<String> = []
}

extension Scope {
    private static let counting: Set<String> = ["n", "k", "m"]

    /// `a` and `n+1` for `a_{n+1}`
    static func term(_ name: String) -> (base: Substring, index: Substring)? {
        guard name.hasSuffix("}"), let at = name.range(of: "_{") else { return nil }
        return (name[..<at.lowerBound], name[at.upperBound...].dropLast())
    }

    /// A whole number, `n` or `n+1`. The first term may have a value of its own, so there is nothing for 0 unless `isWhole`.
    private static func place(_ index: Substring, isWhole: Bool = false) -> Expr? {
        if let number = Int(small: index) { return number > 0 || isWhole ? Expr(number) : nil }
        if counting.contains(String(index)) { return .variable(String(index)) }
        guard index.count > 1, index.count < 8, index.contains(where: { $0 == "+" || $0 == "-" || $0.isNumber }), let tokens = Lexer.tokens(String(index)) else { return nil }
        var seen: Reading = []
        guard let place = try? ExpressionParser.parse(tokens, seen: &seen), place.variables.count == 1, counting.isSuperset(of: place.variables) else { return nil }
        return place
    }

    /// Notes the formula of a sequence.
    mutating func noteSequence(_ name: String, _ body: Expr) {
        guard name.hasSuffix("}"), let (base, index) = Self.term(name), Int(index) == nil, let place = Self.place(index), let letter = place.variables.first else { return }
        let needsTerms = body.variables.contains { Self.term($0)?.base == base }
        // f(x_{n}) may get its formula further down.
        guard !body.contains(where: { node in
            if case .apply(_, _, let places) = node { return !needsTerms || !places.contains { $0.variables.contains { Self.term($0)?.base == base } } }
            return node.isOpen
        }) else { return }
        guard needsTerms || body.depends(on: letter) && place.name != nil else { return }
        let given = values.filter { $0.value.variables.isEmpty && Self.term($0.key)?.base == base }.keys
        sequences[String(base)] = NumberSequence(letter: letter, index: place, body: body, needsTerms: needsTerms, given: Set(given))
    }

    /// The formula with the functions of the page put in: `x_{n}-\frac{x_{n}^{2}-2}{2x_{n}}` for `x_{n}-\frac{f(x_{n})}{f'(x_{n})}`
    func opened(_ sequence: NumberSequence) -> Expr {
        guard sequence.body.contains(where: { if case .apply(let f, _, _) = $0 { return functions[f] != nil } else { return false } }) else { return sequence.body }
        return resolve(sequence.body).map { node in
            guard case .evaluated(.derivative(let f, let x, let order), let y, nil, let place) = node, x == y else { return node }
            return (0..<order).reduce(f) { result, _ in result.differentiated(by: x) }.replacing(x, with: place)
        }
    }

    /// `3(n+1)+2` for `a_{n+1}`. `nil` if the page gives this term another value.
    func formula(of name: String) -> Expr? {
        guard !sequences.isEmpty, let (base, index) = Self.term(name), let known = sequences[String(base)], !known.needsTerms, let place = Self.place(index, isWhole: known.body.hasIntegral) else { return nil }
        // I_{0} for I_{n} = \int_{0}^{1}x^{n}e^{x}\,dx
        let value = put(place, into: known).map { place.isZero ? $0.map { if case .power(_, .zero) = $0 { return .one } else { return $0 } }.neat : $0 }
        guard let value, let own = values[name], own != value else { return value }
        return place.name == known.letter || Compare.values(own, value).isEqual ? value : nil
    }

    private func put(_ place: Expr, into sequence: NumberSequence) -> Expr? {
        let isBound = sequence.body.contains { if case .series(_, let k, _, _, _) = $0 { return place.depends(on: k) && k != sequence.letter } else { return false } }
        guard !isBound else { return nil }
        let value = sequence.body.replacing(sequence.letter, with: place)
        guard place.variables.isEmpty else { return value }
        // a_{n} = a\cdot q^{n-1} with a = 2 and q = 3
        let numbers = values.filter { $0.value.variables.isEmpty && value.depends(on: $0.key) }
        return numbers.isEmpty ? value : value.replacing(numbers)
    }

    /// `2\cdot 7+1` for `a_{3}` after `a_{n+1} = 2a_{n}+1` and `a_{2} = 7`.
    func following(_ name: String) -> Expr? {
        guard !sequences.isEmpty, let (base, index) = Self.term(name), let number = Int(small: index), let known = sequences[String(base)], known.needsTerms,
              let shift = (known.index.replacing(known.letter, with: .zero).fractionValue ?? .zero).int else { return nil }
        let body = opened(known)
        var terms: [String: Expr] = [:]
        for other in body.variables {
            guard let (own, index) = Self.term(other), own == base else { continue }
            guard let place = Self.place(index)?.replacing(known.letter, with: Expr(number - shift)).fractionValue?.int ?? Int(index), place != number, let value = values["\(base)_{\(place)}"], value.variables.isEmpty else { return nil }
            terms[other] = value
        }
        let value = put(Expr(number - shift), into: NumberSequence(letter: known.letter, index: known.index, body: body.replacing(terms), needsTerms: false))
        return value?.variables.isEmpty == true && value?.hasOpenPart == false ? value : nil
    }
}

extension Judge {
    /// `a_{1} = 1, q = 4` or `a_{3} = 0, a_{8} = 15` below a formula that was found from other terms: the next sequence with the same letter begins, and the terms of the last one are gone.
    mutating func startSequence(_ step: Step) {
        guard !state.scope.sequences.isEmpty, !step.isDerived, case let values = plainValues(step.claim), let base = values.keys.compactMap({ Scope.term($0)?.base }).first.map(String.init), let old = state.scope.sequences[base], !old.given.isEmpty else { return }
        let steps: Set<String> = ["d", "q", "r"], terms = values.filter { !steps.contains($0.key) }
        guard terms.count < values.count || terms.count > 1 || terms.keys.contains(where: { old.given.contains($0) && ["0", "1"].contains(Scope.term($0)?.index) }) else { return }
        // Whoever puts something into the formula gets one term wrong, hardly all of them, and none of the given ones.
        for (name, value) in terms {
            guard let own = Scope.term(name), own.base == base, let n = Int(own.index), old.needsTerms ? old.given.contains(name) : old.index.name == old.letter else { return }
            let known = old.needsTerms ? state.scope.values[name] : old.body.replacing(old.letter, with: Expr(n)).replacing(state.scope.values)
            guard let known, case .different = identity.compare(known, value, explains: false) else { return }
        }
        func isOld(_ name: String) -> Bool { steps.contains(name) || Scope.term(name).map { [base, "S", "s"].contains(String($0.base)) } == true }
        // a_{n+1} = 2a_{n}+1 also goes on from another first term.
        if !old.needsTerms || terms.count < values.count { state.scope.sequences[base] = nil }
        state.scope.values = state.scope.values.filter { !isOld($0.key) }
        (state.found, state.given) = (state.found.filter { !isOld($0.key) }, state.given.filter { !isOld($0.key) })
        state.known.removeAll { $0.variables.contains(where: isOld) }
    }

    /// `a_{3} = 2\cdot 7+1 = 15`, a term that follows from the ones before it.
    mutating func nextTerm(_ claim: Claim, _ step: Step) -> Finding? {
        guard !state.scope.sequences.isEmpty else { return nil }
        if case .all(let all) = claim { return nextTerms(all, step) }
        guard case .chain(let chain) = claim, chain.relations.allSatisfy({ $0 == .equal || $0 == .approximately }), chain.sides.count > 1, let name = chain.left?.expr.name, let value = state.scope.following(name) else { return nil }
        // a_{2} = 2a_{1}+1 = 7
        let terms = state.scope.values.filter { $0.value.variables.isEmpty && Scope.term($0.key) != nil && $0.key != name }
        let sides = [Side(value)] + chain.sides.dropFirst().map { side in side.map { Side($0.expr.replacing(terms), latex: $0.latex) } }
        guard sides.allSatisfy({ $0?.expr.variables.isEmpty == true }) else { return nil }
        let isExact = !sides.contains { $0!.expr.hasDecimals }, before = state
        let finding = self.chain(Chain(sides, chain.relations), step)
        guard isExact || finding.isAccepted || finding.isAboutExponent else {
            state = before
            return nil
        }
        state.scope.values[name] = sides.last!!.expr
        return finding
    }

    /// `x_{0} = 1, x_{1} = 1.5, x_{2} = 1.4167`, one after the other
    private mutating func nextTerms(_ all: [Claim], _ step: Step) -> Finding? {
        func isTerm(_ claim: Claim) -> Bool {
            guard let chain = claim.chain, chain.sides.count > 1, let name = chain.left?.expr.name, let (base, index) = Scope.term(name), Int(index) != nil else { return false }
            return state.scope.sequences[String(base)]?.needsTerms == true && chain.right?.expr.variables.isEmpty == true
        }
        guard all.count > 1, all.allSatisfy(isTerm) else { return nil }
        let before = state
        var result = Finding.silent
        for claim in all {
            if let finding = nextTerm(claim, step) { result = .worse(result, finding) } else if state.scope.following(claim.chain?.left?.expr.name ?? "") != nil {
                var own = step
                own.claim = claim
                let now = state, finding = withKnownValues(judge(own), claim, now)
                if finding == .silent { return .silent }
                result = .worse(result, finding)
            } else { define(claim) }
        }
        guard result == .silent else { return result }
        state = before
        return nil
    }

    /// `\frac{a_{n+1}}{a_{n}} = 2`, although it is 3 for every `n`.
    func never(_ left: Expr, _ right: Expr, _ verdict: Identity.Verdict) -> Diagnosis? {
        guard case .different = verdict, right.variables.isEmpty, let x = left.variables.first, left.variables.count == 1, isConstant(left), let value = algebra.form(left)?.constant else { return nil }
        return Diagnosis(mistake: Mistake(.arithmetic, "Work this out again: it is $\(Expr(value).latex)$ for every \(Expr.variable(x).inline).", weight: 5), right: Expr(value))
    }

    /// Whether the left side is only the name of the sequence, with its formula on the right.
    func isFormula(_ chain: Chain) -> Bool {
        guard !state.scope.sequences.isEmpty, let name = chain.left?.expr.name, let (base, index) = Scope.term(name), let known = state.scope.sequences[String(base)], index == known.letter, let right = chain.sides.dropFirst().first??.expr else { return false }
        return !right.variables.isEmpty
    }
}

private extension Finding {
    /// Another exponent is no question of rounding.
    var isAboutExponent: Bool { if case .wrong(let mistake, _, _) = self { return mistake.hint.contains("Check the exponent of") } else { return false } }
}
