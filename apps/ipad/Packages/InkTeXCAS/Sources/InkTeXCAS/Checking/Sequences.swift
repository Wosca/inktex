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
        if let number = Int(index) { return number > 0 || isWhole ? Expr(number) : nil }
        if counting.contains(String(index)) { return .variable(String(index)) }
        guard index.count > 1, index.count < 8, index.contains(where: { $0 == "+" || $0 == "-" || $0.isNumber }), let tokens = Lexer.tokens(String(index)) else { return nil }
        var seen: Reading = []
        guard let place = try? ExpressionParser.parse(tokens, seen: &seen), place.variables.count == 1, counting.isSuperset(of: place.variables) else { return nil }
        return place
    }

    /// Notes the formula of a sequence.
    mutating func noteSequence(_ name: String, _ body: Expr) {
        guard name.hasSuffix("}"), let (base, index) = Self.term(name), Int(index) == nil, let place = Self.place(index), let letter = place.variables.first, !body.hasOpenPart else { return }
        let needsTerms = body.variables.contains { Self.term($0)?.base == base }
        guard needsTerms || body.depends(on: letter) && place.name != nil else { return }
        sequences[String(base)] = NumberSequence(letter: letter, index: place, body: body, needsTerms: needsTerms)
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
        guard !sequences.isEmpty, let (base, index) = Self.term(name), let number = Int(index), let known = sequences[String(base)], known.needsTerms,
              let shift = Int((known.index.replacing(known.letter, with: .zero).fractionValue ?? .zero).description) else { return nil }
        var terms: [String: Expr] = [:]
        for other in known.body.variables {
            guard let (own, index) = Self.term(other), own == base else { continue }
            guard let place = Self.place(index)?.replacing(known.letter, with: Expr(number - shift)).fractionValue?.int ?? Int(index), place != number, let value = values["\(base)_{\(place)}"], value.variables.isEmpty else { return nil }
            terms[other] = value
        }
        let value = put(Expr(number - shift), into: NumberSequence(letter: known.letter, index: known.index, body: known.body.replacing(terms), needsTerms: false))
        return value?.variables.isEmpty == true ? value : nil
    }
}

extension Judge {
    /// `a_{3} = 2\cdot 7+1 = 15`, a term that follows from the ones before it.
    mutating func nextTerm(_ claim: Claim, _ step: Step) -> Finding? {
        guard !state.scope.sequences.isEmpty, case .chain(let chain) = claim, chain.relations.allSatisfy({ $0 == .equal || $0 == .approximately }), chain.sides.count > 1, let name = chain.left?.expr.name, let value = state.scope.following(name) else { return nil }
        // a_{2} = 2a_{1}+1 = 7
        let terms = state.scope.values.filter { $0.value.variables.isEmpty && Scope.term($0.key) != nil && $0.key != name }
        let sides = [Side(value)] + chain.sides.dropFirst().map { side in side.map { Side($0.expr.replacing(terms), latex: $0.latex) } }
        guard sides.allSatisfy({ $0?.expr.variables.isEmpty == true }) else { return nil }
        let isExact = !sides.contains { $0!.expr.hasDecimals }, before = state
        let finding = self.chain(Chain(sides, chain.relations), step)
        guard isExact || finding.isAccepted else {
            state = before
            return nil
        }
        state.scope.values[name] = sides.last!!.expr
        return finding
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
