import Foundation

/// A sequence with a first term and the same step from each term to the next: `a_{1} = 3, d = 4` or `a_{1} = 3, q = 2`.
private struct Progression {
    var base: String
    /// The index of the first term, 0 or 1
    var start: Int
    var first: Expr
    var name: String
    var step: Expr
    var isGeometric: Bool

    /// `3+9\cdot 4`, `3\cdot 2^{9}` with 9 steps
    func term(steps: Int) -> Expr { isGeometric ? first * .raise(step, Expr(steps)) : first + Expr(steps) * step }
}

extension Judge {
    /// What `K_{5}`, `a_{10}`, `S_{10}`, `q` or `d` has to be for the sequence on the page.
    func termsOfSequences(_ chain: Chain, _ first: Expr, _ before: Derivation) -> [KnownValue] {
        guard let name = chain.left?.expr.name else { return [] }
        guard let (base, index) = Scope.term(name) else { return ["d", "q", "r"].contains(name) ? steps(name, before) : [] }
        // Another sequence starts on this line.
        if before.scope.sequences[String(base)] != nil, state.scope.sequences[String(base)] == nil { return [] }
        if index == "\\infty" { return progressions(before).filter(\.isGeometric).compactMap(Self.allTerms) }
        guard let k = Int(index), k >= 0, k < 1000 else { return [] }
        if let value = formulaValue(String(base), k, chain, first, before) { return [value] }
        let all = progressions(before), own = all.filter { $0.base == base && k > $0.start }
        let grown = growth(String(base), k, before)
        if !own.isEmpty || !grown.isEmpty { return own.map { Self.term(k, of: $0) } + grown }
        let listed = listed(String(base), before)
        guard ["S", "s"].contains(base), k > 1, Set(all.map(\.base)).count < 2 else {
            // 4 may be a_{1} or a_{0}.
            if let listed, k > 3 { return [KnownValue(right: listed.term(steps: k - 1), way: listed.term(steps: k - 1))] }
            let from = later(before).filter { $0.base == base && $0.start != k }
            return from.isEmpty ? next(String(base), k, before) : from.map { k > $0.start ? Self.term(k, of: $0) : Self.back(to: k, from: $0) }
        }
        var known = all.isEmpty ? written(before) : all
        if known.isEmpty, let listed { known = [listed] }
        // \frac{10}{2}(5+35) with a_{10} = 35 from above, which was wrong
        let followed = before.ownValues.isEmpty ? [] : known.compactMap { all -> KnownValue? in
            guard !all.isGeometric, let last = before.ownValues["\(all.base)_{\(k)}"], last.value.variables.isEmpty else { return nil }
            return KnownValue(right: Expr(k) / .two * ((before.scope.values["\(all.base)_{1}"] ?? all.first) + last.value), isGuess: true, fault: last.line)
        }
        return all.isEmpty && known.isEmpty ? total(k, before) : known.filter { $0.start == 1 }.compactMap { Self.sum(k, of: $0, before) } + followed
    }

    /// `1000\cdot 1.03^{5}` for `K_{5}` after `K_{n} = K_{0}q^{n}`, if the page has all numbers for it.
    private func formulaValue(_ base: String, _ k: Int, _ chain: Chain, _ first: Expr, _ before: Derivation) -> KnownValue? {
        guard let known = before.scope.sequences[base], case let formula = before.scope.opened(known), !formula.usesCalculus, !formula.hasMatrix, formula.size(limit: 60) < 60, let shift = known.index.replacing(known.letter, with: .zero).fractionValue?.int else { return nil }
        func put(_ n: Int, _ body: Expr) -> Expr? {
            var values: [String: Expr] = [:]
            for name in body.variables {
                if name == known.letter { values[name] = Expr(n); continue }
                var other = name
                if let (own, index) = Scope.term(name), index.contains(known.letter) {
                    // The a_{n} in S_{n} is a_{10} in S_{10}.
                    guard let place = index == known.letter ? n : index == known.letter + "-1" ? n - 1 : index == known.letter + "+1" ? n + 1 : nil else { return nil }
                    other = "\(own)_{\(place)}"
                }
                guard other != "\(base)_{\(k)}", let value = before.scope.values[other] ?? before.given[other] ?? before.scope.formula(of: other), value.variables.isEmpty, !value.hasPlusMinus else { return nil }
                values[name] = value
            }
            // The i in K_{0}(1+i)^{n} is a rate if the page gives it a value.
            return body.isComplex ? before.scope.values["i"].map { rate in body.replacing(values).map { $0 == .i ? rate : $0 } } : body.replacing(values)
        }
        guard let right = put(k - shift, formula), right.number().isFinite else { return nil }
        var slips: [KnownValue.Slip] = []
        let letter = known.letter, n = k - shift, name = "\(base)_{\(k)}"
        // 3+4\cdot 10 for a_{10} = 3+4(10-1): the exponent or factor n-1 is what went wrong.
        let before1 = Expr.variable(letter) - 1, isOnlyBefore = formula.contains { $0 == before1 } && !formula.map { $0 == before1 ? .one : $0 }.depends(on: letter)
        for m in [n - 1, n + 1] where m >= 0 {
            guard let value = put(m, formula) else { continue }
            slips.append(.init(value, .substitution, isOnlyBefore ? "For $\(name)$ put in $\(letter)=\(n)$: then $\(letter)-1$ is $\(n - 1)$, not $\(m - 1)$." : "For $\(name)$ put in $\(letter)=\(n)$, not $\(m)$."))
        }
        var power: (Expr, Expr)?
        let flat = formula.map { node -> Expr in
            guard case .power(let a, let e) = node, e.depends(on: letter) else { return node }
            power = (a, e)
            return a * e
        }
        if let (a, e) = power, let base = put(n, a), let whole = put(n, e).map(tidy), let count = whole.fractionValue {
            if let value = put(n, flat) { slips.append(.init(value, .addedExponents, "\(Expr.power(base, whole).inline) means $\(count)$ factors \(base.inline), not \(Expr.product([base, whole]).inline).")) }
            // 1.3 or 0.03 for 1+\frac{3}{100}
            if base.terms.count == 2, base.terms[0].isOne, let q = algebra.form(base)?.constant, case let rate = q - .one, rate.magnitude.double < 0.2, !rate.isZero {
                for wrong in [rate.magnitude.double < 0.1 ? .one + rate * 10 : nil, rate.magnitude].compactMap({ $0 }) {
                    guard let value = put(n, formula.replacing(part: a, with: Expr(wrong))) else { continue }
                    slips.append(.init(value, .substitution, "\(base.inline) is $\(Difference.text(q.double))$, not $\(Difference.text(wrong.double))$."))
                }
            }
        }
        // a_{1} may be given with another value than the formula has.
        let isGiven = first.steps == 0 && (chain.sides.count > 2 || before.scope.values[name] != nil || k <= 1)
        return KnownValue(right: right, way: right, slips: slips, doubt: isGiven ? nil : Mistake(.substitution, "Put $\(letter)=\(n)$ into $\(Expr.variable("\(base)_{\(known.index.latex)}").latex)=\(known.body.latex)$ again.", weight: 5))
    }

    private static let letters: Set<String> = ["a", "b", "c", "g", "u", "v", "w", "A", "B", "G", "K", "N", "P"]

    /// The sequences with a first term and a step on the page.
    private func progressions(_ before: Derivation) -> [Progression] {
        let values = before.scope.values.filter { $0.value.variables.isEmpty && !$0.value.hasMatrix && !$0.value.isComplex && !$0.value.hasPlusMinus }
        let steps = ["d", "q", "r"].compactMap { name in values[name].map { (name, $0) } }
        guard !steps.isEmpty else { return [] }
        return values.keys.sorted().flatMap { name -> [Progression] in
            guard let (base, index) = Scope.term(name), index == "1" || index == "0" && values["\(base)_{1}"] == nil, Self.letters.contains(String(base)), let start = Int(index), let first = values[name] else { return [] }
            // v_{0} = 20, d = 100 is a car.
            return steps.filter { base != "v" || $0.0 != "d" }.flatMap { name, step in
                [false, true].filter { name == "r" || $0 == (name == "q") }.map { Progression(base: String(base), start: start, first: first, name: name, step: step, isGeometric: $0) }
            }
        }
    }

    /// `a_{3} = 11` and `d = 3`, without a first term
    private func later(_ before: Derivation) -> [Progression] {
        let values = before.scope.values.filter { $0.value.fractionValue != nil }, steps = ["d", "q"].compactMap { name in values[name].map { (name, $0) } }
        guard steps.count == 1, let (name, step) = steps.first, step.number() != 0 else { return [] }
        let terms = values.compactMap { name, value -> (base: String, index: Int, value: Expr)? in Scope.term(name).flatMap { term in Int(term.index).map { (String(term.base), $0, value) } } }.filter { Self.letters.contains($0.base) && ($0.base != "v" || name == "q") }
        return Set(terms.map(\.base)).sorted().compactMap { base in
            guard let first = terms.filter({ $0.base == base }).min(by: { $0.index < $1.index }), first.index > 1 else { return nil }
            return Progression(base: base, start: first.index, first: first.value, name: name, step: step.steps > 0 ? tidy(step) : step, isGeometric: name == "q")
        }
    }

    /// `a_{n} = 3n+2`, whose terms have the same gap each time
    private func written(_ before: Derivation) -> [Progression] {
        guard let (base, terms) = terms(5, before) else { return [] }
        return [false, true].compactMap { isGeometric in Self.gap(terms, isGeometric: isGeometric).map { Progression(base: base, start: 1, first: terms[0], name: isGeometric ? $0.latex : "d", step: $0, isGeometric: isGeometric) } }.suffix(1)
    }

    /// `4, 7, 10, \ldots` without a name
    private func listed(_ base: String, _ before: Derivation) -> Progression? {
        guard let list = before.list, line - list.line < 9, before.scope.sequences.isEmpty, Self.letters.contains(base) && before.scope.values["\(base)_{1}"] == nil && before.scope.values["\(base)_{0}"] == nil || base.lowercased() == "s" else { return nil }
        return [false, true].lazyCompactMap { isGeometric in Self.gap(list.terms, isGeometric: isGeometric).map { Progression(base: "a", start: 1, first: list.terms[0], name: isGeometric ? "q" : "d", step: $0, isGeometric: isGeometric) } }.first
    }

    /// The first terms of the only sequence with a formula
    private func terms(_ count: Int, _ before: Derivation) -> (base: String, terms: [Expr])? {
        let all = before.scope.sequences.filter { $0.key.lowercased() != "s" }
        guard all.count == 1, let (base, known) = all.first, known.index == .variable(known.letter), case let body = before.scope.opened(known), body.variables == [known.letter], !body.usesCalculus else { return nil }
        return (base, (1...count).map { tidy(body.replacing(known.letter, with: Expr($0))) })
    }

    /// `S_{4} = 1+4+9+16` for `a_{n} = n^{2}`
    private func total(_ k: Int, _ before: Derivation) -> [KnownValue] {
        guard k < 40, let (base, terms) = terms(k, before), terms.allSatisfy({ $0.fractionValue != nil }), let first = terms.first, let last = terms.last else { return [] }
        let rule = "$\\frac{n}{2}(\(base)_{1}+\(base)_{n})$ only works if all steps from one term to the next are the same. Add the terms one by one."
        return [KnownValue(right: Expr.sum(terms), way: k < 7 ? Expr.sum(terms) : nil, slips: [.init(Expr(k) / .two * (first + last), .series, rule)])]
    }

    /// `a_{1} = 11-2\cdot 3` for `a_{3} = 11` and `d = 3`
    private static func back(to k: Int, from all: Progression) -> KnownValue {
        let steps = all.start - k, times = steps == 1 ? "once" : "$\(steps)$ times"
        func value(_ n: Int) -> Expr { all.isGeometric ? all.first / .raise(all.step, Expr(n)) : all.first - Expr(n) * all.step }
        let count = "From $\(all.base)_{\(k)}$ to $\(all.base)_{\(all.start)}$ there \(steps == 1 ? "is $1$ step" : "are $\(steps)$ steps"): " + (all.isGeometric ? "divide by $\(all.name)$ \(times)." : "take $\(all.name)$ away \(times).")
        let turned = "$\(all.base)_{\(k)}$ comes before $\(all.base)_{\(all.start)}$, so go back: " + (all.isGeometric ? "divide by $\(all.name)$." : "take $\(all.name)$ away.")
        let slips = [steps - 1, steps + 1].filter { $0 > 0 }.map { KnownValue.Slip(value($0), .counting, count) } + [.init(all.term(steps: steps), .wrongSign, turned)]
        return KnownValue(right: value(steps), way: value(steps), slips: slips)
    }

    /// `a_{10} = 3+9\cdot 4`
    private static func term(_ k: Int, of all: Progression) -> KnownValue {
        let steps = k - all.start, right = all.term(steps: steps), from = "$\(all.base)_{\(all.start)}$", to = "$\(all.base)_{\(k)}$"
        let count = "From \(from) to \(to) there \(steps == 1 ? "is $1$ step" : "are $\(steps)$ steps"), " + (all.isGeometric ? "so the exponent of $\(all.name)$ is $\(steps)$." : "so $\(all.name)$ is added $\(steps)$ times.")
        var slips = Set([steps - 2, steps - 1, steps + 1, steps + 2, k]).filter { $0 > 0 && $0 != steps }.sorted().map { KnownValue.Slip(all.term(steps: $0), .counting, count) }
        if all.isGeometric {
            let power = "Raise $\(all.name)$ to the power of the number of steps, do not multiply it by that number."
            slips += [steps, k].map { .init(all.first * all.step * Expr($0), .addedExponents, power) }
            slips += [steps, k].map { .init(all.first + .raise(all.step, Expr($0)), .series, "In a geometric sequence every term is multiplied by $\(all.name)$: \(from) is a factor.") }
        } else {
            if all.step.number() < 0 { slips.append(.init(all.first + Expr(steps) * .negative(all.step), .wrongSign, "$\(all.name)$ is negative here: the terms get smaller.")) }
            slips += [steps, k].map { .init((all.first + Expr($0)) * all.step, .orderOfOperations, "Only $\(all.name)$ is multiplied by the number of steps, \(from) is added.") }
        }
        return KnownValue(right: right, way: right, slips: slips)
    }

    /// `S_{10} = \frac{10}{2}(3+39)`
    private static func sum(_ k: Int, of all: Progression, _ before: Derivation) -> KnownValue? {
        let n = Expr(k), a = "$\(all.base)_{1}$"
        if all.isGeometric {
            guard all.step.number() != 1 else { return nil }
            func sum(_ m: Int) -> Expr { all.first * ((.raise(all.step, Expr(m)) - .one) / (all.step - .one)) }
            let power = "There are $\(k)$ terms in the sum, so the exponent of $\(all.name)$ is $\(k)$."
            return KnownValue(right: sum(k), way: sum(k), slips: [
                .init(sum(k - 1), .series, power), .init(sum(k + 1), .series, power), .init(.negative(sum(k)), .wrongSign, "Take $1$ and $\(all.name)$ in the same order on top and below."),
                .init(sum(k) / all.first, .series, "The factor \(a) is missing in front of the fraction."), .init(all.term(steps: k) / (all.step - .one), .series, "On top it is $\(all.name)^{\(k)}-1$: the $1$ is missing.")
            ])
        }
        let last = all.term(steps: k - 1).fractionValue.map { Expr($0) } ?? all.term(steps: k - 1), ends = all.first + last
        let half = "The first and the last term together stand for two terms, so the factor is $\\frac{\(k)}{2}$, not $\(k)$."
        return KnownValue(right: n / .two * ends, way: .product([n / .two, ends]), slips: [
            .init(n * ends, .series, half), .init(Expr(k - 1) / .two * ends, .series, "There are $\(k)$ terms in the sum, so the factor is $\\frac{\(k)}{2}$."), .init(Expr(k + 1) / .two * ends, .series, "There are $\(k)$ terms in the sum, so the factor is $\\frac{\(k)}{2}$."),
            .init(n / .two * (all.first * last), .series, "Add the first and the last term, do not multiply them."), .init(n / .two * last, .series, "The first term belongs to the sum as well: add \(a) to the last term.")
        ])
    }

    /// `S_{\infty} = \frac{8}{1-2} = -8`
    func endlessSum(_ chain: Chain, _ before: Derivation) -> Finding? {
        guard let name = chain.left?.expr.name, let term = Scope.term(name), term.index == "\\infty", chain.exprs.last?.number().isFinite == true, case let all = progressions(before), all.count == 1, all[0].isGeometric, abs(all[0].step.number()) >= 1 else { return nil }
        return .wrong(Mistake(.series, "The terms do not get smaller for $\(all[0].name)=\(all[0].step.latex)$, so all of them together have no sum. The formula needs $|\(all[0].name)|<1$.", weight: 7))
    }

    /// `S_{\infty} = \frac{a_{1}}{1-q}`
    private static func allTerms(of all: Progression) -> KnownValue? {
        guard abs(all.step.number()) < 1 else { return nil }
        let right = all.first / (.one - all.step), rule = "All terms together are $\\frac{\(all.base)_{1}}{1-\(all.name)}$"
        return KnownValue(right: right, way: right, slips: [
            .init(all.first / (.one + all.step), .wrongSign, "Check the sign below the fraction bar. \(rule)."), .init(all.first / (all.step - .one), .wrongSign, "Check the order below the fraction bar. \(rule)."),
            .init(.one / (.one - all.step), .series, "The first term belongs on top. \(rule)."), .init(all.first * (.one - all.step), .series, "Divide by $1-\(all.name)$. \(rule).")
        ])
    }

    // MARK: Terms that are given

    /// The terms of a sequence that the page has, in order without a gap: at least three numbers in a list, or `a_{1} = 2, a_{2} = 6`.
    private func givenTerms(_ before: Derivation) -> [(base: String, start: Int, terms: [Expr])] {
        var result: [(String, Int, [Expr])] = []
        let values = before.scope.values, bases = Set(values.keys.compactMap { Scope.term($0).map { String($0.base) } })
        for base in bases.intersection(Self.letters).sorted() where before.scope.sequences[base] == nil {
            guard let start = (0...1).first(where: { values["\(base)_{\($0)}"]?.fractionValue != nil }) else { continue }
            let terms = (start..<(start + 8)).map { values["\(base)_{\($0)}"] }.prefix { $0?.fractionValue != nil }.compactMap { $0 }
            if terms.count > 1 { result.append((base, start, terms)) }
        }
        if let list = before.list, line - list.line < 4 { result.append(("", 1, list.terms)) }
        return result
    }

    /// The common difference or quotient of the terms, if there is one.
    private static func gap(_ terms: [Expr], isGeometric: Bool) -> Expr? {
        let numbers = terms.compactMap(\.fractionValue)
        guard numbers.count == terms.count, numbers.count > 1, !isGeometric || !numbers.contains(.zero) else { return nil }
        let gaps: [Rational?] = zip(numbers, numbers.dropFirst()).map { a, b in isGeometric ? b.divided(by: a) : b - a }
        return gaps.allSatisfy { $0 == gaps[0] } ? gaps[0].map { Expr($0) } : nil
    }

    /// `d = 7-4` and `q = \frac{6}{2}` for the terms on the page.
    private func steps(_ name: String, _ before: Derivation) -> [KnownValue] {
        written(before).filter { $0.isGeometric == (name == "q") }.map(step) + apart(name, before) + givenTerms(before).flatMap { _, _, terms in
            [false, true].filter { name == "r" || $0 == (name == "q") }.compactMap { isGeometric -> KnownValue? in
                guard let gap = Self.gap(terms, isGeometric: isGeometric) else { return nil }
                let (a, b) = (terms[0], terms[1]), way = isGeometric ? b / a : b - a, isSure = terms.count > 2 && name != "r"
                let hint = isGeometric ? "Divide each term by the one before it: the quotient has to be the same every time." : "Subtract each term from the next one: the difference has to be the same every time."
                let turned: KnownValue.Slip = isGeometric ? .init(a / b, .arithmetic, "The quotient is upside down: divide the later term by the one before it.") : .init(a - b, .arithmetic, "Take the later term minus the one before it.")
                return KnownValue(right: gap, way: way, slips: [turned], numbers: terms, doubt: isSure ? Mistake(.arithmetic, hint, weight: 5) : nil, isGuess: !isSure)
            }
        }
    }

    /// `d = 3` for `a_{n} = 3n+2`
    private func step(of all: Progression) -> KnownValue {
        let start = tidy(all.isGeometric ? all.first / all.step : all.first - all.step), way = all.isGeometric ? "is multiplied by" : "grows by"
        var slips: [KnownValue.Slip] = all.isGeometric ? [.init(start, .series, "This is the factor in front. $q$ is what each term \(way) to get the next one.")] : [.init(start, .series, "This is the number without $n$. $d$ is what each term \(way).")]
        if !all.isGeometric { slips.append(.init(all.step.negated, .wrongSign, all.step.number() < 0 ? "The terms get smaller, so $d$ is negative." : "The terms get larger, so $d$ is positive.")) }
        return KnownValue(right: all.step, slips: slips, isGuess: true, isNamed: true)
    }

    /// `d = \frac{14-2}{3}` for `a_{1} = 2, a_{4} = 14`
    private func apart(_ name: String, _ before: Derivation) -> [KnownValue] {
        guard name == "d" else { return [] }
        return Self.letters.sorted().compactMap { base -> KnownValue? in
            let terms = before.scope.values.compactMap { name, value -> (Int, Expr)? in Scope.term(name).flatMap { $0.base == base && value.fractionValue != nil ? Int($0.index).map { ($0, value) } : nil } }.sorted { $0.0 < $1.0 }
            guard terms.count == 2, case let ((i, a), (j, b)) = (terms[0], terms[1]), j - i > 1, a != b else { return nil }
            func value(_ steps: Int) -> Expr { (b - a) / Expr(steps) }
            let count = "From $\(base)_{\(i)}$ to $\(base)_{\(j)}$ there are $\(j - i)$ steps, so divide by $\(j - i)$."
            return KnownValue(right: value(j - i), way: value(j - i), slips: [.init(value(j - i + 1), .counting, count), .init(value(j - i - 1), .counting, count), .init(b - a, .counting, count)], isGuess: true)
        }
    }

    /// `u_{4} = 24` after 3, 6 and 12
    private func next(_ base: String, _ k: Int, _ before: Derivation) -> [KnownValue] {
        guard let (_, start, terms) = givenTerms(before).first(where: { $0.base == base }), terms.count > 2, k == start + terms.count else { return [] }
        return [false, true].compactMap { isGeometric in Self.gap(terms, isGeometric: isGeometric).map { KnownValue(right: isGeometric ? terms.last! * $0 : terms.last! + $0) } }
    }

    /// `4, 7, 10` as terms of a sequence
    mutating func noteTerms(_ claim: Claim) {
        guard case .all(let all) = claim, all.count > 2 else { return }
        let terms = all.compactMap { $0.chain.flatMap { $0.sides.count == 1 && $0.exprs[0].fractionValue != nil ? $0.exprs[0] : nil } }
        if terms.count == all.count { state.list = .init(terms: terms, line: line) }
    }

    /// `a_{n} = 3\cdot 2^{n}` although `a_{1}` is 3: the formula has to fit the terms on the page.
    func sequenceFormula(_ chain: Chain, _ before: Derivation) -> Finding? {
        guard chain.isEquation, chain.sides.count == chain.exprs.count, let name = chain.left?.expr.name, let (base, letter) = Scope.term(name), ["n", "k"].contains(letter), let body = chain.exprs.last, body.variables == [String(letter)], !body.usesCalculus, !body.hasPlusMinus else { return nil }
        var own = progressions(before).filter { $0.base == base }
        if own.isEmpty { own = later(before).filter { $0.base == base } }
        // With d and q on the page nobody knows which one counts, and r may be either of them.
        if own.count > 1 {
            func fits(_ all: Progression, _ shift: Int) -> Bool { (1..<6).allSatisfy { Compare.values(body.replacing(String(letter), with: Expr(all.start + $0)), all.term(steps: $0 + shift)).isEqual } }
            if own.contains(where: { fits($0, 0) }) { return .correct() }
            // 3\cdot 2^{n-1} for u_{0} = 3
            guard let all = own.first(where: { fits($0, 1) || fits($0, -1) }) else { return nil }
            let place = "\(base)_{\(all.start)}", written = tidy(body.replacing(String(letter), with: Expr(all.start)))
            return .wrong(Mistake(.substitution, "Try $\(letter)=\(all.start)$: this formula gives $\(written.latex)$, but $\(place)=\(all.first.latex)$.", weight: 7))
        }
        // s_{n} = n(n+1) for 2, 4, 6
        if base.lowercased() == "s", own.isEmpty, let list = before.list, before.scope.values["\(base)_{1}"] == nil {
            let sums = list.terms.indices.map { tidy(.sum(Array(list.terms[...$0]))) }
            return [list.terms, sums].contains { all in all.indices.allSatisfy { Compare.values(body.replacing(String(letter), with: Expr($0 + 1)), all[$0]).isEqual } } ? .correct() : nil
        }
        // b_{n} = 2n+1 after a_{n} = 2n for 2, 4, 6
        let isTaken = before.scope.sequences.keys.contains { $0 != String(base) }
        let known = own.count == 1 ? (own[0].start, (0..<6).map { own[0].term(steps: $0) }) : givenTerms(before).first { ($0.base == base || $0.base.isEmpty && !isTaken) && ($0.terms.count > 2 || $0.base == base && $0.terms.count > 1) }.map { ($0.start, $0.terms) }
        guard let (start, terms) = known else { return nil }
        func value(_ n: Int) -> Expr { body.replacing(String(letter), with: Expr(n)) }
        func miss(from start: Int) -> Int? { terms.indices.first { i in !Compare.values(value(start + i), terms[i]).isEqual } }
        guard let gap = miss(from: start) else { return own.count == 1 || terms.count > 2 ? .correct() : nil }
        // 1, 2, 3 are the numbers n themselves.
        if own.isEmpty, before.scope.values["\(base)_{1}"] == nil, terms.indices.allSatisfy({ terms[$0].fractionValue?.int == start + $0 }) { return nil }
        // 4, 7, 10 may start with a_{0}, and a_{0} = 3 may only be a start before the counting.
        if own.isEmpty, base != "a" || before.scope.values["a_{1}"] == nil, miss(from: 1 - start) == nil { return .silent }
        guard case .different = Compare.values(value(start + gap), terms[gap]) else { return nil }
        let place = "\(base)_{\(start + gap)}", written = tidy(value(start + gap)), right = own.first.map { all in
            // 3\cdot 2^{n-1}, 3+(n-1)\cdot 4
            let steps = start == 0 ? Expr.variable(String(letter)) : .variable(String(letter)) - Expr(start)
            return name + "=" + (all.isGeometric ? all.first * .raise(all.step, steps) : all.first + steps * all.step).latex
        }
        return .wrong(Mistake(.substitution, "Try $\(letter)=\(start + gap)$: this formula gives $\(written.latex)$, but $\(place)=\(tidy(terms[gap]).latex)$.", weight: 7), correction: right)
    }
}

/// `4, 7, 10`
struct TermList: Equatable {
    var terms: [Expr]
    var line: Int
}
