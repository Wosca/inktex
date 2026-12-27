import Foundation

extension Derivation {
    /// What is known about whole numbers modulo something.
    struct Congruences: Equatable {
        /// The last modulus. Lines below often leave it out.
        var modulus: Int
        var problems: [String: Problem] = [:]
        /// The letter that the last line was about.
        var latest: String?
        /// `x = 3k+2` stands for the letter `k`.
        var parameters: [String: Parameter] = [:]
    }

    struct Parameter: Equatable {
        var name: String
        var start: Int, step: Int
    }

    /// A letter and the remainders that it may have.
    struct Problem: Equatable {
        /// From everything that was given. A slip does not change it.
        var truth: Residues
        /// From the last line, if that had a slip in it.
        var written: Residues?
        var fault: Int?
        /// The congruences that were given, one after the other.
        var parts: [Residues]
        /// The last line as it was written, and the last one that was no answer yet.
        var chain: Chain
        var question: Chain?
        /// It starts with `a\equiv 3`: nothing has to be solved.
        var isGiven = false
        var isSolved = false
        /// Lines that only name some of the solutions, and the solutions they name.
        var open: [Int] = []
        var partial: Set<Int> = []
    }
}

/// Lines with `\pmod{m}`, and those below them that leave it out.
extension Judge {
    /// `nil` if the line has nothing to do with remainders.
    mutating func congruence(_ claim: Claim) -> Finding? {
        let claim = withoutRemainders(claim), moduli = claim.moduli
        guard !moduli.isEmpty || state.congruences != nil else {
            // 21 \equiv 1 leaves the modulus out.
            return claim.variables.isEmpty && claim.contains(where: { (r: Relation) in r == .equivalent }) && !holds(claim) ? .silent : nil
        }
        if !moduli.isEmpty {
            let values = Set(moduli.map { algebra.form($0)?.constant?.int })
            guard values.count == 1, let m = values.first ?? nil, m > 1, m < 1_000_000_000 else {
                // One after the other: x \equiv 2 \pmod{3}, x \equiv 3 \pmod{5}
                if case .all(let all) = claim, values.count > 1, !values.contains(nil) { return all.reduce(.silent) { Finding.worse($0, congruence($1) ?? .silent) } }
                state.congruences = nil
                return .silent
            }
            if state.congruences == nil { state.congruences = .init(modulus: m) }
            state.congruences?.modulus = m
        }
        let m = state.congruences!.modulus
        if claim == .noSolution { return unsolvable() }
        if let (x, values, isExact) = answer(claim, m) { return answered(x, values, claim, isExact: isExact && moduli.isEmpty) }
        switch claim {
        case .chain(let chain): return link(chain, m)
        case .all(let all) where claim.contains(where: { (r: Relation) in r == .equivalent }): return all.reduce(.silent) { Finding.worse($0, congruence($1) ?? .silent) }
        default:
            if moduli.isEmpty { state.congruences = nil }
            return moduli.isEmpty ? nil : .silent
        }
    }

    /// `x\bmod 5 = 2` as `x\equiv 2\pmod{5}`
    private func withoutRemainders(_ claim: Claim) -> Claim {
        guard case .chain(let chain) = claim, chain.isEquation, case .list(.mod, let all)? = chain.left?.expr, all.count == 2, !all[0].variables.isEmpty, let m = all[1].int, m > 1, let rest = chain.right?.expr.int, rest >= 0, rest < m else { return claim }
        return .chain(Chain([Side(all[0]), chain.sides[1]], [.equivalent], modulus: all[1]))
    }

    /// Whether it is true without any modulus.
    private func holds(_ claim: Claim) -> Bool {
        claim.chains.allSatisfy { chain in zip(chain.exprs, chain.exprs.dropFirst()).allSatisfy { identity.compare($0, $1, explains: false).isEqual } }
    }

    private func arithmetic(_ m: Int) -> ResidueArithmetic { ResidueArithmetic(modulus: m, algebra: algebra) }

    // MARK: Answers

    /// `x\equiv 2,5\pmod{6}`, `x\equiv\pm 2`, `x = 3k+2` or `L = \{2, 5\}`.
    /// - Returns: The letter and its remainders. `isExact` if it is only one number, as in `x = 3`.
    private func answer(_ claim: Claim, _ m: Int) -> (String, Residues, isExact: Bool)? {
        func values(_ all: [Expr]) -> Residues? {
            let signed = all.flatMap { $0.hasPlusMinus ? [$0.withSign(1), $0.withSign(-1)] : [$0] }
            let rests = signed.compactMap { arithmetic(m).remainder($0).int }
            return rests.count == signed.count && !rests.isEmpty ? Residues(modulus: m, values: Set(rests)) : nil
        }
        switch claim {
        case .chain(let chain):
            guard chain.sides.count > 1, chain.sides.count == chain.exprs.count, chain.relations.allSatisfy(\.claimsEquality), let name = chain.left?.expr.name.map(plain), let last = chain.right?.expr else { return nil }
            if last.variables.isEmpty {
                guard isTrue(chain, m) else { return nil }
                return values([last]).map { (name, $0, chain.relations[0] == .equal) }
            }
            guard chain.modulus == nil, let (step, start, k) = progression(last), state.congruences?.problems[name] != nil, state.congruences?.problems[k] == nil, k != name, chain.exprs.dropFirst().allSatisfy({ identity.compare($0, last, explains: false).isEqual }) else { return nil }
            return (name, Residues(modulus: abs(step), values: [arithmetic(abs(step)).reduced(BigInt(start))]), false)
        case .any(let all), .all(let all):
            let parts = all.compactMap { $0.chain != nil ? answer($0, m) : nil }
            guard let first = parts.first, parts.count == all.count, parts.allSatisfy({ $0.0 == first.0 && $0.1.modulus == first.1.modulus }) else { return nil }
            return (first.0, Residues(modulus: first.1.modulus, values: parts.reduce(into: []) { $0.formUnion($1.1.values) }), false)
        case .member(let side, .finite(let all), false):
            guard let known = state.congruences, let name = side.expr.name, let x = known.problems[name] != nil ? name : ["L", "S"].contains(name) ? known.latest : nil else { return nil }
            return values(all).map { (x, $0, false) }
        case .solutionSet(.finite(let all)): return state.congruences?.latest.flatMap { name in values(all).map { (name, $0, false) } }
        default: return nil
        }
    }

    /// `x_{1}` is another value of `x`.
    private func plain(_ name: String) -> String {
        guard state.congruences?.problems[name] == nil, let end = name.range(of: "_{") else { return name }
        let base = String(name[..<end.lowerBound])
        return state.congruences?.problems[base] == nil ? name : base
    }

    /// The step, the start and the letter of `3k+2`.
    private func progression(_ e: Expr) -> (Int, Int, String)? {
        guard e.variables.count == 1, let k = e.variables.first, let f = algebra.form(e), f.isPolynomial else { return nil }
        let all = f.top.coefficients(in: algebra.atom(.variable(k)))
        guard all.count == 2, let step = all[1].constant?.int, let start = all[0].constant?.int, abs(step) > 1, abs(step) <= Residues.limit else { return nil }
        return (step, start, k)
    }

    /// Whether the numbers behind each other in a chain are congruent.
    private func isTrue(_ chain: Chain, _ m: Int) -> Bool {
        let numbers = chain.exprs.filter { $0.variables.isEmpty && !$0.hasPlusMinus }.map { arithmetic(m).remainder($0) }
        return numbers.allSatisfy { $0.int != nil && $0 == numbers[0] }
    }

    private mutating func answered(_ x: String, _ new: Residues, _ claim: Claim, isExact: Bool) -> Finding? {
        if case .chain(let chain) = claim, chain.modulus == nil, let k = chain.right?.expr.variables.first, let (step, start, _) = progression(chain.right!.expr) { state.congruences?.parameters[k] = .init(name: x, start: start, step: step) }
        guard var p = state.congruences?.problems[x] else {
            guard !claim.moduli.isEmpty, let chain = claim.chains.first else { return nil }
            return begin(x, new, chain, isGiven: true)
        }
        guard let wide = Residues.shared(p.truth.modulus, new.modulus) else { return begin(x, new, claim.chains.first ?? p.chain, isGiven: true) }
        let truth = p.truth.spread(to: wide), here = new.spread(to: wide), old = (p.written ?? p.truth).spread(to: wide)
        let isPart = p.parts.contains(new), isWhole = p.parts.allSatisfy { new.modulus % $0.modulus == 0 } && new.modulus % p.truth.modulus == 0
        state.congruences?.latest = x
        defer { if let chain = claim.chains.first, state.congruences?.problems[x] != nil { state.congruences?.problems[x]?.chain = chain } }
        /// The answer stands there now, or the first conditions are put together.
        func finish(_ fault: Int? = nil) -> Finding {
            (p.isSolved, p.open, p.partial, p.fault) = (isWhole, [], [], fault)
            p.written = fault.map { _ in new.joined(to: p.parts) }
            state.congruences?.problems[x] = p
            return .correct(follows: fault)
        }
        // 5x+11y = 1 goes on with this x.
        if isExact, here.values.isSubset(of: truth.values), let current = state.claim, current.written.variables.contains(x) { _ = fresh(claim, current) }
        if here == truth {
            cleared.formUnion(p.open)
            if p.isGiven, p.parts.count == 1 { return .correct() }
            return finish()
        }
        if p.fault != nil, here == old { return finish(p.fault) }
        if let fault = passedOn(to: x, here) { return finish(fault) }
        if isPart { return .correct() }
        if p.parts.count == 1 || p.isSolved || !isWhole, let slip = shifted(x, new, (p.written ?? p.truth), claim) {
            (p.written, p.fault) = (new.joined(to: p.parts), p.fault ?? line)
            state.congruences?.problems[x] = p
            return slip
        }
        // One number that solves it is enough: x = 3
        if isExact, !p.isSolved || p.isGiven, here.values.isSubset(of: truth.values) { return .correct() }
        if p.isGiven, p.parts.count == 1 || !isWhole {
            // x \equiv 10 and then x \equiv 3
            if truth.values.isSubset(of: here.values) { return .correct() }
            if let slip = reduction(p, new, x) { return slip }
            return joined(x, new, p, claim)
        }
        if p.isSolved {
            if let slip = reduction(p, new, x) { return slip }
            if isExact {
                state.congruences = nil
                return nil
            }
            return begin(x, new, claim.chains.first ?? p.chain, isGiven: true)
        }
        // One solution after the other
        let whole = p.fault == nil ? truth : old
        if here.values.isSubset(of: whole.values) {
            p.partial.formUnion(here.values)
            if p.partial == whole.values {
                cleared.formUnion(p.open)
                return finish(p.fault)
            }
            p.open.append(line)
            state.congruences?.problems[x] = p
            return .incomplete(lost(p, new), correction: list(x, p.fault == nil ? p.truth : old, like: claim))
        }
        guard isWhole || p.truth.modulus % new.modulus == 0 else { return joined(x, new, p, claim) }
        // Weaker than the line above, but true: x \equiv 2 \pmod{3} for x \equiv 2 \pmod{6}
        if whole.values.isSubset(of: here.values), !isWhole { return p.parts.count > 1 && whole.reduced(to: new.modulus) == new ? .correct(follows: p.fault) : .silent }
        let mistake = extra(here.values.subtracting(whole.values).min() ?? 0, x, p)
        let follows = p.fault
        (p.written, p.fault, p.isSolved) = (new, p.fault ?? line, true)
        state.congruences?.problems[x] = p
        let right = p.truth.modulus % new.modulus == 0 ? p.truth.reduced(to: new.modulus) : p.truth
        return .wrong(mistake, correction: list(x, right, like: claim), follows: follows)
    }

    /// `x = 3k+2` after `x\equiv 1\pmod{3}`
    private func shifted(_ x: String, _ new: Residues, _ old: Residues, _ claim: Claim) -> Finding? {
        guard case .chain(let chain) = claim, chain.modulus == nil, let written = chain.right?.expr, let (step, start, k) = progression(written), old.modulus % new.modulus == 0 else { return nil }
        let rests = old.reduced(to: new.modulus).values
        guard rests.count == 1, let rest = rests.first, !new.values.contains(rest) else { return nil }
        let number = algebra.number(Rational(rest)), term = algebra.number(Rational(step)) * .variable(k)
        let isNumberFirst = written.terms.first?.variables.isEmpty == true
        let right: Expr = rest == 0 ? term : isNumberFirst ? number + term : term + number
        let mistake = Mistake(.modular, "$\(written.latex)$ leaves the remainder $\(arithmetic(new.modulus).reduced(BigInt(start)))$ when divided by $\(new.modulus)$, not $\(rest)$.", weight: 5)
        return .wrong(mistake, correction: "\(x)=\(right.latex)")
    }

    /// The slip in `k\equiv 3\pmod{5}`, if `x\equiv 10\pmod{15}` is what `x = 3k+1` gives with it.
    private func passedOn(to x: String, _ here: Residues) -> Int? {
        guard let known = state.congruences else { return nil }
        for (k, parameter) in known.parameters.sorted(by: { $0.key < $1.key }) where parameter.name == x {
            guard let p = known.problems[k], let fault = p.fault, let written = p.written, here.modulus % (abs(parameter.step) * written.modulus) == 0 else { continue }
            let m = abs(parameter.step) * written.modulus, n = arithmetic(m)
            let values = written.values.map { n.reduced(BigInt(parameter.start) + BigInt(parameter.step) * BigInt($0)) }
            if Residues(modulus: m, values: Set(values)).spread(to: here.modulus) == here { return fault }
        }
        return nil
    }

    /// A second condition for the same letter, or a new start if both cannot hold.
    private mutating func joined(_ x: String, _ new: Residues, _ p: Derivation.Problem, _ claim: Claim) -> Finding {
        guard let chain = claim.chains.first else { return .silent }
        let isSame = p.parts.contains { $0.modulus == new.modulus }
        guard !isSame, !p.isSolved, let all = p.truth.common(with: new), !all.values.isEmpty else { return begin(x, new, chain, isGiven: answer(claim, new.modulus) != nil) }
        var p = p
        (p.truth, p.chain) = (all, chain)
        p.parts.append(new)
        state.congruences?.problems[x] = p
        return .silent
    }

    private mutating func begin(_ x: String, _ new: Residues, _ chain: Chain, isGiven: Bool = false) -> Finding {
        // The k of x = 3k+2 belongs to the exercise before.
        for (k, parameter) in state.congruences?.parameters ?? [:] where parameter.name == x && state.congruences?.problems[x] != nil {
            state.congruences?.parameters[k] = nil
            state.congruences?.problems[k] = nil
        }
        state.congruences?.problems[x] = .init(truth: new, parts: [new], chain: chain, question: isGiven ? nil : chain, isGiven: isGiven)
        state.congruences?.latest = x
        return .silent
    }

    private mutating func unsolvable() -> Finding? {
        guard let x = state.congruences?.latest, var p = state.congruences?.problems[x], !p.isGiven || p.parts.count > 1 else { return .silent }
        if p.truth.values.isEmpty || p.written?.values.isEmpty == true {
            p.isSolved = true
            state.congruences?.problems[x] = p
            return .correct(follows: p.truth.values.isEmpty ? nil : p.fault)
        }
        let m = p.truth.modulus
        if let (a, b) = linear(p.chain, x, m) {
            let g = Residues.gcd(a, m)
            return .wrong(Mistake(.noSolution, g == 1 ? "$\(a)$ and $\(m)$ share no factor, so there is a solution." : "$\\gcd(\(a),\(m))=\(g)$ divides $\(b)$, so there are solutions.", weight: 5))
        }
        return .wrong(Mistake(.noSolution, "There is a solution. Try the numbers from $0$ to $\(m - 1)$.", weight: 4))
    }

    // MARK: Steps

    private mutating func link(_ chain: Chain, _ m: Int) -> Finding? {
        let isMarked = chain.modulus != nil || chain.relations.contains(.equivalent)
        guard chain.relations.allSatisfy(\.claimsEquality), chain.sides.count > 1 else { return isMarked ? .silent : nil }
        var sides = chain.exprs
        // `\equiv ...` goes on from the line above.
        if chain.sides[0] == nil {
            guard let last = state.expression, last.line == line - 1 else { return isMarked ? .silent : nil }
            sides.insert(last.written, at: 0)
        }
        // A mistake in the numbers counts whatever the letters are.
        for (i, (a, b)) in zip(sides, sides.dropFirst()).enumerated() where a.variables.isEmpty && b.variables.isEmpty {
            let p = arithmetic(m).remainder(a), q = arithmetic(m).remainder(b)
            guard p != .unknown, q != .unknown else { return isMarked ? .silent : nil }
            guard isMarked || p == q else { return nil }
            state.expression = Strand(written: b, line: line)
            guard p != q else { continue }
            // 7\cdot 3 = 22 \equiv 2
            if chain.relations[i] == .equal, chain.relations.contains(.equivalent), case .different(let found?) = identity.compare(a, b) { return note(.different(found), a, b) }
            guard let rest = p.int, q.int != nil else { return .wrong(noInverse(p.int == nil ? a : b, m)) }
            return .wrong(Mistake(.modular, difference(a, b, m), weight: 4), correction: Chain([Side(a), Side(algebra.number(Rational(rest)))], [.equivalent], modulus: algebra.number(Rational(m))).latex)
        }
        guard !sides.variables.isEmpty else {
            // Exact calculations are none of our business.
            return isMarked || zip(sides, sides.dropFirst()).contains { !identity.compare($0, $1, explains: false).isEqual } ? .correct() : nil
        }
        defer { if isMarked, let last = sides.last { state.expression = Strand(written: last, line: line) } }
        return lettered(chain, sides, m, isMarked)
    }

    private mutating func lettered(_ chain: Chain, _ sides: [Expr], _ m: Int, _ isMarked: Bool) -> Finding? {
        let names = sides.variables.sorted(), problems = state.congruences?.problems ?? [:]
        // Letters with one remainder: it can be put in.
        var known: [String: Int] = [:]
        for name in names { if let p = problems[name], p.isGiven, p.truth.modulus % m == 0, case let rests = Set(p.truth.values.map { $0 % m }), rests.count == 1 { known[name] = rests.first } }
        if known.count == names.count {
            guard let result = arithmetic(m).holds(sides, names, known: known) else { return isMarked ? .silent : nil }
            if result.always { return .correct() }
            return isMarked ? .wrong(misplaced(sides, known, m), correction: evaluated(sides, known, m)) : nil
        }
        if names.count > 1 {
            guard isMarked else {
                if names.allSatisfy({ problems[$0] == nil }) { state.congruences = nil }
                return nil
            }
            if let result = arithmetic(m).holds(sides, names, known: known), result.always, sides[0].name == nil { return .correct() }
            return .silent
        }
        let x = names[0]
        if problems[x] == nil, let parameter = state.congruences?.parameters[x], let p = problems[parameter.name], let wide = Residues.shared((p.written ?? p.truth).modulus, m) {
            // 3k+2 \equiv 3 \pmod{5} for x = 3k+2
            let truth = (p.written ?? p.truth).spread(to: wide).values, n = arithmetic(wide)
            let start = n.reduced(BigInt(parameter.start)), step = n.reduced(BigInt(parameter.step))
            let rests = Residues(modulus: wide, values: Set((0..<wide).filter { truth.contains((start + $0 * step) % wide) })).reduced(to: m)
            if !rests.values.isEmpty, !rests.isAll { _ = begin(x, rests, chain) }
        }
        guard isMarked || state.congruences?.problems[x] != nil else {
            state.congruences = nil
            return nil
        }
        guard let new = arithmetic(m).solutions(sides, x) else {
            // 10^{n}\equiv 1^{n} \pmod{9}
            let isAlways = (1...24).allSatisfy { value in
                let rests = sides.map { arithmetic(m).remainder($0.replacing(x, with: Expr(value))) }
                return rests[0].int != nil && rests.allSatisfy { $0 == rests[0] }
            }
            return isAlways ? .correct() : isMarked ? .silent : nil
        }
        if new.isAll { return .correct() }
        return step(x, new, chain, sides, isMarked)
    }

    private mutating func step(_ x: String, _ new: Residues, _ chain: Chain, _ sides: [Expr], _ isMarked: Bool) -> Finding? {
        guard var p = state.congruences?.problems[x] else {
            let isImplied = follows(new, x)
            _ = begin(x, new, chain)
            return isImplied ? .correct() : .silent
        }
        if p.isSolved, !p.isGiven || !isMarked {
            if !isMarked { state.congruences = nil }
            return isMarked ? begin(x, new, chain) : nil
        }
        guard let wide = Residues.shared(p.truth.modulus, new.modulus) else { return begin(x, new, chain) }
        let truth = p.truth.spread(to: wide), here = new.spread(to: wide), old = (p.written ?? p.truth).spread(to: wide)
        state.congruences?.latest = x
        func go(_ written: Residues?, _ fault: Int?) {
            (p.written, p.fault, p.chain, p.question) = (written, fault, chain, chain)
            state.congruences?.problems[x] = p
        }
        if truth.values.isSubset(of: here.values) {
            // Back on the right track, but a weaker line does not repair anything.
            if p.fault == nil || here == truth { go(nil, nil) }
            return .correct(follows: here == truth ? nil : p.fault)
        }
        if p.fault != nil, old.values.isSubset(of: here.values) {
            go(p.written, p.fault)
            return .correct(follows: p.fault)
        }
        guard isMarked else {
            state.congruences = nil
            return nil
        }
        if p.isGiven, p.parts.count == 1 {
            guard here.values.isDisjoint(with: truth.values), p.truth.modulus % new.modulus == 0 else { return .silent }
            return begin(x, new, chain)
        }
        guard p.truth.modulus % new.modulus == 0 || new.modulus % p.truth.modulus == 0 else { return joined(x, new, p, .chain(chain)) }
        if here.values.isStrictSubset(of: old.values), !here.values.isEmpty {
            let mistake = lost(p, new)
            go(new, p.fault ?? line)
            return .incomplete(mistake)
        }
        let found = explained(p.chain, chain, old, new.modulus)
        guard found != nil || isStep(p.chain, chain, x, new.modulus) else { return begin(x, new, chain) }
        let follows = p.fault, extra = here.values.subtracting(old.values).min()
        let mistake = found?.mistake ?? Mistake(.modular, extra.map { "$\(x)\\equiv \($0 % new.modulus)$ solves this line, but not the one above." } ?? "This line has no solution modulo $\(new.modulus)$, but the one above has.", weight: 3)
        let right = found?.right ?? repaired(chain, x, old, new.modulus)
        go(new, p.fault ?? line)
        return .wrong(mistake, correction: right, follows: follows)
    }

    /// Whether a congruence comes from an equation above: `5x\equiv 1\pmod{11}` from `5x+11y = 1`.
    private func follows(_ new: Residues, _ x: String) -> Bool {
        guard let equation = state.claim?.written.chain, equation.isEquation, equation.variables.contains(x), equation.variables.count < 4, new.modulus < 60 else { return false }
        let names = [x] + equation.variables.filter { $0 != x }.sorted(), n = arithmetic(new.modulus)
        let rests = (0..<new.modulus).filter { n.holds(equation.exprs, names, known: [x: $0])?.ever ?? true }
        return rests.count < new.modulus && Set(rests).isSubset(of: new.values)
    }

    /// Whether a line is meant as the next step, and not as the next exercise.
    private func isStep(_ old: Chain, _ new: Chain, _ x: String, _ m: Int) -> Bool {
        guard let (a, _) = linear(old, x, m, isReduced: false), let (b, _) = linear(new, x, m, isReduced: false) else {
            return old.exprs.contains { new.exprs.contains($0) && !$0.variables.isEmpty } || isLike(old, new, x, m)
        }
        return a != 0 && b != 0 && (a % b == 0 || b % a == 0 || (a - b) % m == 0)
    }

    /// Whether two polynomials have the same degree and only differ in one place, or the new one is a product.
    private func isLike(_ old: Chain, _ new: Chain, _ x: String, _ m: Int) -> Bool {
        let all = [old, new].compactMap { chain -> [Int]? in
            guard let f = algebra.form(chain.exprs[0] - chain.exprs[chain.exprs.count - 1]), f.isPolynomial else { return nil }
            return f.top.coefficients(in: algebra.atom(.variable(x))).map { $0.constant?.isInteger == true ? arithmetic(m).reduced($0.constant!.top) : -1 }
        }
        guard all.count == 2, all[0].count == all[1].count else { return false }
        return zip(all[0], all[1]).filter { $0 != $1 }.count < 2 || new.exprs[0].factors.filter({ !$0.variables.isEmpty }).count > 1 && new.exprs[new.exprs.count - 1].isZero
    }

    /// `a` and `b` of `ax\equiv b`
    private func linear(_ chain: Chain, _ x: String, _ m: Int, isReduced: Bool = true) -> (Int, Int)? {
        let sides = chain.exprs
        guard sides.count > 1, sides.variables == [x], let f = algebra.form(sides[0] - sides[sides.count - 1]), f.isPolynomial else { return nil }
        let all = f.top.coefficients(in: algebra.atom(.variable(x)))
        guard all.count == 2, let a = all[1].constant?.top, let b = all[0].constant?.top else { return nil }
        let n = arithmetic(m)
        return isReduced ? (n.reduced(a), n.reduced(-b)) : a.int.map { ($0, n.reduced(-b)) }
    }

    // MARK: Hints

    /// `$5\cdot 4 = 20$ leaves the remainder $9$ when divided by $11$`
    private func rest(_ e: Expr, _ m: Int) -> String? {
        guard let rest = arithmetic(m).remainder(e).int else { return nil }
        var text = e.latex
        if let value = algebra.form(e)?.constant, value.isInteger, value.top.bitWidth < 40, let whole = value.int {
            if e.int == nil { text += "=\(whole)" }
            if whole < 0 { text += "=\((whole - rest) / m)\\cdot \(m)" + (rest == 0 ? "" : "+\(rest)") }
        }
        return "$\(text)$ leaves the remainder $\(rest)$ when divided by $\(m)$"
    }

    private func difference(_ a: Expr, _ b: Expr, _ m: Int) -> String {
        func isRest(_ e: Expr) -> Bool { e.int.map { $0 >= 0 && $0 < m } ?? false }
        if isRest(a), isRest(b) { return "\(a.inline) and \(b.inline) leave different remainders when divided by $\(m)$." }
        if case .power(let base, let n) = a, n.int == -1, base.int != nil, b.int != nil, let text = rest(base * b, m) { return "\(a.inline) is the number that gives $1$ together with \(base.inline), but \(text)." }
        if isRest(b), let text = rest(a, m) { return text + ", not \(b.inline)." }
        if isRest(a), let text = rest(b, m) { return text + ", not \(a.inline)." }
        guard let text = rest(a, m), let other = arithmetic(m).remainder(b).int else { return "These two leave different remainders when divided by $\(m)$." }
        return text + ", but \(b.inline) leaves $\(other)$."
    }

    private func noInverse(_ e: Expr, _ m: Int) -> Mistake {
        var found: Int?
        _ = e.contains { node in
            var divisor: Expr?
            if case .quotient(_, let b) = node { divisor = b } else if case .power(let a, let n) = node, n.int ?? 0 < 0 { divisor = a }
            if let value = divisor.flatMap({ algebra.form($0)?.constant?.int }), Residues.gcd(value, m) > 1 { found = value }
            return false
        }
        let reason = found.map { "$\($0)$ and $\(m)$ share the factor $\(Residues.gcd($0, m))$" }
        return Mistake(.modular, reason.map { "\($0), so $\(found!)$ has no inverse modulo $\(m)$." } ?? "This has no inverse modulo $\(m)$.", weight: 6)
    }

    /// `a^{2}\equiv 6` for `a\equiv 3` modulo 7
    private func misplaced(_ sides: [Expr], _ known: [String: Int], _ m: Int) -> Mistake {
        let values = known.mapValues { algebra.number(Rational($0)) }
        let given = known.keys.sorted().map { "$\($0)\\equiv \(known[$0]!)$" }.joined(separator: " and ")
        for (a, b) in zip(sides, sides.dropFirst()) {
            let (p, q) = (a.replacing(values), b.replacing(values))
            let u = arithmetic(m).remainder(p), v = arithmetic(m).remainder(q)
            guard u != v, u != .unknown, v != .unknown else { continue }
            if case .different(let found?) = identity.compare(p, q), found.isExplained, found.mistake.weight >= 5 { return found.mistake }
            if u.int == nil || v.int == nil { return noInverse(u.int == nil ? p : q, m) }
            return Mistake(.modular, "Put \(given) in: \(difference(p, q, m))", weight: 4)
        }
        return Mistake(.modular, "Put \(given) in to check: the two sides leave different remainders.", weight: 3)
    }

    private func evaluated(_ sides: [Expr], _ known: [String: Int], _ m: Int) -> String? {
        guard !sides[0].variables.isEmpty, let rest = arithmetic(m).remainder(sides[0].replacing(known.mapValues { algebra.number(Rational($0)) })).int else { return nil }
        return Chain([Side(sides[0]), Side(algebra.number(Rational(rest)))], [.equivalent], modulus: algebra.number(Rational(m))).latex
    }

    /// `x\equiv 4 \pmod{7}` after `x\equiv 10 \pmod{7}`
    private mutating func reduction(_ p: Derivation.Problem, _ new: Residues, _ x: String) -> Finding? {
        // x \equiv 2, 4 after x \equiv \pm 2 modulo 7
        let above = p.written ?? p.truth
        if p.isSolved, p.parts.count == 1, new.modulus == above.modulus, new.values.count == above.values.count, new.values.count > 1, !new.values.isDisjoint(with: above.values), let value = new.values.subtracting(above.values).min() {
            state.congruences?.problems[x]?.written = new
            state.congruences?.problems[x]?.fault = p.fault ?? line
            return .wrong(extra(value, x, p), correction: list(x, p.truth, like: nil), follows: p.fault)
        }
        guard p.parts.count == 1 || p.isSolved, new.modulus == p.truth.modulus, new.values.count == 1, let old = p.chain.right?.expr.int, p.chain.left?.expr.name.map(plain) == x, old < 0 || old >= new.modulus, let written = new.values.first else { return nil }
        let value = algebra.number(Rational(old)), truth = arithmetic(new.modulus).reduced(BigInt(old))
        state.congruences?.problems[x]?.written = new
        state.congruences?.problems[x]?.fault = line
        return .wrong(Mistake(.modular, difference(value, algebra.number(Rational(written)), new.modulus), weight: 5), correction: list(x, Residues(modulus: new.modulus, values: [truth]), like: nil))
    }

    /// Solutions got lost, usually by dividing.
    private func lost(_ p: Derivation.Problem, _ new: Residues) -> Mistake {
        let m = new.modulus
        if let x = state.congruences?.latest, let (a, b) = linear(p.chain, x, m, isReduced: false), case let g = Residues.gcd(a, m), g > 1, b % g == 0 {
            return Mistake(.modular, "There are more solutions modulo $\(m)$: $\(a)$ and $\(m)$ share the factor $\(g)$. When you divide by it, divide the modulus as well.", weight: 5)
        }
        return Mistake(.modular, "There are more solutions modulo $\(m)$.", weight: 4)
    }

    /// A number that was named as a solution and is none.
    private func extra(_ value: Int, _ x: String, _ p: Derivation.Problem) -> Mistake {
        // One of several conditions
        if p.parts.count > 1 {
            for part in p.parts where !part.values.contains(value % part.modulus) && part.values.count == 1 {
                return Mistake(.modular, "$\(value)$ leaves the remainder $\(value % part.modulus)$ when divided by $\(part.modulus)$, not $\(part.values.first!)$.", weight: 4)
            }
        }
        let chain = p.question ?? p.chain, m = chain.modulus?.int ?? p.truth.modulus, sides = chain.exprs, number = algebra.number(Rational(value % m))
        let (a, b) = (sides[0].replacing(x, with: number), sides[sides.count - 1].replacing(x, with: number))
        guard sides.count > 1, let u = arithmetic(m).remainder(a).int, let v = arithmetic(m).remainder(b).int, u != v else { return Mistake(.modular, "$\(x)\\equiv \(value % m)$ does not solve the first line. Put it in to check.", weight: 3) }
        return Mistake(.modular, "Put $\(x)=\(number.latex)$ into $\(Chain([Side(sides[0]), Side(sides[sides.count - 1])], [.equivalent]).latex)$: \(difference(a, b, m))", weight: 4)
    }

    /// The hint of an ordinary equation, if its correction is right modulo `m` as well.
    private func explained(_ old: Chain, _ new: Chain, _ truth: Residues, _ m: Int) -> (mistake: Mistake, right: String?)? {
        let (a, b) = (old.exprs, new.exprs)
        guard a.count > 1, b.count > 1, let found = explain(.chain(Chain(a[0], .equal, a[a.count - 1])), .chain(Chain(b[0], .equal, b[b.count - 1]))), found.mistake.weight >= 3 else { return nil }
        guard let right = found.right else { return nil }
        guard let x = right.variables.first, let values = arithmetic(m).solutions(right.exprs, x), values.spread(to: truth.modulus % m == 0 ? truth.modulus : m).values == truth.values else { return nil }
        return (found.mistake, Chain(right.sides, right.relations.map { _ in .equivalent }, modulus: algebra.number(Rational(m))).latex)
    }

    /// The same left side with the right number behind it.
    private func repaired(_ chain: Chain, _ x: String, _ truth: Residues, _ m: Int) -> String? {
        let sides = chain.exprs
        guard truth.modulus == m, !sides[0].variables.isEmpty, sides[sides.count - 1].variables.isEmpty, let value = truth.values.first else { return nil }
        let number = algebra.number(Rational(value))
        guard let rest = arithmetic(m).remainder(sides[0].replacing(x, with: number)).int else { return nil }
        let right = [sides[0], algebra.number(Rational(rest))]
        guard arithmetic(m).solutions(right, x) == truth else { return nil }
        return Chain(right.map { Side($0) }, [.equivalent], modulus: algebra.number(Rational(m))).latex
    }

    /// `x\equiv 2,5\pmod{6}`
    private func list(_ x: String, _ values: Residues, like claim: Claim?) -> String? {
        if values.values.isEmpty { return "\\text{no solution}" }
        // The smallest modulus that says the same
        var all = values
        for m in 2..<max(values.modulus, 3) where values.modulus % m == 0 {
            let small = Residues(modulus: m, values: Set(values.values.map { $0 % m }))
            if small.spread(to: values.modulus) == values, claim?.moduli.first.flatMap(\.int) == m || values.values.count > 4 { all = small; break }
        }
        return all.values.count > 4 ? nil : "\(x)\\equiv \(all.values.sorted().map(String.init).joined(separator: ",\\ "))\\pmod{\(all.modulus)}"
    }
}
