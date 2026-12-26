import Foundation

/// What one line turned out to be.
enum Finding: Equatable {
    /// Nothing to say: a new statement, or something out of reach.
    case silent
    case correct(note: String? = nil, follows: Int? = nil)
    case incomplete(Mistake, correction: String? = nil)
    case wrong(Mistake, correction: String? = nil, follows: Int? = nil)

    var rank: Int {
        switch self {
        case .silent: return 0
        case .correct: return 1
        case .incomplete: return 2
        case .wrong: return 3
        }
    }

    /// Whether no other reading of the line has to be tried.
    var isSettled: Bool {
        switch self {
        case .correct: return true
        case .incomplete(let mistake, _): return mistake.isNotation || mistake.kind == .missingConstant
        case .silent, .wrong: return false
        }
    }

    var isAccepted: Bool { if case .wrong = self { return false } else { return true } }
    static func worse(_ a: Finding, _ b: Finding) -> Finding { b.rank > a.rank ? b : a }

    var mark: CheckMark? {
        switch self {
        case .silent: return nil
        case .correct(let note, let follows): return CheckMark(level: .correct, note: note, follows: follows)
        case .incomplete(let mistake, let correction): return CheckMark(level: .incomplete, hint: mistake.hint, kind: mistake.kind, correction: correction)
        case .wrong(let mistake, let correction, let follows): return CheckMark(level: .wrong, hint: mistake.hint, kind: mistake.kind, correction: correction, follows: follows)
        }
    }
}

/// A claim or expression that the next line is measured against: as the student wrote it, and as it should have been.
struct Strand<Value: Equatable>: Equatable {
    var written: Value
    /// Set once a slip was made.
    var truth: Value?
    /// The line with that slip.
    var fault: Int?
    var line: Int
}

/// Everything that is known after some lines. A value, so that other readings of a line can be tried without a trace.
struct Derivation: Equatable {
    var scope = Scope()
    var claim: Strand<Claim>?
    var expression: Strand<Expr>?
    /// The first claim of this problem; solutions have to fit it as well.
    var origin: Claim?
    /// Statements that hold together, such as the equations of a system.
    var known: [Chain] = []
    /// Values that the student found, right or wrong.
    var found: [String: Expr] = [:]
    /// Solutions still missing from a line, which a later line may add.
    var pending: [Pending] = []
    /// How notation with two meanings is read on this page.
    var reading: Reading = []
    /// The last line with several letters and `\pm`, of which later lines may take one half each.
    var branches: Claim?
    /// Bounds such as `x > 0` that were given on the page.
    var limits: [Claim] = []
    /// Letters stand for matrices here: their order matters, and most of what holds for numbers does not.
    var hasMatrixLetters = false
    /// Ends of lines further up, which a line that starts with `=` may go on from.
    var earlier: [Expr] = []
    /// Something above could not be read.
    var hasGap = false
    /// Groups, residues or finite fields: the usual arithmetic does not count.
    var hasOtherArithmetic = false
    /// There is a definite integral, so an antiderivative on the way to it needs no constant.
    var hasBounds = false

    struct Pending: Equatable {
        var line: Int
        var x: String
        /// To be added, or if `isExtra` to be thrown out.
        var values: [Double]
        var isExtra = false
        var parent: Claim
    }
}

/// Judges one line after the other.
struct Judge {
    var state: Derivation
    let line: Int
    let algebra: Algebra
    let solver: Solver
    let budget: Budget
    var cleared: Set<Int> = []

    init(_ state: Derivation, line: Int, budget: Budget, prefersDecimals: Bool) {
        (self.state, self.line, self.budget) = (state, line, budget)
        algebra = Algebra(prefersDecimals: prefersDecimals)
        solver = Solver(algebra: algebra)
    }

    var identity: Identity { Identity(algebra: algebra, budget: budget) }
    func tidy(_ e: Expr) -> Expr { algebra.form(e).map(algebra.expr) ?? e }

    mutating func judge(_ all: Line) -> Finding {
        var result = Finding.silent
        let start = state
        if let e = state.expression?.written, state.earlier.last != e { state.earlier = state.earlier.suffix(4) + [e] }
        // `z = 1 \Rightarrow w = -i` tries a value, `0 < y < \pi \Rightarrow \sin y > 0` a case. The next line may try another.
        var isCase = false, isGuess = false
        defer {
            if isCase {
                let found = state.found
                state = start
                state.found.merge(found) { $1 }
            }
        }
        for (i, step) in all.steps.enumerated() {
            if !state.hasMatrixLetters, step.claim.contains(where: \.isMatrixNode), step.claim.exprs.contains(where: \.hasMatrixLetters) { state.hasMatrixLetters = true }
            if !state.hasBounds, step.claim.contains(where: { (e: Expr) in if case .integral(_, _, _?, _) = e { return true } else { return false } }) { state.hasBounds = true }
            state.limits += step.conditions.filter { single($0) != nil }
            let before = state
            var finding = judge(step)
            if step.isLoose || isGuess, !finding.isAccepted { (state, finding) = (before, .silent) }
            if i == 0, all.steps.count > 1, !step.isDerived, step.claim.chains.count == 1, isSolved(step.claim) || step.claim.chain.map({ $0.solvedName != nil && $0.right?.expr.name != nil }) == true, start.claim != nil {
                let isBound = step.claim.contains { (r: Relation) in r.isInequality }
                isGuess = state.hasGap
                if finding == .silent || isBound && !finding.isAccepted {
                    finding = .silent
                    state.claim = Strand(written: step.claim, line: line)
                    isCase = !all.steps[1].claim.variables.isSubset(of: step.claim.variables) || isBound
                }
            }
            result = Finding.worse(result, finding)
        }
        return result
    }

    private mutating func judge(_ step: Step) -> Finding {
        if step.isGiven { startOver() }
        let claim = renamed(step.claim)
        switch claim {
        case .chain(let chain): return self.chain(chain, step)
        case .member(let side, let set, _) where side.expr.name != nil && [.reals, .integers, .naturals, .rationals, .complexes].contains(set) && !step.isDerived:
            state.limits.append(claim)
            return .silent
        case .any, .all, .member, .solutionSet, .noSolution, .allReals:
            define(claim)
            return follow(state.scope.resolve(claim), step)
        case .undefined:
            guard let expression = state.expression else { return .silent }
            return note(identity.compare(expression.written, .quotient(.one, .zero)), expression.written, .quotient(.one, .zero))
        }
    }

    private mutating func startOver() {
        (state.claim, state.expression, state.origin, state.known, state.found) = (nil, nil, nil, [], [:])
    }

    /// `x_{1} = 2, x_{2} = 3` are two values of the `x` above, and `L = \{2, 3\}` is its solution set.
    private func renamed(_ claim: Claim) -> Claim {
        guard let current = state.claim?.written else { return claim }
        let names = current.variables
        func base(_ name: String) -> String? {
            guard !names.contains(name), let end = name.range(of: "_{"), names.contains(String(name[..<end.lowerBound])), name.hasSuffix("}"), Int(name[end.upperBound...].dropLast()) != nil else { return nil }
            return String(name[..<end.lowerBound])
        }
        switch claim {
        case .chain(let chain):
            guard let name = chain.left?.expr.name, let plain = base(name) else { return claim }
            var chain = chain
            chain.sides[0] = Side(.variable(plain), latex: plain)
            return .chain(chain)
        case .all(let all):
            let new = all.map(renamed)
            if new != all, Set(new.compactMap { $0.chain?.solvedName }).count == 1 { return .any(new) }
            return .all(new)
        case .any(let all): return .any(all.map(renamed))
        case .member(let side, let set, false):
            if let name = side.expr.name, !names.contains(name), ["L", "S", "M", "\\mathbb{L}"].contains(name) { return .solutionSet(set) }
            return claim
        default: return claim
        }
    }

    // MARK: Definitions

    private mutating func define(_ claim: Claim) {
        if case .all(let all) = claim { all.forEach { define($0) } }
        guard case .chain(let chain) = claim, chain.sides.count >= 2, chain.relations[0].claimsEquality, let left = chain.left?.expr, let right = chain.sides[1]?.expr else { return }
        define(left, right)
    }

    private mutating func define(_ left: Expr, _ right: Expr) {
        if case .apply(let name, 0, let arguments) = left, case let names = arguments.compactMap(\.name), names.count == arguments.count, Set(names).count == names.count {
            let body = state.scope.resolve(right)
            // E[X] = 0 is about one X, y[n] = 0 about all n.
            // m(P_{3}, x) is about one P, and i(\tau) = ... a value of a known i(t).
            if names.count > 1, names.contains(where: { $0.contains("_") }) { return }
            if let known = state.scope.functions[name], known.parameters != names, known.parameters.count == names.count { return }
            if name.hasSuffix("["), !names.allSatisfy({ ["n", "k", "m", "i", "j", "t", "l", "z"].contains($0) }) { return }
            // f(x) = f(x+1) defines nothing.
            guard !body.contains(where: { if case .apply(name, _, _) = $0 { return true } else { return false } }) else { return }
            // u(L) = 1 is a value at one place.
            if body.variables.isDisjoint(with: names), !names.allSatisfy({ ["x", "y", "z", "t", "s", "n", "k", "\\theta", "f", "\\omega"].contains($0) }) { return }
            state.scope.functions[name] = .init(parameters: names, body: body)
        } else if let name = left.name, !right.depends(on: name), !name.hasPrefix("d") || name.count == 1 {
            // A = LL^{T} says nothing new about a matrix with numbers.
            if right.hasMatrixLetters, state.scope.values[name]?.hasMatrix == true { return }
            state.scope.values[name] = state.scope.resolve(right)
        }
    }

    // MARK: Chains

    private mutating func chain(_ chain: Chain, _ step: Step) -> Finding {
        if chain.modulus != nil { return modular(chain, step) }
        let resolved = Chain(chain.sides.map { $0.map { Side(state.scope.resolve($0.expr), latex: $0.latex) } }, chain.relations)
        let sides = resolved.sides
        if sides.count == 1 { return loneExpression(sides[0]!.expr, step) }

        var result = Finding.silent
        var start = 1
        if sides[0] == nil {
            // `= ...` goes on from the line above.
            guard let expression = state.expression, let next = sides[1]?.expr else {
                if let last = sides[sides.count - 1]?.expr { state.expression = Strand(written: last, line: line) }
                return .silent
            }
            if isCondition(expression.written, next) {
                condition(Chain(expression.written, .equal, next))
                return .silent
            }
            // `\geq ...` and `\approx ...` start from here.
            if !resolved.relations[0].claimsEquality || resolved.relations[0] != .equal && !next.variables.isEmpty {
                state.expression = Strand(written: next, line: line)
                state.earlier = []
                return .silent
            }
            let before = state
            result = rewrite(expression, next, isCertain: true)
            // Something may have been worked out in between: the line goes on from an earlier one.
            if !result.isAccepted, before.earlier.contains(where: { identity.compare($0, next, explains: false).isEqual }) {
                state = before
                state.expression = Strand(written: next, line: line)
                result = .correct()
            } else if case .wrong(let mistake, _, _) = result, before.hasGap, mistake.weight < 5 {
                state = before
                state.expression = Strand(written: next, line: line)
                result = .silent
            }
        } else {
            result = first(resolved, chain, step)
            if chain.relations[0].claimsEquality, let left = chain.left?.expr, let right = chain.sides[1]?.expr, result.isAccepted || left.name != nil { define(left, right) }
            start = 1
        }
        // The links behind the first are rewriting: a = b = c.
        for i in start..<(sides.count - 1) {
            guard let a = sides[i]?.expr, let b = sides[i + 1]?.expr, resolved.relations[i].claimsEquality else { continue }
            // f'(x) = 2x-4 = 0 asks where that is so.
            if isCondition(a, b) {
                condition(Chain([sides[i], sides[i + 1]], [.equal]))
                continue
            }
            let strand = state.expression.map { $0.written == a ? $0 : Strand(written: a, truth: nil, fault: nil, line: line) } ?? Strand(written: a, line: line)
            let before = state, finding = rewrite(strand, b, isCertain: true)
            if resolved.relations[i] != .equal, !finding.isAccepted, isClose(a, b) || !b.variables.isEmpty {
                state = before
                if i == 1, let left = sides[0] { state.claim = Strand(written: .chain(Chain([left, sides[2]], [.equal])), line: line) }
                state.expression = Strand(written: b, line: line)
                continue
            }
            if finding == .silent, a != b { state.known.append(Chain(a, .equal, b)) }
            result = Finding.worse(result, finding)
        }
        return result
    }

    /// Whether `a = b` asks for something: `b` is a number and `a` is not.
    private func isCondition(_ a: Expr, _ b: Expr) -> Bool {
        b.variables.isEmpty != a.variables.isEmpty && !a.hasMatrix && !b.hasMatrix && !b.hasPlusMinus && !identity.compare(a, b, explains: false).isEqual
    }

    /// With derivatives worked out.
    private func worked(_ e: Expr) -> Expr {
        guard e.usesCalculus else { return e }
        return e.map { node in
            switch node {
            case .derivative(let a, let x, let order) where a.depends(on: x):
                let result = (0..<order).reduce(a) { e, _ in e.differentiated(by: x) }
                return result.isUndefined ? node : tidy(result)
            case .evaluated(let a, let x, nil, let to): return a.replacing(x, with: to)
            default: return node
            }
        }
    }

    private mutating func condition(_ chain: Chain) {
        let chain = Chain(chain.sides.map { $0.map { side in Side(worked(side.expr), latex: side.latex) } }, chain.relations)
        state.claim = Strand(written: .chain(chain), line: line)
        state.origin = .chain(chain)
        state.pending = []
        state.known.append(chain)
        state.expression = nil
    }

    /// Whether something else on the page links these letters, so that two different expressions may still be equal here.
    private func hasFacts(about names: Set<String>) -> Bool {
        state.known.contains { fact in
            guard !fact.exprs.variables.isDisjoint(with: names) else { return false }
            if case .apply = fact.left?.expr { return false }
            // y = 3x+2 says nothing about x.
            if let name = fact.solvedName, !names.contains(name) { return false }
            return !(fact.isEquation && algebra.form(fact.exprs[0] - fact.exprs[1])?.isZero == true)
        }
    }

    /// The first two sides of `a = b = c`.
    private mutating func first(_ chain: Chain, _ raw: Chain, _ step: Step) -> Finding {
        guard let left = chain.sides[0]?.expr, let right = chain.sides[1]?.expr, let rawLeft = raw.sides[0]?.expr else { return .silent }
        if chain.relations[0] == .approximately, !left.variables.isEmpty || !right.variables.isEmpty, !identity.compare(left, right, explains: false).isEqual { return .silent }
        let relation = chain.relations[0], whole = Claim.chain(chain.sides.count > 2 && chain.relations.contains(where: \.isInequality) ? chain : Chain([chain.sides[0], chain.sides[1]], [relation]))
        defer { if state.expression?.line != line || state.expression?.written != right { state.expression = Strand(written: right, truth: nil, fault: nil, line: line) } }
        guard relation.claimsEquality else { return follow(whole, step) }

        if left.variables.isEmpty, right.variables.isEmpty, !left.hasMatrix, !right.hasMatrix || left.isMatrixNode {
            // Two numbers: a calculation, or the end of an equation without solutions.
            let verdict = identity.compare(left, right)
            if rawLeft != left, !verdict.isEqual, isElsewhere(rawLeft, verdict, step) {
                if let (name, x) = signature(rawLeft) { state.scope.functions[name] = .init(parameters: x, body: right) }
                return .silent
            }
            if case .different = verdict, let current = state.claim, current.written.chain?.isEquation == true, let x = single(current.written), region(x).stretches(current.written)?.isEmpty == true {
                return .correct(note: "This can never be true, so there is no solution.")
            }
            if verdict.isEqual, left == right || left == .power(.i, 2) { return .silent }
            if relation != .equal, !verdict.isEqual, isClose(left, right) { return .silent }
            return note(verdict, left, right)
        }
        // Something that has to be worked out: a derivative, a value of f, a determinant.
        let isKnown = rawLeft != left && !(raw.sides[0]?.expr.name != nil && left.hasMatrix && state.scope.values[raw.sides[0]!.expr.name!] == right)
        if isKnown || left.usesCalculus && right.isZero && !isEquationWithDerivative(left, right) || left.contains(where: { if case .determinant = $0 { return true } else { return false } }), isCondition(left, right) {
            condition(Chain([chain.sides[0], chain.sides[1]], [.equal]))
            return .silent
        }
        if left.usesCalculus && !isEquationWithDerivative(left, right) || isKnown || left.contains(where: { if case .determinant = $0 { return true } else { return false } }) {
            let verdict = measure(left, right)
            if isKnown, !verdict.isEqual, isElsewhere(rawLeft, verdict, step) {
                if case .function = definition(of: rawLeft), let (name, x) = signature(rawLeft) { state.scope.functions[name] = .init(parameters: x, body: right) }
                return .silent
            }
            if verdict != .unknown || isKnown {
                if case .function(let f) = definition(of: rawLeft), f == right { return .silent }
                return note(verdict, left, right)
            }
        }
        if left.hasMatrix || right.hasMatrix {
            guard rawLeft.name == nil else { return .silent }
            // (t, x) = (t, at) is an equation.
            if case .matrix = left, !left.variables.isEmpty, !identity.compare(left, right, explains: false).isEqual { return .silent }
            return note(measure(left, right), left, right)
        }
        // The expression above, written again with its new form.
        if let expression = state.expression, expression.line != line, left.name == nil, state.claim == nil, identity.compare(expression.written, left, explains: false).isEqual {
            if isCondition(left, right) {
                condition(Chain([chain.sides[0], chain.sides[1]], [.equal]))
                return .silent
            }
            return note(measure(left, right), left, right)
        }
        if left.name == nil || state.claim != nil {
            let before = state
            let finding = follow(whole, step)
            if finding != .silent { return finding }
            // On its own: an identity, a slip in one, or an equation to be solved.
            if left.name == nil, let alone = lone(left, right, relation) {
                if case .correct = alone { state = before }
                return alone
            }
            return .silent
        }
        return follow(whole, step)
    }

    /// `\frac{26}{11} \approx 2.4`
    private func isClose(_ a: Expr, _ b: Expr) -> Bool {
        guard a.variables.isEmpty, b.variables.isEmpty, !a.hasMatrix, !b.hasMatrix else { return false }
        var env = Env()
        let (p, q) = (a.lanes(&env).v[0], b.lanes(&env).v[0])
        return p != q && abs(p - q) <= 0.01 * abs(p)
    }

    /// Whether a known function may have another value here: in another case, for a letter of another kind, or where the formula says nothing.
    private func isElsewhere(_ left: Expr, _ verdict: Identity.Verdict, _ step: Step) -> Bool {
        if step.conditions.contains(where: { $0.contains { (r: Relation) in r.isInequality } }) { return true }
        // u = x^{2} after u(x) = ... may be another u.
        if let name = left.name, state.scope.functions[name] != nil { return true }
        guard case .apply(let name, 0, let arguments) = left, let f = state.scope.functions[name] else { return false }
        if zip(f.parameters, arguments).contains(where: { x, argument in argument.name.map { $0 != x } == true }) { return true }
        if case .different(let diagnosis?) = verdict, diagnosis.mistake.kind == .divisionByZero { return true }
        return false
    }

    private func signature(_ e: Expr) -> (String, [String])? {
        guard case .apply(let name, 0, let arguments) = e, case let names = arguments.compactMap(\.name), names.count == arguments.count else { return nil }
        return (name, names)
    }

    private enum Definition { case none, function(Expr) }
    private func definition(of e: Expr) -> Definition {
        if case .apply(let name, 0, let arguments) = e, let f = state.scope.functions[name], arguments.compactMap(\.name) == f.parameters { return .function(f.body) }
        return .none
    }

    /// `y' + y = 0`, or a derivative of letters that do not depend on the variable: nothing to work out.
    private func isEquationWithDerivative(_ left: Expr, _ right: Expr) -> Bool {
        left.contains { node in
            switch node {
            case .apply(_, let primes, _): return primes > 0
            case .derivative(let a, let x, _): return !a.depends(on: x)
            case .integral(let a, let x, _, _): return !a.depends(on: x) && a.rational == nil && !a.variables.isEmpty
            default: return false
            }
        }
    }

    /// An equation without anything above it. Only slips that leave no sensible equation are pointed out.
    private func lone(_ left: Expr, _ right: Expr, _ relation: Relation) -> Finding? {
        guard relation.claimsEquality, left != right, !isEquationWithDerivative(left, right) else { return nil }
        // P^{2} = P and I_{n}^{-1} = I_{n} are about matrices.
        func isPowerOfMatrix(_ e: Expr) -> Bool {
            if case .power(let a, let n) = e { return n.int != nil && isPowerOfMatrix(a) }
            return e.name?.first?.isUppercase == true
        }
        if isPowerOfMatrix(left), isPowerOfMatrix(right) { return nil }
        let verdict = measure(left, right)
        switch verdict {
        case .equal: return .correct()
        case .missingConstant: return state.hasBounds ? .correct() : finding(verdict, left, right, isCertain: true)
        case .different(let diagnosis?):
            guard diagnosis.isExplained, diagnosis.mistake.weight >= 3, left.variables == right.variables else { return nil }
            if left.variables.count == 1, let x = left.variables.first {
                // (x+2)^{2} = x^{2}+4 only holds for 0, so it is no equation to solve.
                let roots = solver.solve(left, right, for: x)
                guard !roots.hasMany, roots.roots.allSatisfy({ abs($0.value) < 1e-9 || abs(abs($0.value) - 1) < 1e-9 }), roots.roots.count + (diagnosis.mistake.weight >= 5 ? 0 : 1) <= 2 else { return nil }
            } else {
                // ug = g^{-1}u is an equation. (a+b)^{2} = a^{2}+b^{2} is not.
                let slips: Set<MistakeKind> = [.powerOfSum, .crossTerm, .rootOfSum, .logOfSum, .logOfProduct, .logOfPower, .logQuotient, .functionOfSum, .unlikeTerms, .addedFractions, .partialDistribution, .minusNotDistributed, .illegalCancel,
                                               .powerOfProduct, .multipliedExponents, .addedExponents, .trigIdentity, .rootOfProduct]
                guard diagnosis.mistake.weight >= 5, slips.contains(diagnosis.mistake.kind) else { return nil }
            }
            return finding(verdict, left, right, isCertain: true)
        default: return nil
        }
    }

    // MARK: Expressions

    private mutating func loneExpression(_ e: Expr, _ step: Step) -> Finding {
        defer { if state.expression?.line != line { state.expression = Strand(written: e, line: line) } }
        guard let expression = state.expression, state.claim == nil, expression.written != e else {
            if state.claim != nil, !step.isDerived { state.claim = nil; state.known = []; state.origin = nil }
            return .silent
        }
        let finding = rewrite(expression, e, isCertain: step.isDerived)
        if case .wrong(let mistake, _, _) = finding, !step.isDerived, mistake.weight < 3 {
            state.expression = Strand(written: e, line: line)
            return .silent
        }
        return finding
    }

    /// One expression after another that should have the same value.
    private mutating func rewrite(_ strand: Strand<Expr>, _ new: Expr, isCertain: Bool) -> Finding {
        let old = strand.written
        let verdict = measure(old, new)
        if case .different(let diagnosis) = verdict {
            // Back on the right track after a slip, or with a value put in.
            if let truth = strand.truth, identity.compare(truth, new, explains: false).isEqual {
                state.expression = Strand(written: new, line: line)
                return .correct()
            }
            if !state.found.isEmpty || !state.scope.values.isEmpty, let known = substituted(old), known != old {
                let inner = identity.compare(known, new)
                if inner.isEqual || (new.variables.isSubset(of: known.variables) && !new.variables.isSuperset(of: old.variables) && diagnosis?.isExplained != true) {
                    state.expression = Strand(written: new, truth: inner.isEqual ? nil : known, fault: inner.isEqual ? nil : line, line: line)
                    return finding(inner, known, new, isCertain: true)
                }
            }
            // The same once u = 2x and the like are put in.
            let values = state.scope.values.filter { !$0.value.depends(on: $0.key) }
            if !values.isEmpty, !old.variables.union(new.variables).isDisjoint(with: values.keys) {
                let (p, q) = (old.replacing(values).replacing(values), new.replacing(values).replacing(values))
                if p != old || q != new, identity.compare(p, q, explains: false).isEqual {
                    state.expression = Strand(written: new, truth: strand.truth, fault: strand.fault, line: line)
                    return .correct(follows: strand.fault)
                }
            }
            let result = finding(verdict, old, new, isCertain: isCertain)
            if case .wrong = result { state.expression = Strand(written: new, truth: strand.truth ?? old, fault: strand.fault ?? line, line: line) }
            else { state.expression = Strand(written: new, line: line) }
            return result
        }
        if verdict == .missingConstant, state.hasBounds {
            state.expression = Strand(written: new, truth: strand.truth, fault: strand.fault, line: line)
            return .correct(follows: strand.fault)
        }
        if verdict == .missingConstant {
            // Go on as if it were there.
            state.expression = Strand(written: new + .variable("C"), truth: strand.truth, fault: strand.fault, line: line)
            return finding(verdict, old, new, isCertain: true)
        }
        state.expression = Strand(written: new, truth: strand.truth, fault: strand.fault, line: line)
        guard verdict == .equal else { return .silent }
        return .correct(follows: strand.fault)
    }

    /// With the values found so far put in.
    private func substituted(_ e: Expr) -> Expr? {
        var values = state.found
        for (name, value) in state.scope.values where value.variables.isEmpty && values[name] == nil { values[name] = value }
        guard !values.isEmpty else { return nil }
        return e.replacing(values)
    }

    /// Whether nothing would be said even if the two differ.
    private func isPointless(_ old: Expr, _ new: Expr) -> Bool {
        !new.variables.subtracting(["C", "c", "K", "k"]).isSubset(of: old.variables) || old.contains(where: { $0.isOpen && $0.usesCalculus }) || new.contains(where: \.isOpen) && new.usesCalculus && !old.hasOpenPart
            || old.hasMatrixLetters || new.hasMatrixLetters || old.hasVectorLetters != new.hasVectorLetters
    }

    /// Compares, and only looks for an explanation if it could be shown.
    private func measure(_ old: Expr, _ new: Expr) -> Identity.Verdict { identity.compare(old, new, explains: !isPointless(old, new)) }

    private func finding(_ verdict: Identity.Verdict, _ old: Expr, _ new: Expr, isCertain: Bool) -> Finding {
        switch verdict {
        case .equal: return .correct()
        case .partly, .unknown: return .silent
        case .missingConstant: return .incomplete(Mistake(.missingConstant, "Add the constant: $+\\,C$."), correction: Printer.join(new.latex, "+C"))
        case .different(let diagnosis):
            guard let diagnosis else { return .silent }
            if let digits = moreDigits(old, new) { return .correct(note: "More exactly, this is $\(digits)$.") }
            // y[n] = b^{n}u[n]: the step only says where it starts.
            if old.hasUnknownFunction || new.hasUnknownFunction, old.withoutSteps != old || new.withoutSteps != new, identity.compare(old.withoutSteps, new.withoutSteps, explains: false).isEqual { return .silent }
            if isPointless(old, new) { return .silent }
            if diagnosis.mistake.weight < 5 && (old.hasIndexInWave || new.hasIndexInWave) { return .silent }
            if diagnosis.mistake.weight < 5, old.variables.count > 1, old.variables != new.variables, !old.usesCalculus { return .silent }
            if diagnosis.mistake.weight < 5 || old.variables != new.variables, hasFacts(about: old.variables.union(new.variables)) { return .silent }
            // Other letters mean that something else is going on, unless a slip explains it.
            let (a, b) = (old.variables, new.variables)
            // f'(x) = 0 and \int p\,dx = 1 ask for something; they do not claim a result.
            let isResult = old.usesCalculus && b.subtracting(["C", "c", "K", "k"]).isSubset(of: a) && !(b.isEmpty && identity.result(old)?.variables.isEmpty != true)
            let isSame = (a == b || isResult) && !old.hasUnknownFunction && !new.hasUnknownFunction
            guard diagnosis.isExplained && diagnosis.mistake.weight >= 3 || isCertain && isSame else { return .silent }
            if diagnosis.mistake.isNotation { return .incomplete(diagnosis.mistake) }
            return .wrong(diagnosis.mistake, correction: correction(diagnosis, new))
        }
    }

    /// `\frac{50000}{8.314}(...) = 0.648` with a last digit that is a little off, because numbers were rounded on the way.
    private func moreDigits(_ old: Expr, _ new: Expr) -> String? {
        guard case .decimal(let value, let places) = new.unsigned.1, places > 0, old.variables.isEmpty, !old.hasMatrix, old.steps >= 3, algebra.form(old)?.constant.map({ $0.decimalPlaces.map { $0 > places + 2 } ?? true }) ?? true else { return nil }
        var env = Env()
        let exact = old.lanes(&env).v[0], written = value.double * (new.unsigned.isNegative ? -1 : 1), gap = abs(exact - written)
        guard gap <= 3 * pow(10, -Double(places)), gap <= 0.005 * abs(exact) else { return nil }
        return Difference.text(exact, places + 1)
    }

    mutating func note(_ verdict: Identity.Verdict, _ old: Expr, _ new: Expr) -> Finding {
        let result = verdict == .missingConstant && state.hasBounds ? .correct() : finding(verdict, old, new, isCertain: true)
        if case .wrong = result, case .different(let diagnosis) = verdict { state.expression = Strand(written: new, truth: diagnosis?.right, fault: line, line: line) }
        return result
    }

    /// The right expression in the shape that is closest to what was written.
    private func correction(_ diagnosis: Diagnosis, _ new: Expr) -> String? {
        guard let right = diagnosis.right else { return nil }
        return best(right, like: new)?.latex
    }

    func best(_ right: Expr, like new: Expr) -> Expr? {
        guard !right.hasMatrix, let f = algebra.form(right) else { return right.isUndefined ? nil : right }
        let plain = algebra.expr(f)
        if let short = algebra.withRootBelow(f), short.size(limit: 120) < plain.size(limit: 120) { return short }
        // Whoever expands wants to see the terms.
        if new.terms.count == 1 || plain.terms.count > 6, let product = algebra.factored(f), !plain.variables.isEmpty, product.size(limit: 120) * 5 < plain.size(limit: 120) * 4 { return product }
        if new.factors.count > 1, new.factors.contains(where: { $0.terms.count > 1 }), let product = algebra.factored(f), product.contains(where: { if case .sum = $0 { return true } else { return false } }) { return product }
        return plain.size(limit: 120) <= max(40, right.size(limit: 120) * 2) ? plain : right
    }
}
