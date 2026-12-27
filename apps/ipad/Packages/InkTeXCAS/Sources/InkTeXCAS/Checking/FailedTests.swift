import Foundation

/// A test that comes out false: `8 = 2\cdot 2+3` for the question whether P(2|8) lies on a line, or `3^{2}+4^{2} = 6^{2}` for a right angle. That both sides differ is what comes out, and no slip.
struct FailedTest: Equatable {
    /// The lines with a mark that goes as soon as the page shows that this is a test.
    var lines: [Int]
    var last: Int
    var left: Expr
    var right: Expr
}

extension StepChecker {
    /// Takes the marks back from the lines of a test once the two values stand side by side, as in `8 = 7` or `25 \neq 36`, or once words say that it failed.
    func tested(_ line: MathLine, _ outcome: Outcome, at index: Int, after node: Node) -> Outcome {
        let open = node.state.test.flatMap { index - $0.last < 4 ? $0 : nil }
        guard open != nil || outcome.finding.rank == 3 else { return outcome }
        var result = outcome
        func withdraw(_ test: FailedTest) { for line in test.lines { result.amendments[line] = .posed } }
        guard let (sides, isUnequal, isRefused) = numbers(line.latex, node.state) else {
            result.state.test = open
            if let open, outcome.finding.rank < 2, Remarks.saysNo(line.latex) {
                withdraw(open)
                result.state.test = nil
            }
            return result
        }
        let test = FailedTest(lines: [index], last: index, left: sides.left, right: sides.right)
        if let open, let (isSame, isShorter) = goesOn(test, open) {
            guard isSame else {
                result.state.test = nil
                return outcome.finding.rank == 3 ? result : wrongValue(test, open).map { (result.finding, result.suggestion) = ($0, nil); return result } ?? result
            }
            let isShown = sides.left.isWritten && sides.right.isWritten, areWorkedOut = isShorter && open.left.steps > 0 && open.right.steps > 0
            guard isShown || isUnequal || isRefused || areWorkedOut else {
                // 6+4 = 11 below 2\cdot 3+4 = 11 may still be a slip.
                result.state.test = FailedTest(lines: open.lines + [index], last: index, left: sides.left, right: sides.right)
                return result
            }
            withdraw(open)
            result = Outcome(state: node.state, amendments: result.amendments, parsed: outcome.parsed)
            result.state.test = FailedTest(lines: [], last: index, left: sides.left, right: sides.right)
            return result
        }
        guard outcome.finding.rank == 3, !isUnequal else { return result }
        if isRefused || line.latex.contains("?") || Self.isAboutPoint(line.latex) || isRightAngle(sides.left, sides.right) || sides.areAll && isPutIn(sides.left, sides.right, node.state) {
            result = Outcome(state: node.state, parsed: outcome.parsed)
            result.state.test = FailedTest(lines: [], last: index, left: sides.left, right: sides.right)
        } else { result.state.test = test }
        return result
    }

    /// The two sides of a statement about numbers that does not hold.
    /// - Returns: `areAll` if there are no others.
    private func numbers(_ latex: String, _ state: Derivation) -> (sides: (left: Expr, right: Expr, areAll: Bool), isUnequal: Bool, isRefused: Bool)? {
        guard latex.utf8.count < 200, var tokens = Lexer.tokens(latex) else { return nil }
        if let arrow = tokens.firstIndex(where: { ["\\Rightarrow", "\\Longrightarrow", "\\rightarrow", "\\Leftrightarrow", "\\therefore", "\\implies"].contains($0) }), arrow > 2 { tokens = Array(tokens[..<arrow]) }
        if let end = tokens.firstIndex(where: { $0 == ")" }), end + 1 < tokens.count, tokens[end + 1] == ":", Self.isAboutPoint(latex) { tokens = Array(tokens[(end + 2)...]) }
        var isRefused = false
        while let last = tokens.last, tokens.count > 3, last.first == "\"" || ["\\lightning", "\\times", "\\checkmark", "\\cross"].contains(last) {
            isRefused = isRefused || last == "\\lightning" || Remarks.isNo(String(last.dropFirst()))
            tokens.removeLast()
        }
        guard let line = try? LineParser.parse(tokens, context: state.context, reading: state.reading), line.steps.count == 1, let chain = line.steps[0].claim.chain, chain.sides.count > 1, chain.sides.count < 5, chain.sides.count == chain.exprs.count, chain.modulus == nil,
              chain.relations.allSatisfy({ $0 == .equal || $0 == .unequal }), chain.variables.isEmpty || state.scope.functions.count > 0 else { return nil }
        let all = chain.exprs.map(state.scope.resolve)
        guard all.variables.isEmpty, !all.contains(where: { $0.hasUnknownFunction || $0.hasMatrix || $0.isComplex || $0.hasPlusMinus || $0.usesCalculus }), case let values = all.map({ $0.number() }), values.allSatisfy(\.isFinite), let at = values.indices.first(where: { !Self.isNear(values[$0], values[0]) }) else { return nil }
        // Only two values, or one of the calculations has a slip.
        guard values[at...].allSatisfy({ Self.isNear($0, values[at]) || Self.isNear($0, values[0]) }) else { return nil }
        return ((chain.exprs[at - 1], chain.exprs[at], chain.sides.count == 2), chain.relations[at - 1] == .unequal, isRefused)
    }

    private static func isNear(_ a: Double, _ b: Double) -> Bool { abs(a - b) <= 1e-9 * max(1, abs(a), abs(b)) }

    /// Whether a line works on the test above: with the same two values, or with both of them multiplied by the same number. If not both are the same, one side still has to be.
    private func goesOn(_ new: FailedTest, _ old: FailedTest) -> (isSame: Bool, isShorter: Bool)? {
        let (a, b, p, q) = (new.left.number(), new.right.number(), old.left.number(), old.right.number()), isShorter = new.left.steps + new.right.steps < old.left.steps + old.right.steps
        if Self.isNear(a, p) && Self.isNear(b, q) || Self.isNear(a, q) && Self.isNear(b, p) { return (true, isShorter) }
        // 39 = 36 for \frac{3}{4} = \frac{9}{13}
        if a * q != 0, old.left.steps > 0, old.right.steps > 0, Self.isNear(a * q, b * p) || Self.isNear(a * p, b * q) { return (true, true) }
        return old.lines.isEmpty && isShorter && Self.isNear(a, p) != Self.isNear(b, q) ? (false, true) : nil
    }

    /// `8 = 6` below `8 = 2\cdot 2+3`: the test fails, but with another value.
    private func wrongValue(_ new: FailedTest, _ old: FailedTest) -> Finding? {
        let isLeft = !Self.isNear(new.left.number(), old.left.number()), (own, right) = isLeft ? (new.left, old.left) : (new.right, old.right)
        guard own.isWritten, right.steps > 0, !right.hasDecimals, !own.hasDecimals, let value = right.neat.rational, value.isInteger else { return nil }
        return .wrong(Mistake(.arithmetic, "Check \(right.inline): it is $\(Expr(value).latex)$, not \(own.inline).", weight: 5))
    }

    /// `P(2|8):` in front of the numbers
    private static func isAboutPoint(_ latex: String) -> Bool {
        latex.contains(":") && latex.range(of: #"^\s*(\\text\{[^}]*\})?\s*(\\text\{)?[A-Z]?\}?(_\{?\d+\}?|')?\s*(\\left)?\([^()=]{1,30}(\||,|;|\\mid|\\vert)[^()=]{1,30}\)(\s|\\)*:(\s|\\)*[^=]*="#, options: .regularExpression) != nil
    }

    /// `3^{2}+4^{2} = 6^{2}` asks for a right angle. `3^{2}+4^{2} = 7^{2}` may be a slip with the square of a sum.
    private func isRightAngle(_ a: Expr, _ b: Expr) -> Bool {
        func side(_ e: Expr) -> Double? { if case .power(let u, .two) = e, u.rational != nil { return u.number() } else { return nil } }
        for (sum, square) in [(a, b), (b, a)] {
            guard case .sum(let terms) = sum, terms.count == 2, let u = side(terms[0]), let v = side(terms[1]), let w = side(square), u > 0, v > 0, w > 0 else { continue }
            return !Self.isNear(u + v, w)
        }
        return false
    }

    /// `6 = 3\cdot 3-4` for `y = 3x-4` puts a point into the equation, and `3^{2}+4^{2} = 6^{2}` three sides into `a^{2}+b^{2} = c^{2}`.
    private func isPutIn(_ a: Expr, _ b: Expr, _ state: Derivation) -> Bool {
        var known = state.known + (state.claim?.written.chains ?? []) + state.trail.claims.prefix(1).flatMap(\.written.chains)
        known += state.scope.values.filter { $0.value.variables.count == 1 }.map { Chain(.variable($0.key), .equal, $0.value) } + state.slopes.curves.map { Chain(.variable($0.key), .equal, $0.value) }
        known += state.scope.functions.filter { $0.value.parameters.count == 1 }.map { Chain(.variable("y"), .equal, $0.value.body) }
        return known.prefix(20).contains { chain in
            guard chain.isEquation, chain.exprs.count == 2, chain.variables.count > 1, chain.variables.count < 5 else { return false }
            return [(a, b), (b, a)].contains { p, q in
                guard let u = chain.exprs[0].values(in: p) ?? (chain.exprs[0] == p ? [:] : nil), let v = chain.exprs[1].values(in: q) ?? (chain.exprs[1] == q ? [:] : nil), u.allSatisfy({ v[$0.key] ?? $0.value == $0.value }), case let values = u.merging(v, uniquingKeysWith: { $1 }), values.count > 1 else { return false }
                // 3^{2}-1 = 9 is a slip, unless the page asks about the point (3|9).
                let isPoint = state.slopes.place.map { place in values.count == 2 && place.allSatisfy(values.values.contains) } ?? false
                guard isPoint || p == a && !chain.exprs[1].variables.isEmpty else { return false }
                // x = 2 above was not put in.
                return values.allSatisfy { name, value in (state.found[name] ?? state.given[name]).map { $0 == value } ?? true }
            }
        }
    }
}

extension Expr {
    /// `7`, `-2`, `0.5` or `\frac{3}{4}`: nothing is left to work out.
    var isWritten: Bool { rational != nil || decimalValue != nil }
}

extension Remarks {
    private static let no: Set<String> = ["no", "not", "nt", "isnt", "never", "false", "wrong", "falsch", "nein", "nicht", "kein", "keine", "keinen", "ungleich", "f", "fa", "fail", "fails", "failed", "widerspruch", "contradiction", "non", "pas", "faux", "ne", "falso", "nee", "niet", "geen", "nie", "ej"]

    /// Words that say that something does not hold: "not right-angled", "liegt nicht auf g", "falsch"
    static func isNo(_ word: String) -> Bool {
        word.lowercased().replacingOccurrences(of: ".", with: "").split(whereSeparator: { !$0.isLetter }).contains { no.contains(String($0)) } || refuses(word)
    }

    /// The same for a whole line, also `P \notin g`
    static func saysNo(_ latex: String) -> Bool {
        if ["\\notin", "\\not\\in", "\\lightning", "\\not \\in"].contains(where: latex.contains) { return true }
        guard latex.contains("\\text"), let tokens = Lexer.tokens(latex) else { return false }
        return tokens.contains { $0.first == "\"" && isNo(String($0.dropFirst())) }
    }
}
