import Foundation

/// Lines that say again what the page has found already: one of the solutions, a share in percent, `\pi = 3.14`.
extension Judge {
    func restated(_ claim: Claim, _ step: Step, _ before: Derivation, isMarked: Bool) -> Finding? {
        if let finding = solutionPoint(step.latex, before) { return finding }
        guard let chain = claim.chain, chain.sides.count == chain.exprs.count else { return nil }
        if let finding = constant(chain) ?? share(chain, before) ?? valueInCase(chain, step, before) { return finding }
        return otherSolution(chain, step, before, isMarked) ?? identical(chain, step)
    }

    /// `x = 8` below `x = 0, x = 4`, where 8 does not solve the equation above either
    private func otherSolution(_ chain: Chain, _ step: Step, _ before: Derivation, _ isMarked: Bool) -> Finding? {
        guard !isMarked, !step.isCase, !step.isNamedCase, !step.isGiven, !step.isRefusal, step.conditions.isEmpty, step.refused.isEmpty, before.scope.functions.isEmpty, chain.isEquation, chain.exprs.count == 2, let x = chain.solvedName, chain.exprs[1].variables.isEmpty, !chain.exprs[1].hasPlusMinus,
              // x = 1 is tried between the zeros x = 0, x = 4 of an inequality.
              before.bounds.question?.written.isBound != true, !before.limits.contains(where: { $0.isBound && !$0.isAnswer && single($0) == x }) else { return nil }
        func found(_ one: Chain) -> Double? { one.exprs.count != 2 ? nil : one.solvedName == x ? number(one.exprs[1]) : one.exprs[1].name == x ? number(one.exprs[0]) : nil }
        let value = number(chain.exprs[1]), above = before.trail.claims.map(\.written)
        guard value.isFinite, !above.contains(where: { $0.contains { $0.hasUnknownFunction } || $0.chains.contains { $0.relations.contains(where: \.isInequality) } }), let last = above.lastIndex(where: { $0.chains.allSatisfy { found($0) != nil } && single($0) == x && !$0.exprs.contains(where: \.hasPlusMinus) }) else { return nil }
        let equations = above[..<last].filter { !$0.chains.allSatisfy { found($0) != nil } && single($0) == x }.flatMap(\.chains)
        guard let equation = equations.first, !equations.isEmpty, equations.allSatisfy({ $0.isEquation && $0.modulus == nil && $0.exprs.count == 2 }) else { return nil }
        // A set of solutions, or one value that was found
        let solutions = above[last].chains.compactMap(found)
        guard !solutions.isEmpty, solutions.count == above[last].chains.count, solutions.allSatisfy({ $0.isFinite && abs($0 - value) > 0.03 * max(1, abs($0)) }), !solutions.contains(where: { [$0.rounded(), $0.rounded(.up)].contains(value) && $0 != $0.rounded() }) else { return nil }
        for one in equations {
            let (p, q) = (one.exprs[0].number([x: value]), one.exprs[1].number([x: value]))
            guard p.isFinite, q.isFinite else { continue }
            if abs(p - q) <= 0.03 * max(abs(p), abs(q), 0.1) { return nil }
        }
        var page = self
        page.state = before
        if page.nextPoint([x: chain.exprs[1]]) != nil { return nil }
        let values = above[last].chains.map { "$\($0.latex)$" }, list = values.count == 1 ? values[0] : values.dropLast().joined(separator: ", ") + " and " + values.last!
        return .wrong(Mistake(.differentSolution, values.count == 1 ? "Above you found \(list), and $\(chain.latex)$ does not fit $\(equation.latex)$." : "This is none of the solutions above: \(list).", weight: 5))
    }

    /// `x = 1: y = 2\cdot 2-3` below `y = 2x-3`
    private func valueInCase(_ chain: Chain, _ step: Step, _ before: Derivation) -> Finding? {
        guard let y = chain.exprs[0].name, chain.exprs.count > 1, !step.conditions.isEmpty, chain.relations.allSatisfy({ $0 == .equal || $0 == .approximately }), chain.exprs[1].variables.isEmpty, let formula = [before.claim?.written.chain, before.scope.values[y].map { Chain(.variable(y), .equal, $0) }].compactMap({ $0 }).first(where: { $0.isEquation && $0.exprs.count == 2 && $0.solvedName == y }), !formula.exprs[1].usesCalculus, !formula.exprs[1].hasUnknownFunction else { return nil }
        var values: [String: Expr] = [:]
        for one in step.conditions.map(plainValues) { values.merge(one) { $1 } }
        let known = before.given.merging(values) { $1 }, own = formula.exprs[1].replacing(known)
        guard !formula.exprs[1].variables.isEmpty, own.variables.isEmpty, values.count == 1, let x = values.first, formula.exprs[1].variables.contains(x.key), !x.value.hasPlusMinus else { return nil }
        let (p, q) = (number(own), number(chain.exprs[1]))
        guard p.isFinite, q.isFinite, abs(p - q) > 0.02 * max(abs(p), abs(q), 0.1) else { return nil }
        // y = 2\cdot 2+3 with y = 2x+3 further up
        let others = before.known + [before.origin?.chain].compactMap { $0 }
        if others.contains(where: { $0.isEquation && $0.exprs.count == 2 && $0.solvedName == y && abs(number($0.exprs[1].replacing(known)) - q) <= 0.02 * max(abs(q), 0.1) }) { return nil }
        return .wrong(Mistake(.substitution, "Put $\(x.key)=\(x.value.latex)$ into $\(formula.latex)$ again: it gives $\(own.latex)$.", weight: 6), correction: Chain(chain.exprs[0], .equal, tidy(own)).latex)
    }

    /// `\pi = 5.1416`
    private func constant(_ chain: Chain) -> Finding? {
        guard chain.exprs.count == 2, chain.relations[0].claimsEquality, let new = WrittenNumber(chain.exprs[1]), new.unit <= 0.011, new.hasPoint else { return nil }
        let value: Double
        switch chain.exprs[0] {
        case .constant(.pi): value = .pi
        // The letter e may have any value.
        case .constant(.e) where abs((new.value - M_E).rounded() - (new.value - M_E)) < new.unit: value = M_E
        default: return nil
        }
        guard abs(new.value - value) > 1.5 * new.unit else { return nil }
        let places = max(2, Int(clamped: (-log10(new.unit)).rounded())), right = String(format: "%.\(min(places, 8))f", value)
        return .wrong(Mistake(.arithmetic, "Check the digits: \(chain.exprs[0].inline) is about $\(right)$.", weight: 5), correction: "\(chain.exprs[0].latex)\\approx \(right)")
    }

    /// `p = 14.5\%` below `p = \frac{1}{8}`
    private func share(_ chain: Chain, _ before: Derivation) -> Finding? {
        guard chain.exprs.count == 2, chain.relations[0].claimsEquality, let new = WrittenNumber(chain.exprs[1]), chain.exprs.contains(where: { $0.percentage != nil }) else { return nil }
        let old: Expr
        if let share = chain.exprs[0].percentage {
            guard chain.exprs[1].percentage == nil, new.hasPoint, let written = WrittenNumber(chain.exprs[0]), written.unit / 2 + new.unit * 0.51 < abs(written.value - new.value), max(written.value, new.value) < 20 * min(written.value, new.value) else { return nil }
            let right = String(format: "%g", written.value)
            return .wrong(Mistake(.percentage, "$\(share.latex)\\%$ is $\(right)$: divide by 100.", weight: 5), correction: Printer.join(chain.exprs[0].latex + "=", right))
        }
        // 80 = 100\%, 20 = 25\%
        if chain.latex.contains("100\\%") || before.latex.contains("100\\%") { return nil }
        if let name = chain.solvedName {
            guard let above = before.claim?.written.chain, above.solvedName == name, let last = above.exprs.last, case .quotient(let a, let b) = last, a.int != nil, b.int != nil, case let ratio = new.value / number(last), abs(ratio - 1) < 0.35 else { return nil }
            old = last
        } else {
            guard let written = WrittenNumber(chain.exprs[0]), written.unit / 2 + new.unit < abs(written.value - new.value), written.hasPoint || written.value == 1, max(written.value, new.value) < 20 * min(written.value, new.value) else { return nil }
            old = chain.exprs[0]
        }
        let value = number(old)
        guard value.isFinite, value > 0, abs(value - new.value) > new.unit * 1.01, let exact = algebra.form(old * 100)?.constant else { return nil }
        let shown = exact.isInteger ? exact.description : String(format: "%.1f", exact.double)
        return .wrong(Mistake(.percentage, "\(old.inline) is \(exact.isInteger ? "" : "about ")$\(shown)\\%$: multiply by 100.", weight: 5), correction: Printer.join(chain.exprs[0].latex + (exact.isInteger ? "=" : "\\approx "), shown + "\\%"))
    }

    /// `\sin^{2}x+\cos^{2}x\equiv 4` says that both sides are the same for every `x`.
    private func identical(_ chain: Chain, _ step: Step) -> Finding? {
        guard step.latex.contains("\\equiv"), chain.modulus == nil, chain.exprs.count == 2, chain.relations == [.equivalent], !state.hasOtherArithmetic, chain.exprs.allSatisfy({ !$0.hasUnknownFunction && !$0.hasMatrix && !$0.isOpen }), chain.variables.count == 1, let x = chain.variables.first, chain.solvedName == nil, chain.exprs.contains(where: { $0.contains { if case .function = $0 { return true } else { return false } } }) else { return nil }
        for value in [0.7, 1.3, 2.1] {
            let (p, q) = (chain.exprs[0].number([x: value]), chain.exprs[1].number([x: value]))
            guard p.isFinite, q.isFinite, abs(p - q) > 1e-6 * max(1, abs(p), abs(q)) else { return nil }
        }
        return .wrong(Mistake(.notEqual, "This does not hold for every $\(x)$. Try a value on both sides.", weight: 4))
    }
}

extension Judge {
    /// `HP(1|5)`, `\text{WP}(2|2)`: does the point lie on the graph, and is it of that kind?
    func graphPoint(_ latex: String, _ before: Derivation) -> Finding? {
        guard latex.count < 70, latex.contains("("), latex.contains(where: { "|,;/".contains($0) }) else { return nil }
        // y = x^{2}-4, if that is the only curve and no side of a triangle
        let isLoose = before.scope.functions.isEmpty && before.graphs.count == 1 && !before.spots.contains { ["A", "B", "C"].contains($0.name) }
        let functions = isLoose ? ["y": Scope.Function(parameters: ["x"], body: before.graphs[0])] : before.scope.functions
        guard functions.count == 1 || functions["f"] != nil else { return nil }
        let all = functions.sorted { $0.key == "f" || $1.key != "f" && $0.key < $1.key }.filter { _, f in f.parameters.count == 1 && f.body.variables == [f.parameter] && !f.body.hasUnknownFunction }
        guard !all.isEmpty, all.count == 1 || all[0].key == "f" else { return nil }
        let text = ["\\left", "\\right", "\\middle"].reduce(latex.replacingOccurrences(of: "\\ ", with: "")) { $0.replacingOccurrences(of: $1, with: "") }.replacingOccurrences(of: "\\mid", with: "|").filter { $0 != " " }.replacingOccurrences(of: "\\,", with: "").replacingOccurrences(of: "\\quad", with: "")
            .replacingOccurrences(of: #"\((-?[0-9.]+)/(-?[0-9.]+)\)$"#, with: "($1|$2)", options: .regularExpression)
        // With one graph only, N and S_y can belong to no other.
        let zeros = isLoose || functions.count == 1 && before.slopes.curves["y"] == nil && before.scope.values["y"] == nil ? "N|NS|Sy|S_y|S_\\{y\\}|Sx|S_x|S_\\{x\\}|S_\\{x_?\\{?[0-9]\\}?\\}|" : ""
        let names = zeros + (isLoose ? "[A-Z]|" : "") + "vertex|turning|HP|TP|WP|SP|HOP|TIP|WEP|H|T|W|S|Max|Min|max|min|[Mm]aximum|[Mm]inimum|Hochpunkt|Tiefpunkt|Wendepunkt|[Ii]nflection|[Ii]nflectionpoint"
        guard let match = text.range(of: #"^(\\(text|mathrm|operatorname)\{)?("# + names + #")(at|:|=)?\}?(_\{?[0-9]\}?)?(at|:|=)?\([^|;,()]+[|;,][^|;,()]+\)$"#, options: .regularExpression), let open = text[match].lastIndex(of: "(") else { return nil }
        // H(1, 5) may be a value of a function.
        if text.first!.isUppercase, text.dropFirst().first.map({ !$0.isLetter }) == true, !text[open...].contains("|"), !text[open...].contains(";") { return nil }
        let label = text[..<open].replacingOccurrences(of: "\\text{", with: "").replacingOccurrences(of: "\\mathrm{", with: "").replacingOccurrences(of: "\\operatorname{", with: "").lowercased()
        // S_{x}, S_{x_{1}}
        let isOnAxis = label.hasPrefix("s") && label.contains("x")
        let parts = text[text.index(after: open)...].dropLast().split(whereSeparator: { "|;,".contains($0) }).compactMap { part -> Double? in
            var seen: Reading = []
            guard let e = Lexer.tokens(String(part)).flatMap({ try? ExpressionParser.parse($0, seen: &seen) }), e.variables.isEmpty, !e.hasPlusMinus, !e.isComplex, case let value = e.number(), value.isFinite else { return nil }
            return value
        }
        guard parts.count == 2 else { return nil }
        let (x, y) = (parts[0], parts[1]), shown = Printer.join("", text[text.index(after: open)...].prefix { !"|;,".contains($0) }.description), unit = text.contains(".") ? 0.06 : 1e-6
        // S(1|2) on y = x+1, but not on the circle above
        if isLoose, (before.known + (before.claim?.written.chains ?? [])).contains(where: { chain in
            guard chain.isEquation, chain.exprs.count == 2, chain.variables == ["x", "y"], chain.solvedName != "y" else { return false }
            let gap = (chain.exprs[0] - chain.exprs[1]).number(["x": x, "y": y])
            return !(abs(gap) <= (text.contains(".") ? 0.1 : 1e-6) * max(1, abs(x), abs(y)))
        }) { return nil }
        func height(_ f: Scope.Function, _ x: Double) -> Double { f.body.number([f.parameter: x]) }
        func isOn(_ f: Scope.Function) -> Bool { abs(height(f, x) - y) <= unit * max(1, abs(height(f, x))) }
        func isLevel(_ f: Scope.Function) -> Bool { abs(height(f, x + 1e-3) - height(f, x - 1e-3)) < 2e-6 * max(1, abs(height(f, x))) }
        // P(0|-4) says nothing about what kind of point it is.
        if label.count == 1, !"nstwh".contains(label) { return isLoose && isOn(all[0].value) ? .silent : nil }
        // S(-1|3) where both graphs have the height -3
        if all.count == 2, label.hasPrefix("s"), !label.hasSuffix("y"), !label.hasSuffix("y}"), !text.contains("."), case let heights = all.map({ height($0.value, x) }), heights.allSatisfy(\.isFinite), abs(heights[0] - heights[1]) < 1e-9, abs(heights[0] - y) > 1e-6 {
            return .wrong(Mistake(.coordinates, "Both graphs have the height $\(Difference.text(heights[0]))$ at $\(all[0].value.parameter)=\(shown)$. Check the second number.", weight: 6))
        }
        // S(1|2) for (2|1), where both graphs meet
        if all.count == 2, label == "s", x != y, all.allSatisfy({ abs(height($0.value, y) - x) < 1e-9 && !isOn($0.value) }) {
            return .wrong(Mistake(.coordinates, "The values are swapped: $\(all[0].value.parameter)$ comes first, then the height.", weight: 6))
        }
        // T(2|-1) may belong to the second function.
        guard let (name, f) = all.count == 1 ? all[0] : all.first(where: { isOn($0.value) }) ?? all.first(where: { isLevel($0.value) }) else { return nil }
        // S(2|3) where two graphs meet
        if all.count == 2, label.hasPrefix("s"), isOn(f), !isLevel(f), let other = all.first(where: { !isOn($0.value) }) {
            guard x != 0, y != 0, !text.contains("."), height(other.value, x).isFinite else { return nil }
            return .wrong(Mistake(.coordinates, "The point has to lie on both graphs: put $\(shown)$ into $\(other.key)(\(other.value.parameter))$ as well.", weight: 6))
        }
        // S(2|-1) below y = x^{2}, which has its vertex at 0, tells where the parabola is moved to.
        if label == "s", all.count == 1, !isOn(f), let form = algebra.form(f.body), form.isPolynomial, form.top.terms.count == 1, form.top.leading.key.degree > 1 { return nil }
        func value(_ x: Double) -> Double { height(f, x) }
        let exact = value(x)
        // N(0|2) and S_{y}(-4|0)
        if !isOn(f), x == 0 || y == 0, x != y, abs(value(y) - x) <= unit * max(1, abs(x)) {
            if x == 0, label.hasPrefix("n") || isOnAxis { return .wrong(Mistake(.coordinates, "On the $\(f.parameter)$-axis the height is $0$, so the two numbers changed places.", weight: 6)) }
            if y == 0, label.hasPrefix("s"), !isOnAxis { return .wrong(Mistake(.coordinates, "On the $y$-axis $\(f.parameter)$ is $0$, so the two numbers changed places.", weight: 6)) }
        }
        guard exact.isFinite else { return nil }
        // N(-1|0) for the zeros from above, which were wrong
        if !isOn(f), y == 0, let fault = before.claim?.fault, let old = before.claim?.written, old.chains.contains(where: { $0.exprs.count == 2 && $0.exprs.contains { $0.variables.isEmpty && abs(number($0).magnitude - abs(x)) < 1e-9 } }) { return .correct(follows: fault) }
        // S(2|-2) of y = -3x+4 and another line, on the same page as f
        if !isLoose, let other = before.slopes.curves["y"] ?? before.scope.values["y"], other.variables == [f.parameter], case let there = other.number([f.parameter: x]), abs(there - y) <= unit * max(1, abs(there)) { return nil }
        // The height of a point may be rounded, and so may be the place that it was worked out for.
        guard abs(exact - y) <= unit * max(1, abs(exact)) else {
            guard abs(exact - y) > 2 * unit * max(1, abs(exact)) else { return nil }
            if x != 0, abs(value(-x) - y) <= unit * max(1, abs(y)) {
                return .wrong(Mistake(.coordinates, "Check the sign of the first number: the graph has the height $\(Difference.text(y))$ at $\(f.parameter)=\(Difference.text(-x))$, not at $\(f.parameter)=\(Difference.text(x))$.", weight: 6))
            }
            return .wrong(Mistake(.coordinates, "The second number is the height of the graph: put $\(shown)$ into $\(isLoose ? "y=" + f.body.latex : "\(name)(\(f.parameter))")$ again.", weight: 6))
        }
        let digits = text.dropLast().split(whereSeparator: { "|;,".contains($0) }).map { $0.split(separator: ".").dropFirst().first?.prefix { $0.isNumber }.count ?? 0 }
        guard digits[0] == 0, digits[1] == 0 || abs(exact - y) <= 0.501 * pow(10, -Double(digits[1])) else { return nil }
        if label.hasSuffix("y") || label.hasSuffix("y}"), x != 0 { return .wrong(Mistake(.coordinates, "On the $y$-axis $\(f.parameter)$ is $0$. This point lies on the graph, but not on that axis.", weight: 6)) }
        if isOnAxis, y != 0 { return .wrong(Mistake(.coordinates, "On the $\(f.parameter)$-axis the height is $0$. This point lies on the graph, but not on that axis.", weight: 6)) }
        if label.hasPrefix("n") || label.hasPrefix("s") { return .correct() }
        let h = 1e-3 * max(1, abs(x)), slope = (value(x + h) - value(x - h)) / (2 * h), bend = (value(x + h) + value(x - h) - 2 * exact) / (h * h)
        guard slope.isFinite, bend.isFinite else { return nil }
        if label == "turning" {
            return abs(slope) < 1e-3 * max(1, abs(exact)) ? .correct() : .wrong(Mistake(.derivative, "At $\(f.parameter)=\(shown)$ the graph is not level: check $\(name)^{\\prime}(\(shown))$.", weight: 6))
        }
        if label == "vertex" {
            // The vertex of a parabola, for which the graph bends the same everywhere
            let next = (value(x + 1 + h) + value(x + 1 - h) - 2 * value(x + 1)) / (h * h)
            guard abs(bend) > 1e-2, abs(next - bend) < 1e-3 * abs(bend) else { return nil }
            return abs(slope) < 1e-3 * max(1, abs(bend)) ? .correct() : .wrong(Mistake(.coordinates, "This point lies on the graph, but it is not the vertex: the graph does not turn at $\(f.parameter)=\(shown)$.", weight: 6))
        }
        let scale = max(1, abs(exact)), isTop = label.hasPrefix("h") || label.hasPrefix("max"), isLow = label.hasPrefix("t") || label.hasPrefix("min")
        if isTop || isLow {
            // The end of an interval may be the highest point without a slope of 0.
            guard abs(slope) < 1e-3 * scale else { return label.hasPrefix("m") ? nil : .wrong(Mistake(.derivative, "At $\(f.parameter)=\(shown)$ the graph is not level: check $\(name)^{\\prime}(\(shown))$.", weight: 6)) }
            if abs(bend) > 1e-2 * scale, bend > 0 ? isTop : isLow {
                return .wrong(Mistake(.derivative, "Check the kind of point: with $\(name)^{\\prime\\prime}(\(shown))\(bend > 0 ? ">" : "<")0$ it is a \(bend > 0 ? "lowest" : "highest") point.", weight: 6))
            }
        } else if label.hasPrefix("w") || label.hasPrefix("i"), abs(bend) > 1e-2 * scale {
            return .wrong(Mistake(.derivative, "At a point of inflection the second derivative is $0$: check $\(name)^{\\prime\\prime}(\(shown))$.", weight: 6))
        }
        return .correct()
    }

    /// `x = -1 \text{ (a length cannot be negative)}` where $-1$ has never been a solution
    func neverFound(_ step: Step, _ before: Derivation) -> Finding? {
        guard step.refused.count == 1, let chain = step.refused[0].chain, let name = chain.solvedName, chain.exprs.count == 2, before.scope.functions.isEmpty else { return nil }
        let value = number(chain.exprs[1]), above = before.trail.claims.map(\.written)
        guard value.isFinite, !above.contains(where: { $0.contains { $0.hasUnknownFunction } }) else { return nil }
        // x_{2} = -4 is about x.
        let base = String(name.prefix { $0 != "_" }), x = above.contains(where: { $0.variables.contains(name) }) ? name : base
        let equations = above.flatMap(\.chains).filter { $0.isEquation && $0.exprs.count == 2 && $0.variables == [x] }
        guard let first = equations.first(where: { $0.solvedName == nil }) else { return nil }
        for one in equations {
            let (p, q) = (one.exprs[0].number([x: value]), one.exprs[1].number([x: value]))
            // \sqrt{2x+3} has no value for x = -2, but another line may say more.
            if !p.isFinite || !q.isFinite, one != equations.last(where: { $0.solvedName == nil }) { continue }
            guard p.isFinite, q.isFinite, abs(p - q) > 0.03 * max(abs(p), abs(q), 0.1) else { return nil }
            // x = 4 comes from squaring \sqrt{x} = -2.
            if one.solvedName == nil, abs(p + q) < 1e-6 * max(1, abs(p)) { return nil }
        }
        return .wrong(Mistake(.differentSolution, "$\(chain.latex)$ does not fit $\(first.latex)$ in the first place. Check this solution.", weight: 6))
    }

    /// `S(3|2)` or `L = \{(3|2)\}` below `x = 3` and `y = 1`
    func solutionPoint(_ latex: String, _ before: Derivation) -> Finding? {
        guard latex.count < 60, latex.contains("("), let x = before.found["x"], let y = before.found["y"], before.scope.functions.isEmpty, before.known.count + before.trail.claims.count > 1 else { return nil }
        let text = ["\\left", "\\right"].reduce(latex) { $0.replacingOccurrences(of: $1, with: "") }.replacingOccurrences(of: "\\mid", with: "|").filter { $0 != " " }
        guard text.range(of: #"^((L|\\mathbb\{L\}|\\mathcal\{L\})=)?(\\\{)?[A-Z]?\(-?[0-9.]+[|;,]-?[0-9.]+\)(\\\})?$"#, options: .regularExpression) != nil, let open = text.firstIndex(of: "("), let close = text.lastIndex(of: ")") else { return nil }
        let values = text[text.index(after: open)..<close].split(whereSeparator: { "|;,".contains($0) }).compactMap { Double($0) }, own = [number(x), number(y)]
        guard values.count == 2, own.allSatisfy(\.isFinite) else { return nil }
        let fits = zip(values, own).map { abs($0 - $1) < 0.006 * max(1, abs($1)) }
        if fits == [true, true] { return .correct() }
        // Q(2|0) below P(2|3) is another point, not the solution once more.
        if before.spots.contains(where: { $0.place.count == 2 && abs(number($0.place[0]) - own[0]) < 1e-9 && abs(number($0.place[1]) - own[1]) < 1e-9 }) { return nil }
        if abs(values[0] - own[1]) < 1e-9, abs(values[1] - own[0]) < 1e-9 { return .wrong(Mistake(.coordinates, "The $x$ goes first: $(\(x.latex)|\(y.latex))$.", weight: 6)) }
        guard fits.contains(true) else { return nil }
        return .wrong(Mistake(.coordinates, fits[0] ? "Above you found $y=\(y.latex)$." : "Above you found $x=\(x.latex)$.", weight: 6))
    }
}
