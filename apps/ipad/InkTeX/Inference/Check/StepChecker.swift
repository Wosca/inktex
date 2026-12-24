import Foundation

/// What the checker says about one line. `hint` is a sentence with maths between dollar signs.
struct CheckMark: Equatable, Sendable {
    enum Level: String, Sendable {
        case correct, wrong
        /// Not wrong, but something is missing, such as a second solution.
        case incomplete
    }

    var level: Level
    var hint: String?
}

/// Checks working line by line. It compares values at many points and exact polynomials, so any correct step passes
/// however it is written, and it stays silent about everything it cannot decide.
struct StepChecker {
    /// The function definitions seen so far.
    private var scope = MathExpression.Scope()

    // MARK: Lines

    /// - Parameter lines: The lines of one piece of working from top to bottom; `nil` for one that was not understood.
    /// - Returns: A mark for each line, or `nil` where there is nothing to say.
    mutating func check(_ lines: [MathLine?]) -> [CheckMark?] {
        var marks: [CheckMark?] = []
        var previous: [MathStatement]?
        // The line above and the first solution of an answer that may go on below, as in `x=2` over `x=-2`.
        var open: (line: Int, before: [MathStatement], found: [MathStatement])?
        for (i, line) in lines.enumerated() {
            guard let line else {
                marks.append(nil)
                previous = nil
                continue
            }
            var found: [CheckMark] = []
            for step in line.steps {
                let inside = step.compactMap { checkInside($0) }
                found += inside
                if let answer = open, step.allSatisfy(isSolved), let mark = compare(answer.before, answer.found + step), mark.level != .wrong {
                    marks[answer.line] = CheckMark(level: .correct)
                    found.append(mark)
                    open = mark.level == .correct ? nil : (i, answer.before, answer.found + step)
                } else if let previous, let mark = compare(previous, step) {
                    found.append(mark)
                    open = mark.level == .incomplete && step.allSatisfy(isSolved) ? (i, previous, step) : nil
                } else if inside.isEmpty, step.count == 1, !leadsOn(step, lines, after: i), let mark = checkIdentity(step[0]) {
                    found.append(mark)
                }
                define(step)
                previous = continued(step, from: previous)
            }
            marks.append(found.first { $0.level == .wrong } ?? found.first { $0.level == .incomplete } ?? found.first)
        }
        return marks
    }

    /// `= b` under `a = ...` goes on as `a = b`.
    private func continued(_ step: [MathStatement], from previous: [MathStatement]?) -> [MathStatement] {
        guard step.count == 1, step[0].left == nil, let right = step[0].right, let last = previous?.first else { return step }
        if last.sides.count > 1, let left = last.left { return [MathStatement(sides: [left, right], relations: [.equal])] }
        return [MathStatement(sides: [right], relations: [])]
    }

    private mutating func define(_ step: [MathStatement]) {
        guard step.count == 1, step[0].relations.allSatisfy({ $0 == .equal }), let left = step[0].left, step[0].sides.count > 1,
              let right = step[0].sides[1] else { return }
        switch left.expression {
        case .apply(let name, 0, .variable(let parameter)): scope.functions[name] = .init(parameter: parameter, body: right.expression)
        case .variable("y") where right.expression.variables == ["x"]:
            scope.functions["y"] = .init(parameter: "x", body: right.expression)
        default: break
        }
    }

    /// The next line works on with this one, so it is an equation to solve and not a claim.
    private func leadsOn(_ step: [MathStatement], _ lines: [MathLine?], after i: Int) -> Bool {
        guard i + 1 < lines.count, let next = lines[i + 1]?.steps.first else { return false }
        return compare(step, next)?.level == .correct
    }

    // MARK: Inside a line

    /// Sums of numbers, `a = b = c`, derivatives and integrals: claims that hold or not whatever the line above says.
    private func checkInside(_ statement: MathStatement) -> CheckMark? {
        guard statement.relations.allSatisfy({ $0 == .equal }), statement.sides.count > 1 else { return nil }
        var result: CheckMark?
        for (i, pair) in zip(statement.sides, statement.sides.dropFirst()).enumerated() {
            guard let left = pair.0, let right = pair.1 else { continue }
            let isClaim = i > 0 || left.expression.usesCalculus
                || statement.variables.isEmpty && !statement.expressions.contains { $0.contains { if case .apply = $0 { return true } else { return false } } }
                || isValueOfKnownFunction(left.expression)
            guard isClaim else { continue }
            let integral = checkIntegral(left, right)
            guard let mark = integral ?? checkSame(left, right) else { continue }
            if mark.level != .correct {
                // `b = -c = \sin\alpha` gives a name to something. Only the same letters on both sides can be wrong.
                if integral == nil, !left.expression.variables.isEmpty, !isDefined(left.expression),
                   left.expression.variables != right.expression.variables || right.expression.variables.isEmpty { continue }
                return mark
            }
            result = mark
        }
        return result
    }

    /// Every function in it is defined on this page.
    private func isDefined(_ expression: MathExpression) -> Bool {
        if case .apply(let name, _, _) = expression { return scope.functions[name] != nil }
        return false
    }

    /// `f(2) = 5` for a known `f`.
    private func isValueOfKnownFunction(_ expression: MathExpression) -> Bool {
        if case .apply(let name, _, let argument) = expression { return scope.functions[name] != nil && argument.variables.isEmpty }
        return false
    }

    /// `\int f dx = F`: the slope of `F` has to be `f`.
    private func checkIntegral(_ left: MathStatement.Side, _ right: MathStatement.Side) -> CheckMark? {
        guard case .integral(let body, let name, nil, nil) = left.expression else { return nil }
        guard right.expression.variables.contains(name) else { return nil }
        // Still an integral, for example after taking out a factor.
        if right.expression.contains(where: { if case .integral(_, _, nil, _) = $0 { return true } else { return false } }) { return nil }
        let slope = MathExpression.derivative(right.expression, name)
        guard let comparison = compareValues(slope, body) else { return nil }
        guard comparison.isEqual else {
            guard let is_ = Polynomial(slope)?.latex, let wanted = Polynomial(body)?.latex else {
                return CheckMark(level: .wrong, hint: "Differentiating this does not give the integrand back.")
            }
            return CheckMark(level: .wrong, hint: "Differentiating this gives $\(is_)$, not $\(wanted)$.")
        }
        let hasConstant = right.expression.variables.contains { ["C", "c", "K", "k"].contains($0) }
        return hasConstant ? CheckMark(level: .correct) : CheckMark(level: .incomplete, hint: "Add the constant: $+\\,C$.")
    }

    /// Two sides that are claimed to be the same.
    private func checkSame(_ left: MathStatement.Side, _ right: MathStatement.Side) -> CheckMark? {
        guard let comparison = compareValues(left.expression, right.expression) else { return nil }
        if comparison.isEqual { return CheckMark(level: .correct) }
        // Some write `\log` for the natural logarithm.
        if [left, right].contains(where: { $0.expression.contains { if case .function("log", _) = $0 { return true } else { return false } } }) { return nil }
        return wrongSide(is: right, shouldBe: left.expression, comparison)
    }

    /// A lone `(x+2)^2 = x^2+4`: looks like an expansion, so it should hold for every x.
    private func checkIdentity(_ statement: MathStatement) -> CheckMark? {
        guard statement.isEquation, let left = statement.left, let right = statement.right, !statement.variables.isEmpty,
              !statement.hasPlusMinus, isUnfinished(left.expression) else { return nil }
        guard let comparison = compareValues(left.expression, right.expression) else { return nil }
        if comparison.isEqual { return CheckMark(level: .correct) }
        guard let a = Polynomial(left.expression), let b = Polynomial(right.expression), let difference = a + b.negated,
              a.degree > 0, a.degree == b.degree, difference.degree < a.degree, a.letters == b.letters else { return nil }
        return wrongSide(is: right, shouldBe: left.expression, comparison)
    }

    /// Something is left to expand, cancel or collect.
    private func isUnfinished(_ expression: MathExpression) -> Bool {
        func isSum(_ e: MathExpression) -> Bool { if case .sum = e { return true } else { return false } }
        if expression.contains(where: {
            switch $0 {
            case .product(let all): return all.contains(where: isSum)
            case .power(let base, .number(let n)): return n > 1 && isSum(base)
            case .quotient(let top, let bottom): return isSum(top) && !bottom.variables.isEmpty || isSum(bottom)
            case .derivative, .integral: return true
            default: return false
            }
        }) { return true }
        if case .sum(let terms) = expression, let polynomial = Polynomial(expression) { return terms.count > polynomial.terms.count }
        return false
    }

    // MARK: From line to line

    /// `nil` if the second line does not follow from the first in a way this can judge.
    private func compare(_ before: [MathStatement], _ after: [MathStatement]) -> CheckMark? {
        guard let first = before.first, let next = after.first else { return nil }
        if after.count == 1 {
            // Simplifying: `= b`, or one expression under another.
            if next.sides.count == 1 || next.left == nil {
                guard let last = first.right ?? first.left, let right = next.right ?? next.left, before.count == 1,
                      next.left == nil || first.sides.count == 1 && isUnfinished(last.expression) else { return nil }
                return checkSame(last, right)
            }
        }
        if before.count == 1, after.count == 1, !next.relations.contains(.equal), next.sides.count == 2, first.sides.count == 2 {
            return compareInequalities(first, next)
        }
        let before = before.flatMap(alternatives), after = after.flatMap(alternatives)
        guard before.allSatisfy(\.statement.isEquation), after.allSatisfy(\.statement.isEquation) else { return nil }
        if before.count == 1, after.count == 1, let mark = compareDefinitions(before[0].statement, after[0].statement) { return mark.mark }
        // A solved line is an end. What comes below is a new problem.
        if before.allSatisfy({ isSolved($0.statement) }) { return nil }
        return compareSolutions(before, after)
    }

    private struct Alternative {
        let statement: MathStatement
        let sign: Double
    }

    private func alternatives(_ statement: MathStatement) -> [Alternative] {
        (statement.hasPlusMinus ? [1, -1] : [1]).map { Alternative(statement: statement, sign: $0) }
    }

    private struct Verdict { let mark: CheckMark? }

    /// `y = 2(x+1)` over `y = 2x+2`: the left side stays, so the right side must too. Returns `nil` if this is not such a pair.
    private func compareDefinitions(_ a: MathStatement, _ b: MathStatement) -> Verdict? {
        guard let name = a.left?.expression, name == b.left?.expression, let from = a.right, let to = b.right else { return nil }
        switch name {
        case .variable(let letter): guard !a.right!.expression.variables.contains(letter), !from.expression.variables.isEmpty else { return nil }
        case .apply: break
        default: return nil
        }
        // `y = x^2` over `y = 2x+1`: two different functions.
        guard isUnfinished(from.expression), to.expression.variables.isSubset(of: from.expression.variables) else { return Verdict(mark: nil) }
        return Verdict(mark: checkSame(from, to))
    }

    private func isSolved(_ statement: MathStatement) -> Bool {
        guard case .variable = statement.left?.expression, let right = statement.right else { return false }
        return right.expression.variables.isEmpty
    }

    private func compareSolutions(_ before: [Alternative], _ after: [Alternative]) -> CheckMark? {
        let names = Set(before.flatMap(\.statement.variables))
        guard !names.isEmpty, names == Set(after.flatMap(\.statement.variables)) else { return nil }
        let all = (before + after).map(\.statement)
        guard !all.contains(where: { $0.expressions.contains(where: \.usesCalculus) }) else { return nil }
        let tolerance = all.contains(where: \.usesDecimals) ? 0.01 : 1e-6
        if names.count > 1 { return compareFormulas(before, after, names, tolerance) }

        let name = names.first!
        guard let old = solutions(before, name), let new = solutions(after, name) else { return nil }
        func has(_ list: [Double], _ x: Double) -> Bool { list.contains { abs($0 - x) <= tolerance * max(1, abs(x)) } }
        let missing = old.filter { !has(new, $0) }, extra = new.filter { !has(old, $0) }
        // Finding no solutions may just mean that they are out of reach.
        guard !old.isEmpty else { return nil }
        if missing.isEmpty, extra.isEmpty { return CheckMark(level: .correct) }
        let letter = name.hasPrefix("\\") ? name + " " : name
        if missing.count < old.count, extra.isEmpty {
            let list = missing.map { "$\(letter)=\(Self.text($0))$" }.joined(separator: " and ")
            return CheckMark(level: .incomplete, hint: "\(list) also \(missing.count == 1 ? "works" : "work").")
        }
        if missing.isEmpty {
            let list = extra.map { "$\(letter)=\(Self.text($0))$" }.joined(separator: " and ")
            return CheckMark(level: .incomplete, hint: "\(list) \(extra.count == 1 ? "does" : "do") not solve the line above.")
        }
        return CheckMark(level: .wrong, hint: correction(before, after, old, name))
    }

    /// Several letters: gives all but one a value and compares what the last one comes out as.
    private func compareFormulas(_ before: [Alternative], _ after: [Alternative], _ names: Set<String>, _ tolerance: Double) -> CheckMark? {
        var solved: String?
        if case .variable(let name) = after[0].statement.left?.expression, after[0].statement.right?.expression.variables.contains(name) == false { solved = name }
        let target = solved ?? names.sorted().first { $0 == "x" || $0 == "y" } ?? names.sorted()[0]
        var random = SeededRandom(), same = 0, different = 0
        for _ in 0..<12 where same + different < 6 {
            var trial = self
            for name in names where name != target { trial.scope.values[name] = Double.random(in: 0.6...4.5, using: &random) }
            guard let old = trial.solutions(before, target), let new = trial.solutions(after, target), !old.isEmpty, !new.isEmpty else { continue }
            let shared = new.contains { x in old.contains { abs($0 - x) <= max(tolerance, 1e-5) * max(1, abs(x)) } }
            if shared { same += 1 } else { different += 1 }
        }
        guard same + different >= 4 else { return nil }
        if different == 0 { return CheckMark(level: .correct) }
        guard same == 0 else { return nil }
        return CheckMark(level: .wrong, hint: before.count == 1 && after.count == 1
            ? sideCorrection(before[0].statement, after[0].statement) ?? "This does not follow from the line above."
            : "This does not follow from the line above.")
    }

    private func compareInequalities(_ a: MathStatement, _ b: MathStatement) -> CheckMark? {
        guard !a.relations.contains(.equal), let name = a.variables.first, a.variables == [name], b.variables == [name] else { return nil }
        func holds(_ s: MathStatement, _ x: Double) -> Bool? {
            var scope = scope
            scope.values[name] = x
            let l = s.sides[0]!.expression.value(scope), r = s.sides[1]!.expression.value(scope)
            guard l.isFinite, r.isFinite, abs(l - r) > 1e-6 else { return nil }
            switch s.relations[0] {
            case .less: return l < r
            case .greater: return l > r
            default: return nil
            }
        }
        var same = 0, opposite = 0
        for i in -400...400 {
            let x = Double(i) * 0.253 + 0.0137
            guard let p = holds(a, x), let q = holds(b, x) else { continue }
            if p == q { same += 1 } else { opposite += 1 }
        }
        guard same + opposite > 200 else { return nil }
        if opposite == 0 { return CheckMark(level: .correct) }
        return CheckMark(level: .wrong, hint: same == 0
            ? "Turn the sign around when you multiply or divide by a negative number." : "This does not follow from the line above.")
    }

    // MARK: Solving

    /// All real solutions in one letter, or `nil` if there are too many or the equation always holds.
    private func solutions(_ alternatives: [Alternative], _ name: String) -> [Double]? {
        var found: [Double] = []
        for alternative in alternatives {
            guard let roots = roots(alternative, name) else { return nil }
            for x in roots where !found.contains(where: { abs($0 - x) < 1e-6 * max(1, abs(x)) }) { found.append(x) }
        }
        return found.sorted()
    }

    private func roots(_ alternative: Alternative, _ name: String) -> [Double]? {
        let left = alternative.statement.sides[0]!.expression, right = alternative.statement.sides[1]!.expression
        var scope = scope
        scope.sign = alternative.sign
        if left == .variable(name), !right.variables.contains(name) {
            let x = right.value(scope)
            return x.isFinite ? [x] : nil
        }
        func f(_ x: Double) -> Double {
            scope.values[name] = x
            return left.value(scope) - right.value(scope)
        }
        func size(_ x: Double) -> Double {
            scope.values[name] = x
            return 1 + abs(left.value(scope)) + abs(right.value(scope))
        }
        // Dense near zero and up to about 10,000. The offset keeps the grid off round numbers.
        let xs = (0...3000).map { sinh((Double($0) - 1500.37) / 150) }, ys = xs.map(f)
        var found: [Double] = []
        func add(_ x: Double) {
            // Round answers are what people write; the search is only close.
            let nice = (x * 5040).rounded() / 5040
            let best = abs(nice - x) < 1e-7 * max(1, abs(x)) && abs(f(nice)) <= abs(f(x)) + 1e-12 * size(x) ? nice : x
            guard abs(f(best)) < 1e-7 * size(best), !found.contains(where: { abs($0 - best) < 1e-5 * max(1, abs(best)) }) else { return }
            found.append(best)
        }
        if ys.filter({ $0.isFinite && abs($0) < 1e-9 }).count > 50 { return nil }
        for i in 1..<xs.count {
            guard ys[i].isFinite, ys[i - 1].isFinite else {
                // A solution on the edge of where the equation makes sense, as in \sqrt{x} = 0.
                if ys[i].isFinite || ys[i - 1].isFinite { add(((xs[i] + xs[i - 1]) / 2).rounded()) }
                continue
            }
            if ys[i] == 0 { add(xs[i]) } else if ys[i] * ys[i - 1] < 0 {
                var (a, b) = (xs[i - 1], xs[i])
                let sign = ys[i - 1]
                for _ in 0..<80 {
                    let middle = (a + b) / 2
                    if f(middle) * sign > 0 { a = middle } else { b = middle }
                }
                add((a + b) / 2)
            } else if i > 1, ys[i - 2].isFinite, abs(ys[i - 1]) <= abs(ys[i]), abs(ys[i - 1]) <= abs(ys[i - 2]) {
                // The curve may only touch zero, as in (x-3)^2 = 0.
                var (a, b) = (xs[i - 2], xs[i])
                for _ in 0..<100 {
                    let (p, q) = (a + (b - a) * 0.382, a + (b - a) * 0.618)
                    if abs(f(p)) < abs(f(q)) { b = q } else { a = p }
                }
                add((a + b) / 2)
            }
            if found.count > 8 { return nil }
        }
        return found
    }

    // MARK: Comparing values

    private struct Comparison {
        var isEqual: Bool
        /// A simple value of the only letter where the two differ.
        var example: (name: String, x: Double, left: Double, right: Double)?
    }

    /// `nil` if the two cannot be compared at enough points, or agree only on part of them.
    private func compareValues(_ a: MathExpression, _ b: MathExpression) -> Comparison? {
        let names = a.variables.union(b.variables).sorted()
        let tolerance = a.usesDecimals || b.usesDecimals ? 0.006 : a.usesCalculus || b.usesCalculus ? 1e-5 : 1e-9
        var scope = scope
        func differ(_ sign: Double) -> Bool? {
            scope.sign = sign
            let x = a.value(scope), y = b.value(scope)
            guard x.isFinite, y.isFinite else { return nil }
            return abs(x - y) > tolerance * max(1, abs(x), abs(y))
        }
        let hasSign = [a, b].contains { $0.contains { $0 == .plusMinus } }
        if names.isEmpty {
            guard !hasSign, let result = differ(1) else { return nil }
            return Comparison(isEqual: !result)
        }
        var random = SeededRandom(), equal = 0, different = 0
        for i in 0..<60 where equal + different < 24 {
            // Half of the points are positive only, for roots and logarithms.
            for name in names { scope.values[name] = Double.random(in: i % 2 == 0 ? 0.2...4 : -4...4, using: &random) }
            guard let result = differ(hasSign && i % 4 > 1 ? -1 : 1) else { continue }
            if result { different += 1 } else { equal += 1 }
        }
        guard equal + different >= 8 else { return nil }
        if different == 0 { return Comparison(isEqual: true) }
        // For example \sqrt{x^2} = x, which holds for half of all numbers.
        guard equal == 0 else { return nil }
        var result = Comparison(isEqual: false)
        if names.count == 1 {
            for x in [1.0, 2, 3, 0, -1, 4] {
                scope.values[names[0]] = x
                if differ(1) == true {
                    result.example = (names[0], x, a.value(scope), b.value(scope))
                    break
                }
            }
        }
        return result
    }

    // MARK: Hints

    private func wrongSide(is side: MathStatement.Side, shouldBe correct: MathExpression, _ comparison: Comparison) -> CheckMark {
        if side.expression.variables.isEmpty, correct.variables.isEmpty {
            return CheckMark(level: .wrong, hint: "This should be $\(Self.text(correct.value(scope)))$.")
        }
        if let wanted = expanded(correct) {
            return CheckMark(level: .wrong, hint: Self.difference(Polynomial(side.expression), wanted) + "This should be $\(wanted.latex)$.")
        }
        if let example = comparison.example {
            let at = "$\(example.name)=\(Self.text(example.x))$"
            return CheckMark(level: .wrong, hint: "These differ: at \(at) this should be $\(Self.text(example.left))$, not $\(Self.text(example.right))$.")
        }
        return CheckMark(level: .wrong, hint: "This is not equal to what came before.")
    }

    /// The simplified polynomial, looking up `f'(x)` first.
    private func expanded(_ expression: MathExpression) -> Polynomial? {
        if case .apply(let name, let primes, .variable(let at)) = expression, let known = scope.functions[name], known.parameter == at {
            return (0..<primes).reduce(Polynomial(known.body)) { result, _ in result?.derivative(by: at) }
        }
        return Polynomial(expression)
    }

    /// Names the slip if there is just one: a missing term, a wrong sign or a wrong number.
    static func difference(_ written: Polynomial?, _ wanted: Polynomial) -> String {
        guard let written else { return "" }
        let keys = Set(written.terms.keys).union(wanted.terms.keys).filter { written.terms[$0] != wanted.terms[$0] }
        guard keys.count == 1, let key = keys.first else { return "" }
        let term = { (value: Fraction) in Polynomial.latex(key, value) }
        switch (written.terms[key], wanted.terms[key]) {
        case (nil, let right?): return "The term $\(term(right))$ is missing. "
        case (let wrong?, nil): return "$\(term(wrong))$ does not belong here. "
        case (let wrong?, let right?) where wrong == -right: return "Check the sign of $\(term(right.magnitude))$. "
        case (let wrong?, let right?): return "$\(term(wrong))$ should be $\(term(right))$. "
        default: return ""
        }
    }

    private func correction(_ before: [Alternative], _ after: [Alternative], _ solutions: [Double], _ name: String) -> String {
        let letter = name.hasPrefix("\\") ? name + " " : name
        if after.count == 1, before.count == 1 {
            let a = before[0].statement, b = after[0].statement
            if let text = sideCorrection(a, b) { return text }
            // `2x = 17` where only the number is wrong.
            if let left = b.left, let right = b.right, right.expression.variables.isEmpty, solutions.count == 1 {
                var scope = scope
                scope.values[name] = solutions[0]
                let wanted = left.expression.value(scope)
                if wanted.isFinite, left.expression != .variable(name) || solutions.count == 1 {
                    var reason = ""
                    if let old = a.right?.expression, old.variables.isEmpty, left.expression != .variable(name) {
                        let moved = old.value(scope) - wanted
                        if moved != 0, abs(right.expression.value(scope) - old.value(scope) - moved) < 1e-9 {
                            reason = "The sign changes when $\(Self.text(abs(moved)))$ moves to the other side. "
                        }
                    }
                    return reason + "This should be $\(left.latex)=\(Self.text(wanted))$."
                }
            }
        }
        if (1...3).contains(solutions.count) {
            let list = solutions.map { "$\(letter)=\(Self.text($0))$" }.joined(separator: " or ")
            return "The line above gives \(list)."
        }
        return "This does not follow from the line above."
    }

    /// One side is still the same as above, so the slip is in the other one.
    private func sideCorrection(_ a: MathStatement, _ b: MathStatement) -> String? {
        guard let oldLeft = a.left, let oldRight = a.right, let left = b.left, let right = b.right else { return nil }
        for (kept, keptBefore, changed, changedBefore) in [(right, oldRight, left, oldLeft), (left, oldLeft, right, oldRight)] {
            guard compareValues(kept.expression, keptBefore.expression)?.isEqual == true, let wanted = Polynomial(changedBefore.expression) else { continue }
            let sides = changed.latex == left.latex ? "\(wanted.latex)=\(right.latex)" : "\(left.latex)=\(wanted.latex)"
            return Self.difference(Polynomial(changed.expression), wanted) + "This should be $\(sides)$."
        }
        return nil
    }

    /// A number as people write it: whole, a fraction, a square root, or three decimals.
    static func text(_ value: Double) -> String {
        if let fraction = Fraction(near: value, largestDivisor: 60) { return fraction.latex }
        if let square = Fraction(near: value * value, largestDivisor: 1), square.top < 1000 {
            return (value < 0 ? "-" : "") + "\\sqrt{\(square.top)}"
        }
        return String(format: "%.3f", value).replacingOccurrences(of: #"0+$"#, with: "", options: .regularExpression)
    }
}

/// The same numbers on every run, so a verdict never flickers.
struct SeededRandom: RandomNumberGenerator {
    private var state: UInt64 = 0x1234_5678_9abc_def1

    mutating func next() -> UInt64 {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        var x = state
        x = (x ^ (x >> 30)) &* 0xbf58_476d_1ce4_e5b9
        x = (x ^ (x >> 27)) &* 0x94d0_49bb_1331_11eb
        return x ^ (x >> 31)
    }
}
