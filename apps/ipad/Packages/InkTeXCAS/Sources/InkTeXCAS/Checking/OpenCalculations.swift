import Foundation

/// What stands below a calculation with plain numbers that has no result yet, such as `3(4+5) =`.
extension Judge {
    /// `3(4+5) =` and `12+5 = 17` below it: right on its own, but it was meant to go on, and one of the usual slips led to it. Then the line reads `= 12+5 = 17`.
    func continued(_ chain: Chain, _ step: Step) -> Chain? {
        guard state.claim == nil, !step.isDerived, !state.isInterrupted, chain.sides.count > 1, chain.relations.allSatisfy(\.claimsEquality), let old = state.expression, old.line == line - 1, old.fault == nil, state.page.isOpen || state.task?.start == old.written, let new = chain.left?.expr,
              isWork(old.written), isWork(new) || isFraction(new), !isPart(new, of: old.written), chain.exprs.dropFirst().allSatisfy({ identity.compare(new, $0, explains: false, isApproximate: true).isEqual }) else { return nil }
        guard case .different(let diagnosis?) = measure(old.written, new), diagnosis.isExplained, !isSimilar(old.written, new) else { return nil }
        return diagnosis.mistake.isAboutRule || isFurther(old.written, new) ? Chain([nil] + chain.sides, [.equal] + chain.relations) : nil
    }

    /// Whether the expression that stands below `old` is the next one of a list and not a step, although a slip would explain it.
    /// - Parameter isOpen: It ends with an equals sign as well: `3(4+5) =` and `3\cdot 4+5 =` are often posed together.
    func isNextInList(_ old: Expr, _ new: Expr, _ mistake: Mistake, isOpen: Bool) -> Bool {
        isWork(old) && isWork(new) && (isPart(new, of: old) || isSimilar(old, new) || isOpen && Self.numbers(old) == Self.numbers(new) || !mistake.isAboutRule && isMixed(old, new))
    }

    /// `2^{3}\cdot 2^{3}` below `2^{3}\cdot 2^{2} =`
    func isSameKindOfTask(_ old: Expr, _ new: Expr) -> Bool { isWork(old) && isWork(new) && isSimilar(old, new) }

    /// Something with numbers that is still to be worked out
    private func isWork(_ e: Expr) -> Bool { e.variables.isEmpty && e.steps > 0 && !Self.isNumber(e) && !e.usesCalculus && !e.hasOpenPart && !e.hasMatrix && !e.isComplex }

    /// `-5`, `\frac{3}{4}` and `2\frac{1}{2}`, but not `\frac{12}{4}`
    private static func isNumber(_ e: Expr) -> Bool {
        switch e.unsigned.1 {
        case .number, .decimal, .list(.mixed, _): return true
        case .quotient(.number(let a), .number(let b)): return a.divided(by: b)?.isInteger == false
        default: return false
        }
    }

    private func isFraction(_ e: Expr) -> Bool { if case .quotient(.number, .number) = e { return true } else { return false } }

    /// `4\cdot 25` next to `4\cdot 25-3\cdot 10`, and `3+6` next to `18:(3+6)`: only a part is worked out.
    private func isPart(_ new: Expr, of old: Expr) -> Bool {
        guard Set(Self.numbers(new)).isSubset(of: Self.numbers(old)), let value = algebra.form(new)?.constant else { return false }
        var isFound = false
        func compare(_ e: Expr) { if !isFound, algebra.form(e)?.constant == value { isFound = true } }
        old.visit { part in
            if part != old, part.steps > 0 { compare(part) }
            // 2+3 in 2+3+4
            switch part {
            case .sum(let all) where all.count > 2 && all.count < 7: for i in all.indices { for j in all.indices.dropFirst(i + 1) { compare(.sum([all[i], all[j]])) } }
            case .product(let all) where all.count > 2 && all.count < 7: for i in all.indices { for j in all.indices.dropFirst(i + 1) { compare(.product([all[i], all[j]])) } }
            default: break
            }
        }
        return isFound
    }

    /// `13+6` below `12+5`, `\sqrt{25}` below `\sqrt{16}` and `\cos 30^{\circ}` below `\sin 30^{\circ}`: the same task with other numbers.
    private func isSimilar(_ old: Expr, _ new: Expr) -> Bool { Self.outline(old) == Self.outline(new) && !hasCommonDenominator(new, from: old) }

    /// `\frac{3}{6}+\frac{3}{6}` below `\frac{1}{2}+\frac{1}{3}`: other numbers, but the same fractions were meant.
    func hasCommonDenominator(_ new: Expr, from old: Expr) -> Bool {
        let (p, q) = (Self.fractions(old), Self.fractions(new))
        if q.contains(where: { b in p.contains { $0.whole != b.whole && $0.whole.divided(by: b.whole) == $0.part.divided(by: b.part) } }) { return true }
        guard let common = q.first?.whole, q.count > 1, q.allSatisfy({ $0.whole == common }), Set(p.map(\.whole)).count > 1 else { return false }
        return p.allSatisfy { common.divided(by: $0.whole)?.isInteger == true }
    }

    /// `3+4` below `3\cdot 4`: the same numbers, and no less to do.
    private func isMixed(_ old: Expr, _ new: Expr) -> Bool { new.steps >= old.steps && Self.numbers(old) == Self.numbers(new) }

    /// `100-13` below `4\cdot 25-3\cdot 10`: something is worked out already, and less is left to do.
    private func isFurther(_ old: Expr, _ new: Expr) -> Bool {
        guard new.steps < old.steps else { return false }
        var values: Set<Rational> = [], isFound = false
        old.visit { if $0 != old, $0.steps > 0, $0.rational == nil, let value = algebra.form($0)?.constant { values.insert(value.magnitude) } }
        new.visit { if let value = $0.rational?.magnitude, values.contains(value) { isFound = true } }
        return isFound
    }

    private static func numbers(_ e: Expr) -> [Rational] {
        var all: [Rational] = []
        e.visit { if $0.children.isEmpty, let value = $0.rational { all.append(value.magnitude) } }
        return all.sorted { $0.double < $1.double }
    }

    private static func fractions(_ e: Expr) -> [(part: Rational, whole: Rational)] {
        var all: [(Rational, Rational)] = []
        e.visit { if case .quotient(.number(let a), .number(let b)) = $0, !a.isZero, !b.isZero { all.append((a, b)) } }
        return all
    }

    /// Without the numbers, the signs and the names of angle functions
    private static func outline(_ e: Expr) -> String {
        if e.children.isEmpty || isNumber(e) { return "1" }
        switch e {
        case .negative(let a): return outline(a)
        case .sum(let all): return "(" + all.map(outline).joined(separator: "+") + ")"
        case .product(let all): return all.map(outline).joined(separator: "*")
        case .quotient(let a, let b): return "{\(outline(a))/\(outline(b))}"
        case .power(let a, let n): return "[\(outline(a))^\(outline(n))]"
        case .function(let name, let all): return ([.sin, .cos, .tan].contains(name) ? "sin" : "\(name)") + "(" + outline(all) + ")"
        default: return "\(e)".prefix { $0.isLetter } + "(" + e.children.map(outline).joined(separator: ",") + ")"
        }
    }
}

extension Derivation {
    /// The line only holds a calculation that starts something new.
    func isNewCalculation(at line: Int) -> Bool {
        guard let task, let expression, expression.line == line, task.steps == 0 else { return false }
        return task.start == expression.written && task.start.variables.isEmpty && task.start.rational == nil
    }
}

extension Mistake {
    /// A slip with a rule. That two values differ says little when they need not belong together.
    var isAboutRule: Bool { weight >= 3 && ![.arithmetic, .notEqual, .coefficient, .wrongSign, .trigValue, .missingTerm, .extraTerm, .factoring, .rounding].contains(kind) }
}
