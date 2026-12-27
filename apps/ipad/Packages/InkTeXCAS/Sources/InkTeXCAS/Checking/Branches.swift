import Foundation

/// Two solutions in one line, such as `x = 2\pm\sqrt{3}`, that are rewritten or taken apart.
extension Judge {
    /// Stands for the sign, so that both branches are compared at once.
    private static let sign = "\\varsigma"
    private static let imaginary = "\\varkappa"

    /// With letters for `\pm` and for the imaginary unit: `\frac{-2\pm\sqrt{-16}}{2}` is `\frac{-2+si\sqrt{16}}{2}`.
    func spelled(_ e: Expr, isReal: Bool = false) -> Expr {
        e.map { node in
            switch node {
            case .plusMinus: return .variable(Self.sign)
            case .constant(.i) where !isReal: return .variable(Self.imaginary)
            case .root(let a, .number(2)) where a.variables.isEmpty && number(a) < 0: return isReal ? .sqrt(tidy(a.negated)) : .product([.variable(Self.imaginary), .sqrt(tidy(a.negated))])
            default: return node
            }
        }
    }

    /// Puts `\pm` and `i` back, in front of the product in which they stand.
    func restored(_ e: Expr) -> Expr {
        e.map { node in
            switch node {
            case .variable(Self.sign): return .plusMinus
            case .variable(Self.imaginary): return .constant(.i)
            // \frac{\pm 5}{4}
            case .quotient(.product(let all), let below) where all.first == .plusMinus: return .product([.plusMinus, .quotient(.times(Array(all.dropFirst())), below)])
            case .product(let all) where all.contains(.plusMinus): return .product([.plusMinus] + all.filter { $0 != .plusMinus })
            case .sum(let all) where all.contains(where: \.hasPlusMinus): return .sum(all.filter { !$0.hasPlusMinus } + all.filter(\.hasPlusMinus))
            default: return node
            }
        }
    }

    func restored(_ text: String) -> String {
        var text = text.replacingOccurrences(of: Self.imaginary, with: "i")
        while let range = text.range(of: Self.sign) {
            var start = range.lowerBound
            while let before = Self.factor(before: start, in: text) { start = before }
            let digits = text[start..<range.lowerBound]
            var isNegative = false
            if start > text.startIndex, case let before = text.index(before: start), text[before] == "+" || text[before] == "-" {
                isNegative = text[before] == "-"
                start = before
            }
            // \pm 4i, not \pm\cdot 4i
            let end = digits.isEmpty && text[range.upperBound...].hasPrefix("\\cdot ") ? text.index(range.upperBound, offsetBy: 6) : range.upperBound
            text.replaceSubrange(start..<end, with: (isNegative ? "\\mp" : "\\pm") + (digits.isEmpty ? "" : " " + digits))
        }
        return text
    }

    /// Where the number, root or fraction starts that ends at `end`: `\frac{7}{2}`
    private static func factor(before end: String.Index, in text: String) -> String.Index? {
        var start = end, depth = 0
        while start > text.startIndex, case let before = text.index(before: start), text[before].isNumber || text[before] == "}" || depth > 0 {
            depth += text[before] == "}" ? 1 : text[before] == "{" ? -1 : 0
            start = before
        }
        guard start < end else { return nil }
        let name = ["\\frac", "\\sqrt"].first { text[..<start].hasSuffix($0) }
        return name.map { text.index(start, offsetBy: -$0.count) } ?? (text[start] == "{" ? nil : start)
    }

    /// Why `x = 2\pm\sqrt{12}` does not follow from `x = \frac{4\pm\sqrt{12}}{2}`.
    func branchSlip(_ old: Chain, _ new: Claim) -> EquationDiagnosis.Found? {
        guard let x = old.solvedName, let p = old.right?.expr, case .values(x, let values) = target(new).asValues, !values.isEmpty, p.variables.isEmpty, values.variables.isEmpty else { return nil }
        if values.count == 1, p.hasPlusMinus, values[0].hasPlusMinus {
            // x = \pm 4 for x = 1\pm 3
            let (old, new) = (p.branches.map(number), values[0].branches.map(number))
            if abs(new[0] + new[1]) < 1e-9, abs(old[0] + old[1]) > 1e-9, old.contains(where: { v in new.contains { abs($0 - v) < 1e-9 * max(1, abs(v)) } }) {
                return .init(mistake: Mistake(.wrongSign, "Work out plus and minus separately: $\(p.withSign(1).latex)$ and $\(p.withSign(-1).latex)$.", weight: 8))
            }
            let (a, b) = (spelled(p), spelled(values[0]))
            let right = Chain(.variable(x), .equal, restored(tidy(a)))
            if a.variables.contains(Self.imaginary), !b.variables.contains(Self.imaginary), Compare.values(spelled(p, isReal: true), b).isEqual {
                return .init(mistake: Mistake(.imaginarySquare, "The number under the root is negative, so the root is not a real number. It gets a factor $i$.", weight: 7), right: right)
            }
            guard case .different(let found) = identity.compare(a, b) else { return nil }
            if var mistake = found?.mistake, mistake.weight > 1 {
                mistake = Mistake(mistake.kind, restored(mistake.hint), weight: mistake.weight)
                return .init(mistake: mistake, right: right)
            }
            if case .different(let found?) = identity.compare(p.withSign(1), values[0].withSign(1)), found.mistake.weight >= 3 { return .init(mistake: found.mistake, right: right) }
            let (u, v) = (number(p.withSign(1)), number(values[0].withSign(1)))
            guard u.isFinite, v.isFinite, Difference.text(u) != Difference.text(v) else { return .init(mistake: Mistake(.notEqual, "This is not the same as in the line above.", weight: 1), right: right) }
            return .init(mistake: Mistake(.notEqual, "Work both lines out with the plus sign: the first gives $\(Difference.text(u))$, and this one $\(Difference.text(v))$.", weight: 1), right: right)
        }
        // One value for each sign
        var open = p.branches
        guard open.count == 2 else { return nil }
        var wrong: [Expr] = []
        for value in values.flatMap(\.branches) { if let i = open.firstIndex(where: { Compare.complex($0, value).isEqual }) { open.remove(at: i) } else { wrong.append(value) } }
        guard let value = wrong.first, let branch = open.first(where: { _ in open.count == 1 }) ?? open.min(by: { abs(number($0) - number(value)) < abs(number($1) - number(value)) }) else { return nil }
        if let mistake = undivided(p, wrong, open) { return .init(mistake: mistake) }
        if Compare.values(branch.negated, value).isEqual { return .init(mistake: Mistake(.wrongSign, "Check the sign of \(branch.inline).", weight: 6)) }
        let isPlus = branch == p.withSign(1)
        let hint = "\(isPlus ? "Plus" : "Minus") sign: \(branch.inline) is not \(value.inline)."
        let found = { () -> Mistake? in if case .different(let found?) = identity.compare(branch, value) { return found.mistake.weight >= 3 ? found.mistake : nil } else { return nil } }()
        return .init(mistake: found ?? Mistake(.arithmetic, hint, weight: open.count == 1 ? 3 : 1))
    }

    /// `x = 2` for `x = \frac{5\pm 3}{2}`: the denominator was forgotten, or only belongs to one part.
    private func undivided(_ value: Expr, _ wrong: [Expr], _ open: [Expr]) -> Mistake? {
        guard case .quotient(let top, let bottom) = value, bottom.variables.isEmpty, !bottom.hasPlusMinus, top.terms.count == 2 else { return nil }
        // The other value is right.
        for sign in [1, -1] where open.contains(value.withSign(sign)) {
            let whole = top.withSign(sign), terms = whole.terms
            guard terms.count == 2 else { continue }
            func isSame(_ e: Expr) -> Bool { wrong.contains { Compare.complex(e, $0).isEqual } }
            if isSame(whole) { return Mistake(.partOfSideDivided, "Divide \(whole.inline) by \(bottom.inline) as well.", weight: 7) }
            for (part, other) in [(terms[0], terms[1]), (terms[1], terms[0])] where isSame(.quotient(part, bottom) + other) { return Mistake(.partOfSideDivided, "The denominator \(bottom.inline) belongs to all of \(whole.inline), not only to \(part.unsigned.1.inline).", weight: 7) }
        }
        return nil
    }

    /// `x_{2} = 2` after `x = 1\pm 3` and `x_{1} = 4`, or after an equation of which only one solution was found: the second value is wrong.
    mutating func secondValue(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard let x = single(new), isSolved(new), isSolved(current.written), single(current.written) == x, let value = new.chain?.right?.expr, !value.hasPlusMinus else { return nil }
        guard current.fault == nil else { return secondSlip(new, current, x, value) }
        // The other value may have been given up for a reason.
        guard let parent = state.trail.claims.last(where: { old in isSolved(old.written) && (old.written.chain?.right?.expr.hasPlusMinus == true || old.written.chains.count == 2) }), let i = state.trail.claims.firstIndex(of: parent), state.trail.claims.count - i == 2, let p = parent.written.chain else {
            guard let pending = state.pending.last, !pending.isExtra, !pending.isListed, pending.x == x, pending.line == current.line, pending.values.count == 1, let equation = pending.parent.chain, equation.isEquation, number(value).isFinite, !includes(pending.parent, x, number(value)) else { return nil }
            // The slip has to explain both values.
            let right = solutions(pending.parent, x), pair = current.written.chain.map { Claim.any([.chain($0), new]) }, mistake = pair.flatMap { explain(pending.parent, $0)?.mistake }
            state.pending.removeLast()
            cleared.insert(pending.line)
            fail(new, Strand(written: pending.parent, line: pending.line))
            return .wrong(mistake.flatMap { $0.weight >= 3 ? $0 : nil } ?? Mistake(.differentSolution, reason(Root(value: number(value), expr: value), x, pending.parent)), correction: right)
        }
        guard let first = current.written.chain?.right?.expr, let found = branchSlip(p, .any([.chain(Chain(.variable(x), .equal, first)), new])) else { return nil }
        fail(new, parent)
        return .wrong(found.mistake, correction: solutions(parent.written, x))
    }

    /// `x_{2} = 3` below `x_{1} = -\frac{1}{2}` for `(2x-1)(x+3) = 0`: the first value is wrong already, and this one has a slip of its own.
    private mutating func secondSlip(_ new: Claim, _ current: Strand<Claim>, _ x: String, _ value: Expr) -> Finding? {
        guard let first = current.written.chain?.right?.expr, isPlain(first), number(value).isFinite, abs(number(first) - number(value)) > 0.1 * abs(number(first)),
              let parent = state.trail.claims.last(where: { !isSolved($0.written) && single($0.written) == x })?.written, let equation = parent.chain, equation.isEquation, solver.solve(equation.exprs[0], equation.exprs[1], for: x).roots.count > 1, !includes(parent, x, number(value)) else { return nil }
        let mistake = explain(parent, new)?.mistake
        fail(new, Strand(written: parent, line: line))
        return .wrong(mistake.flatMap { $0.weight >= 3 ? $0 : nil } ?? Mistake(.differentSolution, reason(Root(value: number(value), expr: value), x, parent)), correction: solutions(parent, x))
    }
}
