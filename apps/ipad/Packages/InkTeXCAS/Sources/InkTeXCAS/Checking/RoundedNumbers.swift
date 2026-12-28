import Foundation

/// What was rounded on the page, and what to say about it.
extension Judge {
    /// Numbers that came in by rounding make every later result a little uncertain.
    mutating func remember(_ old: [Expr], _ new: [Expr], _ isApproximate: Bool = false) {
        var fresh = Rounding.newNumbers(old, new)
        if new.count == 1, let value = new[0].unsigned.1.rational, new[0].unsigned.1.children.isEmpty, !old.contains(where: { $0.contains { $0.rational == value } }) { fresh.insert(value) }
        // A determinant has no value among samples, but whole numbers in it give a whole number.
        if old.count == 1, new.count == 1, old[0].hasMatrix, !old[0].hasDecimals, !new[0].hasDecimals, !isApproximate { return }
        guard !fresh.isEmpty, old.count != 1 || new.count != 1 || Compare.values(old[0], new[0]) != .equal else { return }
        remember(fresh)
    }

    /// The same for a line such as `x = 3.33`, `x\approx 3.33` or `0.839 = \frac{h}{15}`.
    mutating func remember(_ new: Claim, after old: Claim) {
        let fresh = Rounding.newNumbers(old.exprs, new.exprs)
        let isSmall = new.chain?.solvedName != nil && new.chain?.right?.expr.unsigned.1.int != nil
        guard !fresh.isEmpty || isSmall, !isExact(new, after: old) else { return }
        remember(fresh)
        if isSmall, let value = new.chain?.right?.expr.unsigned.1.rational { remember([value]) }
    }

    private mutating func remember(_ numbers: Set<Rational>) {
        state.rough.formUnion(numbers)
        algebra.rough = state.rough
    }

    /// `\sin\beta = \frac{5}{7} = 0.714`: the next line may go on with the fraction or with its rounded value.
    mutating func noteRounded(_ chain: Chain) {
        guard let left = chain.sides[0], left.expr.name == nil, !left.expr.variables.isEmpty, let last = chain.right, last.expr.hasDecimals, WrittenNumber(last.expr) != nil, chain.relations.allSatisfy(\.claimsEquality), let current = state.claim, current.line == line, current.written.chain?.left == left else { return }
        state.rounded = Strand(written: .chain(Chain([left, last], [.equal])), line: line)
    }

    /// The line above with its rounded value, if the new line fits that better.
    func rounded(_ current: Strand<Claim>, for new: Claim) -> Strand<Claim> {
        func rank(_ fit: Fit) -> Int {
            switch fit {
            case .same: return 3
            case .positiveBranch: return 2
            case .narrower: return 1
            default: return 0
            }
        }
        guard let short = shortened(current).first, case let first = rank(fit(current.written, new)), first < 3, rank(fit(short.written, new)) > first else { return current }
        return short
    }

    /// The line above with the rounded value at its end, if it has one.
    func shortened(_ current: Strand<Claim>) -> [Strand<Claim>] {
        guard let short = state.rounded, short.line == current.line, current == state.claim else { return [] }
        return [Strand(written: short.written, truth: current.truth, fault: current.fault, line: current.line)]
    }

    /// `3x = 9.99` after `x = \frac{10}{3} = 3.33`: a line may use the rounded values of its letters as well.
    mutating func withRoundedValues(_ chain: Chain, _ judge: (inout Judge) -> Finding) -> Finding {
        let names = state.roundedValues.keys.filter { chain.variables.contains($0) && chain.solvedName != $0 && state.given[$0] != nil }
        guard !names.isEmpty else { return judge(&self) }
        var other = self
        let result = judge(&self)
        guard !result.isAccepted else { return result }
        let exact = other.state.given
        for name in names { other.state.given[name] = other.state.roundedValues[name] }
        let second = judge(&other)
        guard second.isAccepted else { return result }
        for name in names { other.state.given[name] = exact[name] }
        self = other
        return second
    }

    /// Whether the new values solve the line above exactly, so that none of the numbers has been rounded.
    private func isExact(_ new: Claim, after old: Claim) -> Bool {
        if case .any(let all) = new { return all.allSatisfy { isExact($0, after: old) } }
        if case .any(let all) = old { return all.contains { isExact(new, after: $0) } }
        guard let a = old.chain, let b = new.chain, a.sides.count == 2, b.sides.count == 2, let l = a.left?.expr, let r = a.right?.expr, let m = b.left?.expr, let s = b.right?.expr else { return new.exprs.allSatisfy(\.writtenNumbers.isEmpty) }
        let signs = l.hasPlusMinus || r.hasPlusMinus ? [1, -1] : [1]
        if let x = b.solvedName, s.variables.isEmpty {
            func solves(_ value: Expr, _ sign: Int) -> Bool { Compare.values(l.withSign(sign).replacing(x, with: value), r.withSign(sign).replacing(x, with: value)) == .equal }
            return s.hasPlusMinus ? [1, -1].allSatisfy { solves(s.withSign($0), $0) } : signs.contains { solves(s, $0) }
        }
        if Solver.isMultiple(Chain(l, .equal, r), Chain(m, .equal, s)) { return true }
        // x^{2}-15x = 100 after \lg(x(x-15)) = 2
        guard let x = single(new), single(old) == x, a.isEquation, b.isEquation, !m.hasDecimals, !s.hasDecimals, !m.hasPlusMinus, !s.hasPlusMinus, case let found = solver.solve(m, s, for: x), !found.roots.isEmpty, !found.hasMany else { return false }
        return found.roots.allSatisfy { root in signs.contains { Solver.holds(l.withSign($0), r.withSign($0), x, root.value) == true } }
    }

    /// `x = \sqrt{4.08}` and then `x = 2.2`: a calculation with a wrong result. A second solution would not come after a calculation.
    mutating func evaluated(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard !state.hasGap, let a = current.written.chain, let b = new.chain, let x = a.solvedName, x == b.solvedName, let p = a.right?.expr, let q = b.right?.expr, p.variables.isEmpty, q.variables.isEmpty, !p.hasPlusMinus, !q.hasPlusMinus, !q.isCalculation, p.isCalculation || isClose(p, q),
              case .different(let diagnosis?) = identity.compare(p, q, isApproximate: b.relations[0] == .approximately) else { return nil }
        if diagnosis.mistake.isNotation {
            advance(new, current)
            return .incomplete(diagnosis.mistake, correction: diagnosis.right.map { "\(x)=\($0.latex)" })
        }
        fail(new, current)
        return Finding.wrong(diagnosis.mistake, correction: correction(diagnosis, p, q), follows: current.fault).naming(x)
    }

    /// `x_{2} = 1.4142` below `x_{1} = 1.5-\frac{0.25}{3} = 1.4167`: with another number behind the letter it is another value.
    func isNextNumber(_ new: Claim, _ before: Derivation) -> Bool {
        guard let a = before.claim?.written.chain, let b = new.chain, let x = a.solvedName, x == b.solvedName, let old = a.right?.expr, let new = b.right?.expr, old.variables.isEmpty, new.variables.isEmpty else { return false }
        let all = before.trail.values.filter { $0.key.hasPrefix(x + "_{") }, (p, q) = (number(old), number(new)), own = all.filter { number($0.value) == q }.keys
        // The first one may have begun the page, and then only its value is known.
        guard all.count > own.count else { return !own.isEmpty && !own.contains(x + "_{0}") && !own.contains(x + "_{1}") }
        return !own.isEmpty && all.contains { !own.contains($0.key) && abs(number($0.value) - p) <= 1e-3 * max(1, abs(p)) }
    }

    /// `x_{1} = \frac{-3-7}{4}` and `x_{2} = \frac{-3+7}{4}` are the two answers of one formula, so a slip in it stands in both of them.
    mutating func otherSign(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard current.fault != nil, let a = current.written.chain, let b = new.chain, let x = a.solvedName, x == b.solvedName, let p = a.right?.expr, let q = b.right?.expr, p.variables.isEmpty, isOtherSign(p, q) else { return nil }
        advance(new, current)
        return .correct(follows: current.fault)
    }

    private func isOtherSign(_ p: Expr, _ q: Expr) -> Bool {
        var found = false
        p.visit { e in
            guard !found, case .sum(let all) = e else { return }
            for i in all.indices.dropFirst() where !found { found = p.replacing(part: e, with: .sum(all.enumerated().map { $0 == i ? $1.negated : $1 })).neat == q.neat }
        }
        return found
    }

    /// `x = \frac{22}{7}` and then `x = 3.41`: meant as the same value, not as a second solution.
    /// In `p = 0.25` and `p = 2.5\%` the digits say so.
    private func isClose(_ p: Expr, _ q: Expr) -> Bool {
        guard let new = WrittenNumber(q), case let old = self.number(p), old != 0, new.value != 0 else { return false }
        if q.unsigned.1.percentage != nil, case let shift = log10(abs(new.value / old)) { return abs(shift - shift.rounded()) < 1e-9 }
        guard case .quotient = p.unsigned.1 else { return false }
        return new.hasPoint && new.digits > 1 && abs(old - new.value) < 0.2 * abs(new.value)
    }

    /// `2x\approx 0.846` for `2x = \ln 2.33`, if the student went on with a decimal.
    func asDecimal(_ right: Chain?, like new: Claim, after old: Claim) -> String? {
        guard let right, var chain = new.chain else { return nil }
        // x = \frac{40}{9.81}\approx 4.08, where a root is missing
        if chain.sides.count > 2, old.hasDecimals, right.exprs.last?.hasDecimals == false, let last = chain.sides.last { chain = Chain([chain.sides[0], last], [.equal]) }
        guard right.relations.count == 1, chain.relations.count == 1, right.relations[0].claimsEquality, chain.relations[0].claimsEquality, right.exprs.count == 2, chain.exprs.count == 2, right.exprs[0] == chain.exprs[0] else { return nil }
        // x = \pm 4.74 for x^{2} = 20
        let isDouble = [right, chain].allSatisfy { if case .product(let all) = $0.exprs[1] { return all.first == .plusMinus } else { return false } }
        let (value, written) = isDouble ? (right.exprs[1].branch(1), chain.exprs[1].branch(1)) : (right.exprs[1], chain.exprs[1])
        // r^{2}\approx 24.99 instead of r^{2} = \frac{157}{2\pi}, where a whole number stood
        if written.int != nil, value.variables.isEmpty, value.dividesByPi, let shown = Style.rounded(number(value), digits: 4, isStandardForm: false) { return Printer.join(right.exprs[0].latex + Relation.approximately.rawValue + " ", isDouble ? Expr.product([.plusMinus, shown]).latex : shown.latex) }
        guard written.hasDecimals, WrittenNumber(written) != nil, value.variables.isEmpty, algebra.form(value)?.constant == nil,
              let shown = algebra.shown(value, like: written), !shown.isExact else { return nil }
        return Printer.join(right.exprs[0].latex + Relation.approximately.rawValue + " ", isDouble ? Expr.product([.plusMinus, shown.expr]).latex : shown.expr.latex)
    }

    /// Something about the way in which an answer was rounded.
    func remark(_ new: Claim, after old: Claim) -> String? {
        guard let b = new.chain, let x = b.solvedName, let value = b.right?.expr, value.hasDecimals, !value.hasPlusMinus, WrittenNumber(value) != nil, let a = old.chain, a.isEquation, let l = a.left?.expr, let r = a.right?.expr, !r.hasPlusMinus else { return nil }
        if l.name == x, r.variables.isEmpty { return Rounding.remark(r, value, rough: algebra.rough) }
        guard single(old) == x else { return nil }
        let at = number(value)
        guard let root = solver.solve(l, r, for: x).roots.min(by: { abs($0.value - at) < abs($1.value - at) }), root.isExact else { return nil }
        return Rounding.remark(root.expr, value, rough: algebra.rough)
    }
}

extension Judge {
    /// `x \approx 2.7` or `x \approx 2.56` below `x = 2.6458`
    mutating func misrounded(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard let a = current.written.chain, let b = new.chain, a.exprs.count == 2, b.exprs.count == 2, b.relations == [.approximately], a.relations[0].claimsEquality, let x = a.solvedName, b.solvedName == x, let old = a.exprs[1].decimalValue, let number = WrittenNumber(b.exprs[1]) else { return nil }
        // 2.64 is only cut off.
        if abs(number.value) < abs(old), abs(old - number.value) < number.unit { return nil }
        guard case .different(let found?) = identity.compare(a.exprs[1], b.exprs[1], isApproximate: true), found.mistake.kind == .rounding else { return nil }
        fail(new, current)
        return .wrong(found.mistake, correction: found.correction.map { Printer.join(a.exprs[0].latex, $0) }, follows: current.fault)
    }

    /// `p = 75\%` below `p = \frac{3}{40}`: with the same digits it is the same value, not another one that is given.
    mutating func movedPercent(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard let old = current.written.chain?.right?.expr, let share = new.chain?.right?.expr.percentage, WrittenNumber(share) != nil, old.percentage == nil, old.fractionValue != nil else { return nil }
        if case .quotient = old { return evaluated(new, current) }
        // 0.05 and 50\% may both be given.
        return share.latex.filter({ "123456789".contains($0) }).count > 1 ? evaluated(new, current) : nil
    }

    /// `y\approx 109x` below `y = \frac{40700}{373}x`: the number in front is rounded to a whole one.
    func hasRoundedFactor(_ new: Claim, _ old: Claim) -> Bool {
        guard let a = old.chain, let b = new.chain, a.exprs.count == 2, b.exprs.count == 2, a.relations[0].claimsEquality, b.relations[0].claimsEquality, a.exprs[0] == b.exprs[0] else { return false }
        return identity.hasRoundedFactor(a.exprs[1], b.exprs[1])
    }

    /// `n = 15` below `n = 14.2` or `1.05^{n} = 2`: the first whole number that is enough. Only the exercise says whether that is meant.
    mutating func nextWhole(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard let a = current.written.chain, let b = new.chain, b.exprs.count == 2, b.relations[0].claimsEquality, let x = b.solvedName, a.variables == [x], let whole = b.exprs[1].int, whole > 0 else { return nil }
        // k in \int_{0}^{k}x\,dx = 1 counts nothing.
        let isCount = ["n", "N", "k", "m"].contains(x) && state.integration.equation == nil
        func isBelow(_ value: Double) -> Bool { value < Double(whole) - 0.5 && value > Double(whole - 1) + 1e-6 }
        if a.solvedName == x, let last = a.right?.expr {
            guard isBelow(number(last)), isCount || last.hasDecimals && b.relations[0] == .equal else { return nil }
        } else {
            guard isCount, a.exprs.count == 2, a.relations[0].claimsEquality, solver.solve(a.exprs[0], a.exprs[1], for: x).roots.contains(where: { isBelow($0.value) }) else { return nil }
        }
        advance(new, current)
        return .silent
    }
}

extension Finding {
    /// `\pi = 3.1415\ldots`: the dots already say that the number goes on.
    func knowing(dotsIn latex: String) -> Finding {
        guard case .correct(let note?, let follows) = self, note.contains(Rounding.cutText), let number = note.split(separator: "$").first else { return self }
        let text = latex.filter { $0 != " " }
        return ["\\ldots", "\\dots", "\\cdots", "..."].contains { text.contains(number + $0) } ? .correct(follows: follows) : self
    }

    /// `=4.72\text{ (1 d.p.)}`: the number has more places than the words next to it say.
    func knowing(placesIn latex: String) -> Finding {
        guard isAccepted, latex.contains("("), let words = latex.range(of: "\\(\\s*[0-9]\\s*(d\\.? ?p|s\\.? ?f|sig|decimal|Nachkomma|Dezimal)", options: .regularExpression), let said = latex[words].first(where: \.isNumber).flatMap({ Int(String($0)) }) else { return self }
        // The number may have a unit behind it.
        let before = latex[..<words.lowerBound].replacingOccurrences(of: "\\^(\\{[^}]*\\}|[0-9])", with: "", options: .regularExpression)
        guard let last = before.lastIndex(where: \.isNumber), before.lastIndex(where: { "=\u{2248}".contains($0) }).map({ $0 < last }) ?? before[...last].contains("approx") else { return self }
        let text = String(before[...last].reversed().prefix { $0.isNumber || ".,".contains($0) }.reversed()), parts = text.split(omittingEmptySubsequences: false, whereSeparator: { ".,".contains($0) })
        guard parts.count < 3, let whole = parts.first else { return self }
        // 5.0\cdot 10^{3}
        if latex.contains("10^") { return self }
        let places = parts.count == 2 ? parts[1].count : 0
        if latex[words].contains("s") {
            let digits = (whole + (parts.count == 2 ? parts[1] : "")).drop { $0 == "0" }, least = parts.count == 2 ? digits.count : digits.reversed().drop { $0 == "0" }.count
            guard !digits.isEmpty, said < least || said > digits.count else { return self }
            return .incomplete(Mistake(.rounding, "You say \(said) significant figures, but $\(text)$ has \(digits.count).", weight: 5, isNotation: true), correction: nil)
        }
        guard places != said else { return self }
        return .incomplete(Mistake(.rounding, "You say \(said) decimal place\(said == 1 ? "" : "s"), but $\(text)$ has \(places).", weight: 5, isNotation: true), correction: nil)
    }
}

extension Claim {
    var hasDecimals: Bool { exprs.contains(where: \.hasDecimals) }
}

extension Expr {
    /// Something left to work out: `\sqrt{4.08}` or `3\cdot 4`, but not `\frac{2}{3}` or `3.2\cdot 10^{5}`.
    var isCalculation: Bool {
        if WrittenNumber(self) != nil || children.isEmpty { return false }
        if case .negative(let a) = self { return a.isCalculation }
        if case .quotient(let a, let b) = self, a.int != nil, b.int != nil { return false }
        return !isInfinite
    }
}
