import Foundation

/// The number that the page has for a letter, given or worked out: `r = 3`, `A = \pi r^{2} = 28.27`.
struct PageValue: Equatable {
    var value: Expr
    var line: Int
    /// The line with a slip that it comes from
    var fault: Int?
    /// It was worked out, so its last digit may be rounded.
    var isRounded = false
    /// It belongs to the part of the exercise before `b)`.
    var isOld = false
}

extension Judge {
    mutating func noteNumbers(_ step: Step, _ finding: Finding) {
        if step.isLabelled { for name in state.numbers.keys { state.numbers[name]!.isOld = true } }
        let fault: Int?
        switch finding {
        case .correct(_, let source): fault = source
        case .wrong: fault = line
        default: fault = nil
        }
        for chain in step.claim.facts { note(number: chain, fault, isRounded: finding != .silent || chain.sides.count > 2 || chain.relations.contains(.approximately)) }
    }

    private mutating func note(number chain: Chain, _ fault: Int?, isRounded: Bool) {
        guard let name = chain.left?.expr.name, chain.sides.count > 1, chain.relations.allSatisfy(\.claimsEquality), chain.modulus == nil, let last = chain.right?.expr else { return }
        if let formula = chain.exprs.dropFirst().first(where: { !$0.variables.isEmpty }), formula.size(limit: 40) < 40 { state.definitions[name] = formula }
        state.numbers[name] = last.variables.isEmpty && last.steps < 4 && !last.hasMatrix && !last.hasPlusMinus && !last.isComplex && !last.usesCalculus && last.number().isFinite ? PageValue(value: last, line: line, fault: fault, isRounded: isRounded && last.hasDecimals) : nil
    }

    /// `V = A\cdot h = 141.35` with `A = 28.27` and `h = 5` from further up: a formula with letters that all have a number on the page, and what comes out.
    func calculated(_ chain: Chain, _ finding: Finding, _ before: Derivation) -> Finding? {
        guard let left = chain.left?.expr, left.name != nil || left.variables.count == 1 && left.steps == 1, let start = chain.exprs.dropFirst().firstIndex(where: \.variables.isEmpty), let formula = start > 1 ? chain.exprs[start - 1] : formula(for: left, before),
              !formula.variables.isEmpty, !formula.usesCalculus, !formula.hasUnknownFunction, !formula.hasMatrix, !formula.hasPlusMinus, !formula.isComplex, !formula.hasTrigonometry, !formula.variables.contains(left.latex), case let own = before.numbers.filter({ formula.variables.contains($0.key) }), !own.isEmpty else { return nil }
        // p = x_{1}+x_{2} next to x^{2}+px+12 = 0
        guard !(before.known + before.trail.claims.flatMap(\.written.chains)).contains(where: { $0.solvedName != left.name && !$0.variables.isDisjoint(with: left.variables) }) || left.name == nil else { return nil }
        guard own.count == formula.variables.count else { return otherNumber(chain, formula, chain.exprs[start], own, before) }
        let values = own.mapValues(\.value), put = formula.replacing(values), right = put.number(), results = chain.exprs[start...], first = results.first!
        guard right.isFinite, results.allSatisfy({ $0.variables.isEmpty && !$0.hasMatrix && !$0.hasPlusMinus && !$0.usesCalculus && $0.number().isFinite }) else { return nil }
        // 28.27 may be anything between 28.265 and 28.275.
        let exact = 1e-9 * max(1, abs(right)), loose = own.filter(\.value.isRounded).reduce(exact) { sum, one in
            guard one.value.value.halfUnit > 0 else { return sum }
            return sum + abs(formula.replacing(values.merging([one.key: one.value.value + .quotient(.one, Expr(Int(1 / one.value.value.halfUnit)))]) { $1 }).number() - right)
        }
        let slack = loose < 0.01 * abs(right) ? loose : exact
        // 314 for 100\pi, but not 102 for 102.5
        let hasMore = abs(right) >= 100 && abs(right * 100 - (right * 100).rounded()) > 1e-6
        func gap(_ e: Expr) -> Double { abs(e.number() - right) - slack - max(e.halfUnit, hasMore && e.fractionValue?.isInteger == true ? 0.5 : 0) }
        if results.allSatisfy({ gap($0) <= 0 }) { return .correct(follows: own.values.compactMap(\.fault).max()) }
        // Check 5^{2}: it is 25, not 10^{2}. Better: the radius is 5 and not 10.
        var isOpen = finding == .silent
        if case .wrong(let mistake, _, _) = finding {
            // Put h = 5.2 into sh, and not h = 3\sqrt{3}, as the page has the rounded value.
            isOpen = mistake.kind == .notEqual && own.values.contains(where: \.isRounded)
            guard isOpen || first.steps > 0 && mistake.kind == .arithmetic else { return nil }
        }
        let isRounded = values.values.contains(where: \.hasDecimals) || results.contains(where: \.hasDecimals)
        guard gap(first) > (isRounded ? 0.03 * abs(right) : 0), !own.values.contains(where: \.isOld), before.numbers[left.latex] == nil, !isOtherUnit(first.number() / right, before.units.basis.isEmpty) else { return nil }
        let correction = correction(chain, KnownValue(right: put.hasDegrees ? .degrees(put.map { if case .degrees(let u) = $0 { return u } else { return $0 } }) : put, way: put))
        let numbers = first.numbersInside
        for (name, value) in values.sorted(by: { $0.key < $1.key }) where value.rational.map({ !numbers.contains($0.magnitude) }) == true {
            let open = formula.replacing(values.filter { $0.key != name })
            if let n = numbers.sorted().first(where: { abs(open.replacing(name, with: algebra.number($0)).number() - first.number()) < 1e-9 * max(1, abs(right)) }) {
                guard own.count > 1 || belongsHere(name, n.double, before) else { return .silent }
                return .wrong(Mistake(.substitution, "Above it says $\(name)=\(value.latex)$, but here it is \(algebra.number(n).inline) that is put in for $\(name)$.", weight: 7), correction: correction)
            }
        }
        guard isOpen, own.count > 1 || own.values.contains(where: { $0.line == line - 1 }) && !values.keys.contains(where: ["x", "y", "z", "t", "n", "k"].contains) else { return nil }
        let facts = values.sorted { $0.key < $1.key }.map { "$\($0.key)=\($0.value.latex)$" }.joined(separator: " and ")
        return .wrong(Mistake(.substitution, "Put \(facts) into \(formula.inline) again.", weight: 7), correction: correction)
    }

    /// `m = V\cdot\rho = 130\cdot 2.7` with `V = 120`, where nothing is known about `\rho`
    private func otherNumber(_ chain: Chain, _ formula: Expr, _ numbers: Expr, _ own: [String: PageValue], _ before: Derivation) -> Finding? {
        guard before.numbers[chain.left!.expr.latex] == nil, let written = FormulaMatch.values(formula, numbers), case let inside = numbers.numbersInside else { return nil }
        for (name, known) in own.sorted(by: { $0.key < $1.key }) where !known.isOld {
            guard let n = written[name], case let value = known.value.number(), abs(n - value) > 0.03 * abs(value), !isOtherUnit(n / value, before.units.basis.isEmpty), known.value.rational.map({ !inside.contains($0.magnitude) }) == true else { continue }
            guard belongsHere(name, n, before) || own.contains(where: { other, one in other != name && written[other].map { abs($0 - one.value.number()) <= 1e-9 * max(1, abs($0)) } == true }) else { return .silent }
            return .wrong(Mistake(.substitution, "Above it says $\(name)=\(known.value.latex)$, but here it is $\(Difference.text(n))$ that is put in for $\(name)$.", weight: 7))
        }
        return nil
    }

    /// Whether `r = 5` is about the same circle as `\pi\cdot 10^{2}`: it stands right above, or the 10 is the diameter.
    private func belongsHere(_ name: String, _ n: Double, _ before: Derivation) -> Bool {
        before.numbers[name]?.line == line - 1 || before.numbers.contains { $0.key != name && !$0.value.isOld && abs($0.value.value.number() - n) <= 1e-9 * max(1, abs(n)) }
    }

    /// `V = A\cdot h` in the line above `V = 141.35`
    private func formula(for left: Expr, _ before: Derivation) -> Expr? {
        guard let chain = before.claim?.written.chain, chain.isEquation, chain.exprs[0] == left else { return nil }
        return chain.exprs[1]
    }

    /// Minutes for hours, km/h for m/s, or per cent
    private func isOtherUnit(_ ratio: Double, _ hasNoUnits: Bool) -> Bool {
        ratio > 0 && (hasNoUnits ? [1] : [1, 3.6, 6, 36, 24, 1.44, 8.64]).contains { factor in
            [ratio * factor, ratio / factor].contains { abs(log10($0) - log10($0).rounded()) < 1e-3 }
        }
    }
}

extension Expr {
    /// `28.27` and `6` for `28.27\cdot 6`
    var numbersInside: Set<Rational> {
        var all: Set<Rational> = []
        visit { if $0.steps == 0, let value = $0.rational { all.insert(value.magnitude) } }
        return all
    }
}
