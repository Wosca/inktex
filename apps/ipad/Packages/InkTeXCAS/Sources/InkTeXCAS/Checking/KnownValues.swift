import Foundation

/// A number that the page settles before it is worked out: the slope between two points, `\sigma` for its `n` and `p`, `K_{5}` after a formula for `K_{n}`.
struct KnownValue {
    /// What it is; a column for a point.
    var right: Expr
    /// The calculation for it, if that says more than the result.
    var way: Expr?
    /// What comes out with typical slips.
    var slips: [Slip] = []
    /// The numbers that it is worked out from, if a slip may only be named as long as the line has no others.
    var numbers: [Expr]?
    /// What to say about any other number. `nil` if the name could mean something else here.
    var doubt: Mistake?
    /// The name may well mean something else: only the slips count.
    var isGuess = false
    /// The name can mean nothing else: a slip is one even if only its result stands there.
    var isNamed = false
    /// The line with a slip whose result this goes on with
    var fault: Int?

    struct Slip {
        var value: Expr
        var mistake: Mistake
        /// Something is still to be done, which the next line may do.
        var isHalfway = false

        init(_ value: Expr, _ kind: MistakeKind, _ hint: String, isHalfway: Bool = false) { (self.value, mistake, self.isHalfway) = (value, Mistake(kind, hint, weight: 7), isHalfway) }
    }
}

/// `\varphi = \arctan(-1) = -45^{\circ}`, to which half a turn is still to be added
struct Halfway: Equatable {
    var name: String
    var line: Int
}

extension Judge {
    /// Compares `m = \frac{3-1}{8-2} = \frac{1}{3}` with what the page says about it. Such a line gets no tick for its calculation alone.
    mutating func withKnownValues(_ finding: Finding, _ claim: Claim, _ before: Derivation) -> Finding {
        guard !before.hasOtherArithmetic, case let chains = claim.chains, chains.count < 5 else { return finding }
        // x \geq 3 below f(x) = \sqrt{x-3}
        if finding == .silent, claim.isBound, !claim.contains(where: { (r: Relation) in r == .equal }), let x = single(claim), case let above = Judge(before, line: line, budget: budget), before.claim == nil || above.isAboutFormula(x), above.isDomain(claim, x) { return .correct() }
        if case .wrong = finding, chains.count == 1, let own = fromOwnParts(chains[0], before) { return own }
        if chains.count == 1, let area = areaBelowAxis(chains[0], finding, before) { return area }
        if case .wrong(let mistake, _, nil) = finding, mistake.weight < 7, chains.count == 1, let current = before.claim, current.fault == nil, case .correct(_, let source)? = calculated(chains[0], finding, before) {
            // V = 141.35 with the rounded A = 28.27
            state = before
            advance(claim, current)
            return .correct(follows: source)
        }
        // A slip with a name says more than two numbers that differ.
        if case .wrong(let mistake, _, let follows) = finding, mistake.weight > 6 || follows != nil { return finding }
        if case .incomplete = finding { return finding }
        if finding == .silent, let slip = powerRuleForReciprocal(claim, before) ?? numberedZeros(claim, before) ?? partsOfFormula(claim, before) { return slip }
        var result = finding, right = 0
        for chain in chains where chain.sides.count > 1 && chain.sides.count == chain.exprs.count && chain.modulus == nil && chain.relations.allSatisfy(\.claimsEquality) {
            var known = verdict(chain, before)
            if known == nil || known == .silent { known = calculated(chain, finding, before) ?? known }
            guard let verdict = known else { continue }
            switch verdict {
            case .wrong(let mistake, _, _) where mistake.weight > 6 || finding.isAccepted: return verdict
            // \arg z = 53.1^{\circ} for -3-4i, where \varphi may still be on the way
            case .incomplete(let mistake, let correction) where finding.rank == 3: return .wrong(mistake, correction: correction)
            case .incomplete where finding.isAccepted:
                state.halfway = .init(name: chain.left!.latex, line: line)
                return verdict
            case .silent where finding.isAccepted: result = .silent
            case .correct:
                right += 1
                if let old = state.halfway, old.name == chain.left!.latex { cleared.insert(old.line) }
            default: break
            }
        }
        return result == .silent && finding == .silent && right > 0 && right == chains.count ? .correct() : result
    }

    /// The first rule that has something to say about the line
    private func verdict(_ chain: Chain, _ before: Derivation) -> Finding? {
        // Written out, because every closure in a list would keep a copy of the whole page.
        if let finding = missingValue(chain, before) ?? rootsWithDiscriminant(chain, before) ?? sequenceFormula(chain, before) ?? growthFormula(chain, before) ?? vertexForm(chain, before) { return finding }
        if let finding = hessian(chain, before) ?? secondPartialsFormula(chain, before) ?? endlessSum(chain, before) ?? inverseFunction(chain, before) ?? constantSlope(chain, before) { return finding }
        if let finding = namedEigenvector(chain, before) ?? fittedFunction(chain, before) ?? rowOfDemand(chain, before) ?? lineThroughPoints(chain, before) ?? forgottenDenominator(chain, before) { return finding }
        if let finding = normalVector(chain, before) ?? planeFromNormal(chain, before) ?? lineInSpace(chain, before) ?? circleAround(chain, before) ?? meetingCurves(chain, before) { return finding }
        if let finding = substitutedEquation(chain, before) ?? solutionWithLetters(chain, before) ?? wrongFactors(chain, before) ?? letterFormula(chain, before) ?? useOfIntegral(chain, before) { return finding }
        return compare(chain, before)
    }

    /// Everything that the left side of the line may be. It has to be one of them.
    /// - Parameter first: The calculation or number that the line starts with.
    private func knownValues(_ chain: Chain, _ first: Expr, _ before: Derivation) -> [KnownValue] {
        func some(_ values: [KnownValue]) -> [KnownValue]? { values.isEmpty ? nil : values }
        if let values = some(centres(chain, first, before)) ?? some(betweenPoints(chain, first, before)) ?? some(intercept(chain, before)) ?? some(slopeAtRightAngle(chain, before)) { return values }
        if let values = some(partsOfCircle(chain, first, before)) ?? some(partsOfConic(chain, before)) ?? some(distanceToPlane(chain, before)) ?? some(thirdAngle(chain, before)) { return values }
        if let values = some(constantOfPlane(chain, before)) ?? some(termsOfSequences(chain, first, before)) ?? some(moments(chain, before)) ?? some(standardError(chain, before)) { return values }
        if let values = some(polarParts(chain, first, before)) ?? some(secondPartials(chain, before)) ?? some(newton(chain, first, before)) ?? some(openNumber(chain, before)) { return values }
        if let values = some(percentParts(chain, before)) ?? some(growthFactor(chain, before)) ?? some(standardised(chain, before)) ?? some(partsOfVertex(chain, before)) { return values }
        return some(slopeAngle(chain, first, before)) ?? some(motionValue(chain, before)) ?? some(halfLife(chain, before)) ?? some(period(chain, before)) ?? []
    }

    /// `nil` if the line has no number to compare, or nothing to compare it with.
    private func compare(_ chain: Chain, _ before: Derivation) -> Finding? {
        let values = before.scope.values.filter { $0.value.variables.isEmpty && !$0.value.hasMatrix }
        let sides = chain.exprs.dropFirst().map { e in e.variables.isEmpty ? e : before.scope.resolve(e).replacing(values) }
        guard let start = sides.firstIndex(where: { $0.variables.isEmpty && !$0.usesCalculus && !$0.hasPlusMinus && !$0.hasUnknownFunction }), case let first = sides[start], first.entries.allSatisfy({ $0.number().isFinite }) else { return nil }
        let all = knownValues(chain, first, before)
        guard !all.isEmpty else { return nil }
        func isNear(_ e: Expr, _ written: Expr, within gap: Double, slack: Double = 0) -> Bool {
            let (a, b) = (e.entries.map { $0.number() }, written.entries.map { $0.number() })
            return a.count == b.count && zip(a, b).allSatisfy { abs($0 - $1) <= max(gap * max(1e-9, abs($0)), slack) }
        }
        func isRight(_ e: Expr) -> Bool {
            all.contains { known in
                let isRounded = e.hasDecimals || known.right.hasDecimals || chain.relations.contains(.approximately)
                // 2200 is not 2100\cdot 1.05.
                return isNear(known.right, e, within: !isRounded ? 1e-9 : e.fractionValue?.isInteger == true && !e.hasDecimals ? min(0.006, 0.5 / max(1, abs(e.number()))) : 0.006, slack: e.halfUnit)
            }
        }
        let isExact = all.contains { isNear($0.right, first, within: 1e-9) }
        // \frac{2}{6} was worked out here, \frac{1}{3} may be given.
        let isPlain = start == 0 && first.entries.allSatisfy { e in e.rational.map { Expr($0) == e } ?? (e.steps == 0) }, written = Set(first.entries.flatMap(\.sizes))
        for known in all where !isExact && (known.doubt != nil || known.isNamed || !isPlain && known.numbers.map { written.isSubset(of: $0.flatMap(\.sizes)) } != false) {
            if let slip = known.slips.first(where: { isNear($0.value, first, within: 1e-9, slack: first.halfUnit) }) { return slip.isHalfway ? .incomplete(slip.mistake, correction: correction(chain, known)) : .wrong(slip.mistake, correction: correction(chain, known)) }
        }
        if isExact || isRight(first) {
            let fault = all.contains { $0.fault == nil && isNear($0.right, first, within: 0.006, slack: first.halfUnit) } ? nil : all.compactMap(\.fault).first
            return sides[start...].allSatisfy(isRight) ? .correct(follows: fault) : nil
        }
        if all.count == 1, let doubt = all[0].doubt { return .wrong(doubt, correction: correction(chain, all[0])) }
        return isPlain || all.allSatisfy(\.isGuess) ? nil : .silent
    }

    /// `m = \frac{8-2}{3-1} = 3`
    func correction(_ chain: Chain, _ known: KnownValue) -> String {
        let result: Expr, name = chain.left!.latex, short = known.right.entries.count == 1 ? tidy(known.right) : nil, isRounded = known.right.hasDecimals || short.map { $0.steps > 6 || $0.hasLongNumber } == true
        if case .matrix(let rows) = known.right { result = .matrix(rows.map { $0.map(tidy) }) } else { result = tidy(known.right) }
        var shown = "=" + result.latex
        if isRounded, let last = chain.sides.last??.latex {
            let places = last.contains(".") ? last.split(separator: ".").last!.prefix { $0.isNumber }.count : 2, value = known.right.number()
            // a_{3} = 1.5\cdot 6 = 9 is exact.
            let isExact = known.right.fractionValue != nil && abs(value - (value * 1e4).rounded() / 1e4) < 1e-10 * max(1, abs(value))
            if case .degrees = known.right { return name + "\\approx " + Difference.text(value * 180 / .pi, 2) + "^{\\circ}" }
            shown = isExact ? "=" + Difference.text(value, 4) : "\\approx " + (abs(value) < 1 ? Difference.text(value, significant: 3) : Difference.text(value, min(places, 4)))
        }
        return name + (known.way.map { "=" + $0.latex } ?? "") + (known.way?.latex == result.latex ? "" : shown)
    }
}

extension Expr {
    /// The coordinates of a point, or the number itself
    var entries: [Expr] { if case .matrix(let rows) = self { return rows.flatMap { $0 } } else { return [self] } }

    /// 0.005 for `1.41`, half a unit of its last digit; 0 for a calculation
    var halfUnit: Double {
        switch unsigned.1 {
        case .decimal(_, let places) where places > 0: return 0.51 * pow(10, -Double(places))
        case .degrees(let e): return e.halfUnit * .pi / 180
        default: return 0
        }
    }

    /// `3` and `4` for `(3-4)^{3}`
    fileprivate var sizes: Set<Rational> {
        var all: Set<Rational> = []
        visit { if let value = $0.rational, $0.steps == 0 { all.insert(value.magnitude) } }
        return all
    }
}
