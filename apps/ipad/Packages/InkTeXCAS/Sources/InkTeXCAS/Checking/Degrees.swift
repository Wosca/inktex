import Foundation

/// Angles in degrees: the sign may stand on the answer only, or be left out altogether.
extension Identity {
    /// `\sin 30 = 0.5` and `\tan^{-1}(1) = 45`: right once the sign is added.
    func missingDegreeSign(_ old: Expr, _ new: Expr, _ isApproximate: Bool) -> Diagnosis? {
        guard old.hasTrigonometry, old.variables.isEmpty, new.variables.isEmpty, !new.hasDegrees else { return nil }
        func agree(_ a: Expr, _ b: Expr) -> Bool { Compare.values(a, b, rough: algebra.rough, isApproximate: isApproximate).isEqual }
        if let angle = old.firstPlainAngle, case let marked = old.withDegreeSigns, agree(marked, new) {
            return Diagnosis(mistake: Mistake(.degreesOrRadians, "Without a degree sign the angle \(angle.inline) is in radians. Write \(Expr.degrees(angle).inline) if you mean degrees.", weight: 5, isNotation: true), correction: nil, right: marked)
        }
        if WrittenNumber(new) != nil, new.unsigned.1.fractionValue.map({ $0 > 1 }) == true, agree(old, .degrees(new)) {
            return Diagnosis(mistake: Mistake(.degreesOrRadians, "Write the degree sign: \(Expr.degrees(new).inline). Without it the angle is in radians.", weight: 5, isNotation: true), correction: nil, right: .degrees(new))
        }
        return nil
    }
}

extension Expr {
    /// `\sin 40^{\circ}`
    var hasAngleFunction: Bool { contains { if case .function(let name, .degrees(let u)) = $0 { return name.isTrigonometric && u.variables.isEmpty } else { return false } } }

    /// `\frac{5\sin 40^{\circ}}{\sin 60^{\circ}}` for `\sin 40^{\circ}\cdot \frac{5}{\sin 60^{\circ}}`
    var asOneFraction: Expr {
        let (isNegative, size) = unsigned
        var tops: [Expr] = [], bottoms: [Expr] = []
        func add(_ e: Expr, isTop: Bool) {
            switch e {
            case .product(let all): all.forEach { add($0, isTop: isTop) }
            case .quotient(let a, let b):
                add(a, isTop: isTop)
                add(b, isTop: !isTop)
            default: if isTop { tops.append(e) } else { bottoms.append(e) }
            }
        }
        func product(_ all: [Expr]) -> Expr { .times((all.filter { $0.rational != nil } + all.filter { $0.rational == nil }).filter { !$0.isOne }) }
        add(size, isTop: true)
        let result = bottoms.isEmpty ? product(tops) : .quotient(product(tops), product(bottoms))
        return isNegative ? .negative(result) : result
    }

    /// The argument of a sine, cosine or tangent that is just a number: the `35` of `12\sin 35`.
    private var plainAngle: Expr? {
        guard case .function(let name, let u) = self, name.isTrigonometric, !u.hasDegrees, let value = u.fractionValue, !value.isZero else { return nil }
        return u
    }

    /// `\cos x`
    fileprivate var hasOpenAngle: Bool { contains { if case .function(let name, let u) = $0 { return name.isTrigonometric && !u.variables.isEmpty } else { return false } } }

    var firstPlainAngle: Expr? { plainAngle ?? children.lazy.compactMap(\.firstPlainAngle).first }

    /// With a degree sign on every angle that is a plain number.
    var withDegreeSigns: Expr { map { if case .function(let name, let u) = $0, $0.plainAngle != nil { return .function(name, .degrees(u)) } else { return $0 } } }

    /// `\tan 90^{\circ}`: a function at a place where it has no value.
    var pole: Expr? {
        if case .function(let name, let u) = self, name.isTrigonometric, name != .sin, name != .cos, u.variables.isEmpty {
            var env = Env()
            let below = Expr.function(name == .tan || name == .sec ? .cos : .sin, u).lanes(&env)
            if abs(below.v[0]) <= 1e-12 { return self }
        }
        return children.lazy.compactMap(\.pole).first
    }
}

extension Judge {
    /// `\frac{x}{\sin 50} = \frac{9}{\sin 70}` and `x = 7.34`: right if the angles are meant in degrees.
    mutating func unmarkedAngles(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard current.fault == nil, isSolved(new), let old = current.written.chain, let angle = old.exprs.lazy.compactMap(\.firstPlainAngle).first, !new.exprs.contains(where: \.hasTrigonometry) else { return nil }
        let marked = current.written.map(\.withDegreeSigns)
        // \cos x = \sin 30 and x = 60
        let isTurned: Bool
        if let x = single(new), old.isEquation, old.exprs.count == 2, old.exprs.contains(where: \.hasOpenAngle), case .values(_, let values) = target(new).asValues, !values.isEmpty {
            isTurned = values.allSatisfy { value in
                guard let number = WrittenNumber(.degrees(value)) else { return false }
                return Solver.holds(marked.exprs[0], marked.exprs[1], x, number.value, error: number.unit / 2) == true
            }
        } else { isTurned = false }
        guard isTurned || [.same, .positiveBranch].contains(fit(marked, new)) else { return nil }
        _ = recover(new)
        return .incomplete(Mistake(.degreesOrRadians, "Without a degree sign the angle \(angle.inline) is in radians. Write \(Expr.degrees(angle).inline) if you mean degrees.", weight: 5, isNotation: true), correction: marked.exprs.map(\.latex).joined(separator: "="))
    }
}

extension Claim {
    private var hasDegrees: Bool { exprs.contains(where: \.hasDegrees) }

    /// Whether a degree sign is no more than a unit here: nothing takes the sine of anything, and there is no `\pi`.
    private var isAboutPlainAngles: Bool { !exprs.contains { $0.hasTrigonometry || $0.contains { $0 == .pi } } }

    private var withoutDegrees: Claim { map { e in e.map { if case .degrees(let u) = $0 { return u } else { return $0 } } } }

    /// Whether only one of two claims has degree signs, or some terms of one have them, as in `x+50+60 = 180` and `x = 70^{\circ}`.
    static func haveMixedDegrees(_ all: [Claim]) -> Bool {
        guard all.contains(where: \.hasDegrees), all.allSatisfy(\.isAboutPlainAngles) else { return false }
        return all.flatMap(\.exprs).flatMap(\.terms).contains { !$0.hasDegrees && $0.variables.isEmpty && !$0.isZero }
    }

    static func withoutDegrees(_ claim: Claim) -> Claim { claim.withoutDegrees }
}

extension Judge {
    /// Follows a step in which the degree sign stands on some numbers only, as if there were none.
    mutating func followPlainAngles(_ new: Claim, _ step: Step) -> Finding? {
        guard let current = state.claim, Claim.haveMixedDegrees([current.written, new] + [state.origin].compactMap { $0 }) else { return nil }
        let plain = Claim.withoutDegrees(new)
        state.claim = Strand(written: Claim.withoutDegrees(current.written), truth: current.truth.map(Claim.withoutDegrees), fault: current.fault, line: current.line)
        state.origin = state.origin.map(Claim.withoutDegrees)
        let finding = follow(plain, step)
        if state.claim?.written == plain { state.claim?.written = new }
        if let name = new.chain?.solvedName, let value = new.chain?.right?.expr, value.variables.isEmpty { state.found[name] = value }
        return finding
    }
}
