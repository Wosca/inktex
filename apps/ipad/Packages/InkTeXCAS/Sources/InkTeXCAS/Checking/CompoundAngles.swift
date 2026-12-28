import Foundation

/// `\sin(kL) = 0 \to kL = n\pi`: an angle made of several letters, none of which is the unknown.
extension Judge {
    mutating func compoundAngle(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard let a = current.written.chain, let b = new.chain, a.isEquation, b.isEquation, a.exprs.count == 2, b.exprs.count == 2, let (u, x, wave, line) = withOneAngle(a, b),
              let old = cycle(.chain(wave), x), let value = line.right?.expr else { return nil }
        func isAngle(inDegrees: Bool) -> Bool { value.variables.isEmpty && numbers([value], isDegrees: inDegrees).contains { solves($0, old) } }
        // \omega t = 30
        if !isAngle(inDegrees: false), isAngle(inDegrees: true) {
            advance(new, current)
            return .correct(note: "Write the degree sign: \(Expr.degrees(value).inline).", follows: current.fault)
        }
        guard let isRight = value.variables.isEmpty ? isAngle(inDegrees: false) ? true : value.hasDecimals ? nil : false : solves(value, line, x, old) else { return nil }
        if isRight {
            advance(new, current)
            return .correct(follows: current.fault)
        }
        guard case .function(let name, .variable(x)) = wave.exprs[0], wave.exprs[1].variables.isEmpty else { return nil }
        fail(new, current)
        let isDegrees = usesDegrees(new), counter = line.variables.subtracting([x]).first
        let right = written(rootsOfStep(old), x, isDegrees, period: periodText(old.step, isDegrees, counter ?? "n"))
        return .wrong(Mistake(.trigValue, "\(Expr.function(name, value).inline) is not \(wave.exprs[1].inline), so this does not solve the line above.", weight: 6),
                      correction: right?.replacingOccurrences(of: "\(x)=", with: "\(u.latex)="), follows: current.fault)
    }

    /// Whether `x = value` solves a line for every counter, or never. `nil` for anything in between: with n = 1, 3, 5, ... further down, `kL = \frac{n\pi}{2}` is right for `\cos(kL) = 0`.
    private func solves(_ value: Expr, _ line: Chain, _ x: String, _ old: Cycle) -> Bool? {
        guard !value.hasDecimals, let own = cycle(.chain(line), x), let result = old.compare(own), result.shared + result.extra.count > 0 else { return nil }
        return result.extra.isEmpty ? result.missing.isEmpty ? true : nil : result.shared == 0 ? false : nil
    }

    /// Both lines with one letter `x` for the angle `u`, and the second one solved for it.
    private func withOneAngle(_ a: Chain, _ b: Chain) -> (u: Expr, x: String, wave: Chain, line: Chain)? {
        var angles: [Expr] = []
        _ = a.exprs.contains { $0.contains { if case .function(let name, let u) = $0, name.isTrigonometric { angles.append(u) }; return false } }
        guard let u = angles.first, u.variables.count > 1, !(a.exprs + b.exprs).contains(where: { $0.hasPlusMinus || $0.usesCalculus || $0.hasUnknownFunction }),
              let x = ["x", "\\theta", "\\alpha", "\\beta"].first(where: { !a.variables.contains($0) && !b.variables.contains($0) }),
              case let counters = b.variables.subtracting(a.variables), counters.count < 2, counters.isSubset(of: Cycles.counters) else { return nil }
        for name in u.variables.intersection(b.variables).sorted() {
            let slope = tidy(u.differentiated(by: name))
            guard !slope.isZero, !slope.depends(on: name) else { continue }
            let value = Expr.quotient(.variable(x) - u.replacing(name, with: .zero), slope)
            func put(_ e: Expr) -> Expr { e.replacing(name, with: value).map { if case .function(let f, let v) = $0 { return .function(f, tidy(v)) } else { return $0 } } }
            var sides = a.exprs.map(put)
            // A in A\sin(kL) = 0
            if let k = sides.firstIndex(where: \.isZero) { sides[1 - k] = .times(sides[1 - k].factors.filter { $0.depends(on: x) }) }
            if sides[0].variables.isEmpty { sides.reverse() }
            guard sides.variables == [x], let f = algebra.form((b.exprs[0] - b.exprs[1]).replacing(name, with: value)) else { continue }
            let parts = f.top.coefficients(in: algebra.atom(.variable(x)))
            guard parts.count == 2, case let line = tidy(.quotient(algebra.expr(parts[0]).negated, algebra.expr(parts[1]))), line.variables == counters else { continue }
            return (u, x, Chain(sides[0], .equal, sides[1]), Chain(.variable(x), .equal, line))
        }
        return nil
    }
}
