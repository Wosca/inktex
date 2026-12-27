import Foundation

/// What a line says about the number of solutions, next to a discriminant or below a quadratic equation.
extension Judge {
    /// `\text{two real roots}` below `D = 12`, or `D = 0 \text{, two different solutions}`. The value that the student has for the discriminant counts.
    /// - Returns: `nil` if it is not clear what the words are about.
    func judge(_ count: RootCount, needsValue: Bool = false) -> Finding? {
        guard !needsValue || state.trail.helpers["D"] != nil, let (sign, fault) = signOfDiscriminant() else { return nil }
        let rule: String?
        switch (count, sign) {
        case (.one, 0), (.complex, -1), (.two(_, _), 1), (.two(false, false), -1): return .correct(follows: fault)
        // "Two roots" may mean two equal ones.
        case (.two(_, false), 0): return .silent
        case (_, 0): rule = "is $0$, there is only one solution"
        case (_, 1): rule = "is positive, there are two real solutions"
        default: rule = "is negative, there is no real solution"
        }
        return rule.map { .wrong(Mistake(.noSolution, "When the discriminant \($0).", weight: 6), follows: fault) }
    }

    /// 1, 0 or -1
    private func signOfDiscriminant() -> (sign: Int, fault: Int?)? {
        func sign(_ value: Double) -> Int? { value.isFinite ? abs(value) < 1e-12 ? 0 : value > 0 ? 1 : -1 : nil }
        if let own = state.trail.helpers["D"] { return own.written.variables.isEmpty ? sign(number(own.written)).map { ($0, own.fault) } : nil }
        guard let current = state.claim, current.written == state.origin, let chain = current.written.chain, chain.isEquation, let x = single(current.written), let p = solver.polynomial(chain, x), p.count == 3 else { return nil }
        return sign(p[1] * p[1] - 4 * p[0] * p[2]).map { ($0, current.fault) }
    }
}
