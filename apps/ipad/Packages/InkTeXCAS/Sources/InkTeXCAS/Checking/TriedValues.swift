import Foundation

/// Values that are put into an inequality to see its sign: `x = 4: 2 > 0`, or `x = 4` and `2 > 0` on two lines.
extension Judge {
    /// Whether the numbers of a true statement are what a line on the page has at the value that is tried. `nil` if no value is named.
    func tried(_ new: Claim, _ asked: Claim, _ step: Step, _ x: String) -> Finding? {
        let before = state.bounds.tried.flatMap { $0.line == line - 1 ? $0.written : nil }
        let values = step.conditions.map(plainValues), named = values.lazy.compactMap { $0[x] }.first
        // x = 1: 6 > 0 below y = 4 is about x.
        guard named != nil || values.allSatisfy(\.isEmpty) else { return nil }
        guard let tried = named ?? before ?? state.claim.flatMap({ plainValues($0.written)[x] }), let numbers = new.chain?.exprs.map({ number($0) }), numbers.allSatisfy(\.isFinite), case let at = number(tried), at.isFinite else { return nil }
        let region = region(x), slack = new.exprs.contains(where: \.hasDecimals) ? 0.06 : 1e-9
        func isNear(_ a: Double, _ b: Double) -> Bool { abs(a - b) <= slack * max(1, abs(b)) }
        let lines = ([asked, state.origin, state.bounds.origin, state.bounds.squared?.squares.written].compactMap { $0 } + state.trail.claims.map(\.written)).flatMap(\.chains).filter { $0.exprs.count > 1 && $0.solvedName == nil }
        let fits = lines.contains { chain in
            let values = chain.exprs.map { region.value($0, at: at) }
            guard numbers.count == 2, values.count == 2 else { return values.count == numbers.count && zip(values, numbers).allSatisfy { isNear($1, $0) } }
            let gap = values[0] - values[1]
            // 0 < 3 for x^{2}-1 > 0, but not -3 < 0
            return isNear(numbers[0] - numbers[1], gap) || numbers[0] == 0 && isNear(numbers[1], gap) || isNear(numbers[1], values[0]) && isNear(numbers[0], values[1])
        }
        // 6 > 0 at x = 1 for the second derivative 6x
        let isSlope = state.expression.map { numbers.count == 2 && numbers[1] == 0 && isNear(numbers[0], region.value($0.written, at: at)) } == true
        if fits || isSlope { return .correct() }
        // x = 4: -5 < 0 although the left side is 2 there. It may as well be the value of a factor or of a derivative.
        guard named != nil, numbers.count == 2, numbers[1] == 0, let chain = asked.chain, chain.exprs.count == 2, case let value = region.value(chain.exprs[0] - chain.exprs[1], at: at), value.isFinite, value * numbers[0] < 0, !isNear(-numbers[0], value),
              number(chain.exprs[1]) == 0, !lines.contains(where: { $0.exprs.contains { $0.contains { $0.depends(on: x) && isNear(numbers[0], region.value($0, at: at)) } } }) else { return .silent }
        return .wrong(Mistake(.arithmetic, "Put $\(x)=\(tried.latex)$ into $\(chain.exprs[0].latex)$ again: the value is $\(Difference.text(value))$, not $\(Difference.text(numbers[0]))$.", weight: 5), follows: nil)
    }
}
