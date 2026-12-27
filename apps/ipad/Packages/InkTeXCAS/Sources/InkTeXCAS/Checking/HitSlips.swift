import Foundation

/// Known slips in a chance of a binomial distribution: `P(X=1) = 0.2\cdot 0.8^{9}` for ten tries leaves out that any of them may be the hit.
extension ChanceRules {
    /// - Parameters:
    ///   - value: What the student has instead of the chance `q`.
    ///   - unit: One unit of its last digit, 0 for a calculation.
    func hitSlip(_ q: ChanceQuantity, _ value: Double, unit: Double, _ known: ChancePage.Distribution) -> String? {
        guard case .binomial(let n, let p) = known, case .chance(.compare(_, let relation, let bound), nil) = q, abs(value) > 20 * unit, let exact = chance(q, n, p) else { return nil }
        func isNear(_ other: Double) -> Bool { other > 0 && abs(other - value) <= max(1.01 * unit, 1e-9 * other) }
        if isNear(1 - exact) { return "This is the chance of the opposite. Subtract it from $1$." }
        if p != 0.5, let turned = chance(q, n, 1 - p), isNear(turned) { return "$p$ and $1-p$ are swapped here: a hit has the chance $\(written(p))$." }
        guard let k = bound.int, k >= 0, k <= n else { return nil }
        if relation == .greaterOrEqual, k == 1, isNear(Double(n) * p) { return "The chances of the $\(n)$ tries cannot be added, because more than one of them may be a hit. The opposite is easier: no hit at all." }
        if relation == .lessOrEqual, k > 0, isNear(exact - pow(1 - p, Double(n))) { return "No hit at all belongs to $X\\leq \(k)$ as well: the chance of $X=0$ is missing." }
        if relation == .lessOrEqual, k > 0, k < 4, isNear((0...k).map { pow(p, Double($0)) * pow(1 - p, Double(n - $0)) }.reduce(0, +)) { return "\(k == 1 ? "The one hit can be any of the $\(n)$ tries" : "The hits can be at different tries"), so the number of orders is missing as a factor." }
        guard relation == .equal, k > 0, k < n else { return nil }
        let hits = pow(p, Double(k)), others = pow(1 - p, Double(n - k)), orders = exact / (hits * others), count = "\\binom{\(n)}{\(k)}"
        if isNear(hits * others) { return "This is the chance for one fixed order. There are $\(count)$ orders, so this factor is missing." }
        if isNear(orders * hits) { return "The other \(n - k == 1 ? "try is" : "$\(n - k)$ tries are") missing: each one without a hit has the chance $\(Self.shown(1 - p, 6))$." }
        if k > 1, k < n - 1, isNear(Double(n) * hits * others) { return "The number of orders is $\(count)$, not $\(n)$." }
        return nil
    }

    /// `n = 5, p = \frac{1}{6}`
    func given(_ known: ChancePage.Distribution) -> String {
        guard case .binomial(let n, let p) = known else { return known.latex }
        return "n=\(n),\\ p=\(written(p))"
    }

    /// The chance of a hit as it stands on the page: `\frac{1}{6}` and not 0.166667
    private func written(_ p: Double) -> String {
        guard let own = values["p"], own.variables.isEmpty, abs(own.number() - p) < 1e-12 else { return Self.shown(p, 6) }
        return own.latex
    }

    /// `0.000129`, where three places would be 0
    static func rounded(_ value: Double, _ places: Int) -> String {
        value > 0 && value < 5 * pow(10, -Double(places)) ? Difference.text(value, significant: 3) : shown(value, places)
    }

    /// The chance `q` for n tries with p each
    private func chance(_ q: ChanceQuantity, _ n: Int, _ p: Double) -> Double? { Experiment([q], .binomial(n, p), seed: 0)?.value(q) }
}
