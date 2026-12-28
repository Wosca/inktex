import Foundation

/// Mean, variance and standard deviation: from `n` and `p`, from `E(X)` and `E(X^{2})`, or from the numbers on the page.
extension Judge {
    private enum Moment { case mean, variance, deviation }

    func moments(_ chain: Chain, _ before: Derivation) -> [KnownValue] {
        guard let left = chain.left?.expr else { return [] }
        if ["\\overline{x}", "\\bar{x}", "\\overline{X}", "\\bar{X}"].contains(left.name), let mean = Self.mean(before, line) { return [mean] }
        let spread = spread(left, before, line)
        if !spread.isEmpty { return spread }
        guard let moment = Self.moment(left) else { return [] }
        let all = Self.binomial(moment, before) + fromSquares(moment, before) + fromTable(moment, left, before)
        return all.isEmpty && moment == .deviation ? Self.fromVariance(before) : all
    }

    private static func moment(_ left: Expr) -> Moment? {
        switch left {
        case .variable("\\mu"): return .mean
        case .variable("\\sigma"): return .deviation
        case .power(.variable("\\sigma"), .two): return .variance
        case .variable(let name):
            switch ChanceParser.quantity(name) {
            case .mean(.variable)?: return .mean
            case .variance(.variable)?: return .variance
            case .deviation(.variable)?: return .deviation
            default: return nil
            }
        default: return nil
        }
    }

    /// `\mu = np` and `\sigma = \sqrt{np(1-p)}`
    private static func binomial(_ moment: Moment, _ before: Derivation) -> [KnownValue] {
        var (n, p) = (before.scope.values["n"], before.scope.values["p"])
        // X\sim B(50;0.4)
        if before.chances.distributions.count == 1, case .binomial(let count, let chance)? = before.chances.distributions.values.first { (n, p) = (Expr(count), Self.plain(chance)) }
        guard let n, let p, let count = n.fractionValue?.int, count > 1, case let chance = p.number(), p.variables.isEmpty, chance > 0, chance < 1 else { return [] }
        let q = Expr.one - p, spread = Expr.product([n, p, q]), hits = Expr.product([n, p]), misses = Expr.product([n, q])
        let missing = "The factor $1-p$ is missing: $\\sigma^{2}=np(1-p)$."
        let twice = "The last factor is $1-p$, not $p$ once more: $\\sigma^{2}=np(1-p)$."
        // \sqrt{\frac{p(1-p)}{n}} belongs to a share.
        let share = Expr.quotient(.product([p, q]), n)
        switch moment {
        case .mean: return [KnownValue(right: hits, way: hits, slips: [.init(misses, .probability, "The mean needs the chance of a hit: $\\mu=np$ with $p=\(p.latex)$."), .init(spread, .probability, "This is the variance. The mean is $np$.")], isNamed: true), KnownValue(right: p)]
        case .variance: return [KnownValue(right: spread, way: spread, slips: [.init(hits, .probability, missing), .init(hits * p, .probability, twice), .init(.sqrt(spread), .probability, "This is the standard deviation. The variance is its square, without the root."), .init(.power(n, .two) * p * q, .probability, "The variance is $np(1-p)$, with $n$ only once.")], isNamed: true), KnownValue(right: share)]
        case .deviation: return [KnownValue(right: .sqrt(spread), way: .sqrt(spread), slips: [.init(.sqrt(hits), .probability, missing), .init(.sqrt(hits * p), .probability, twice), .init(spread, .probability, "The root is missing: this is the variance, and $\\sigma$ is its root."), .init(n * .sqrt(p * q), .probability, "The $n$ stands under the root as well: $\\sigma=\\sqrt{np(1-p)}$.")], isNamed: true), KnownValue(right: .sqrt(share))]
        }
    }

    /// `SE = \frac{10}{\sqrt{25}}` for `s = 10` and `n = 25`, and `\sqrt{\frac{\hat{p}(1-\hat{p})}{n}}` for a share
    func standardError(_ chain: Chain, _ before: Derivation) -> [KnownValue] {
        let values = before.scope.values
        guard let name = chain.left?.expr.latex, ["SE", "\\text{SE}", "\\sigma_{\\bar{x}}", "\\sigma_{\\bar{X}}", "s_{\\bar{x}}", "\\sigma_{\\overline{x}}", "s_{\\overline{x}}"].contains(name), let n = values["n"], n.fractionValue?.int.map({ $0 > 1 }) == true else { return [] }
        let share = values["\\hat{p}"], deviations = ["s", "\\sigma"].compactMap { values[$0] }.filter { $0.variables.isEmpty && $0.number() > 0 }
        if let share, share.variables.isEmpty, share.number() > 0, share.number() < 1, deviations.isEmpty {
            let spread = share * (.one - share), way = Expr.sqrt(spread / n)
            return [KnownValue(right: way, way: way, slips: [.init(spread / n, .probability, "The root is missing: $\\sqrt{\\frac{\\hat{p}(1-\\hat{p})}{n}}$."), .init(.sqrt(spread) / n, .probability, "The $n$ belongs under the root as well: $\\sqrt{\\frac{\\hat{p}(1-\\hat{p})}{n}}$."), .init(.sqrt(share / n), .probability, "The factor $1-\\hat{p}$ is missing under the root.")])]
        }
        guard share == nil, deviations.count == 1, let s = deviations.first else { return [] }
        let way = s / .sqrt(n)
        return [KnownValue(right: way, way: way, slips: [.init(s / n, .probability, "Divide by the root of $n$, not by $n$."), .init(s * .sqrt(n), .probability, "Divide by the root of $n$: a mean of many values spreads less than one value."), .init(s, .probability, "This is the spread of one value. For the mean, divide it by $\\sqrt{n}$.")])]
    }

    /// `\sigma = 2` for `V(X) = 4`
    private static func fromVariance(_ before: Derivation) -> [KnownValue] {
        let all = before.chances.known.filter { if case .variance(.variable) = $0.quantity { return true } else { return false } }
        guard all.count == 1, let variance = expr(all[0]), variance.number() >= 0 else { return [] }
        let hint = "The standard deviation is the square root of the variance."
        return [KnownValue(right: .sqrt(variance), slips: [.init(variance, .probability, hint), .init(.power(variance, .two), .probability, hint), .init(variance / .two, .probability, hint + " Do not divide by $2$.")], isNamed: true)]
    }

    /// `0.4` with as many places as it needs
    static func plain(_ value: Double) -> Expr? {
        (0...6).lazyCompactMap { places in Rational(value, places: places).flatMap { abs($0.double - value) < 1e-9 ? places == 0 ? Expr($0) : .decimal($0, places: places) : nil } }.first
    }

    /// `\sigma^{2} = E(X^{2})-E(X)^{2}`
    private func fromSquares(_ moment: Moment, _ before: Derivation) -> [KnownValue] {
        var mean: ChancePage.Known?, square: ChancePage.Known?
        for known in before.chances.known where line - known.line < 9 {
            if case .mean(.variable(let x)) = known.quantity { mean = known; if case .mean(.power(.variable(let y), .two))? = square?.quantity, x != y { square = nil } }
            if case .mean(.power(.variable, .two)) = known.quantity { square = known }
        }
        guard moment != .mean, let mean, let square, case .mean(let x) = mean.quantity, case .mean(let y) = square.quantity, x.variables == y.variables, let a = Self.expr(mean), let b = Self.expr(square), b.number() >= a.number() * a.number() else { return [] }
        let variance = b - .power(a, .two), style = before.chances.style, rule = "\(style.latex(.variance(x)))=\(style.latex(.mean(y)))-\(style.latex(.mean(x)))^{2}"
        let plain = "Subtract the square of the mean: $\(rule)$."
        let doubt = Mistake(.probability, "This does not fit the two means above. Use $\(rule)$.", weight: 5)
        if moment == .variance { return [KnownValue(right: variance, way: variance, slips: [.init(b - a, .probability, plain), .init(b + .power(a, .two), .probability, plain), .init(.sqrt(variance), .probability, "This is the standard deviation. The variance is its square, without the root.")], doubt: doubt)] }
        return [KnownValue(right: .sqrt(variance), way: .sqrt(variance), slips: [.init(.sqrt(b - a), .probability, plain), .init(variance, .probability, "The root is missing: this is the variance, and the standard deviation is its root.")])]
    }

    /// `E(X) = 1\cdot 0.2+2\cdot 0.5+3\cdot 0.3` for all chances of `X`
    private func fromTable(_ moment: Moment, _ left: Expr, _ before: Derivation) -> [KnownValue] {
        var names: Set<String> = []
        if let name = left.name, let quantity = ChanceParser.quantity(name) { names = quantity.exprs.variables }
        let table = before.chances.known.compactMap { known -> (k: Expr, p: Expr)? in
            guard case .chance(.compare(.variable(let x), .equal, let k), given: nil) = known.quantity, k.fractionValue != nil, let p = Self.expr(known) else { return nil }
            names.insert(x)
            return (k, p)
        }
        guard names.count == 1, table.count > 1, Set(table.map(\.k)).count == table.count, abs(table.map { $0.p.number() }.reduce(0, +) - 1) < 1e-6 else { return [] }
        let mean = Expr.sum(table.map { .product([$0.k, $0.p]) }), squares = Expr.sum(table.map { .product([.power($0.k, .two), $0.p]) }), variance = tidy(squares - .power(tidy(mean), .two)), n = Expr(table.count)
        // With a mean from above that was wrong
        let own = before.chances.known.last { if case .mean(.variable) = $0.quantity { return true } else { return false } }.flatMap { known in Self.expr(known).map { ($0, known.line) } }.flatMap { value, line -> [KnownValue]? in
            guard abs(value.number() - mean.number()) > 1e-6, moment != .mean else { return nil }
            return [Expr.sum(table.map { .product([.power($0.k - value, .two), $0.p]) }), squares - .power(value, .two)].map { KnownValue(right: moment == .variance ? $0 : .sqrt($0), fault: line) }
        } ?? []
        let square = "Subtract the square of the mean: $E(X^{2})-E(X)^{2}$."
        switch moment {
        case .mean:
            let weigh = "Multiply each value by its chance before you add them."
            return [KnownValue(right: tidy(mean), slips: [.init(.sum(table.map(\.k)) / n, .probability, weigh), .init(.sum(table.map(\.k)), .probability, weigh), .init(mean / n, .probability, "The chances already do the dividing: the mean is the sum itself."), .init(.sum(table.map { .product([.function(.abs, $0.k), $0.p]) }), .wrongSign, "A loss counts with its minus sign.")], doubt: Mistake(.probability, weigh, weight: 5))]
        case .variance: return own + [KnownValue(right: variance, slips: [.init(squares, .probability, square), .init(squares - mean, .probability, square), .init(.sqrt(variance), .probability, "This is the standard deviation. The variance is its square.")])]
        case .deviation: return own + [KnownValue(right: .sqrt(variance), slips: [.init(variance, .probability, "The root is missing: this is the variance, and the standard deviation is its root."), .init(.sqrt(squares), .probability, square)])]
        }
    }

    private static func expr(_ known: ChancePage.Known) -> Expr? {
        guard let tokens = Lexer.tokens(known.latex) else { return nil }
        var seen: Reading = []
        return (try? ExpressionParser.parse(tokens, seen: &seen)).flatMap { $0.variables.isEmpty ? $0 : nil }
    }

    /// `\overline{x} = \frac{2+4+9}{3}` for the numbers 2, 4, 9
    private static func mean(_ before: Derivation, _ line: Int) -> KnownValue? {
        guard let terms = data(before, line) else { return nil }
        let sum = Expr.sum(terms), n = terms.count, count = "Divide by the number of values: there are $\(n)$ of them."
        let last = Expr.sum(terms.dropLast() + [terms[n - 1] / Expr(n)])
        var slips: [KnownValue.Slip] = [.init(sum / Expr(n - 1), .counting, count), .init(sum / Expr(n + 1), .counting, count), .init(sum, .counting, count), .init(last, .orderOfOperations, "Divide the whole sum by $\(n)$, not only its last number.")]
        let kinds = Set(terms)
        if kinds.count < n { slips.insert(.init(.sum(Array(kinds)) / Expr(kinds.count), .counting, "Every number counts, also one that comes again: there are $\(n)$ of them."), at: 0) }
        return KnownValue(right: sum / Expr(n), way: sum / Expr(n), slips: slips)
    }

    /// The numbers 2, 4, 9 of a list, or of `x_{1} = 2, x_{2} = 4, \ldots`
    private static func data(_ before: Derivation, _ line: Int) -> [Expr]? {
        var terms = before.list.flatMap { line - $0.line < 9 ? $0.terms : nil } ?? []
        if terms.isEmpty { terms = (1..<20).map { before.scope.values["x_{\($0)}"] }.prefix { $0?.fractionValue != nil }.compactMap { $0 } }
        return terms.count > 2 ? terms : nil
    }

    /// `s^{2} = \frac{4+0+0+4}{4}` and `s = \sqrt{2}` for the numbers on the page, once their mean is known. Some divide by one less.
    private func spread(_ left: Expr, _ before: Derivation, _ line: Int) -> [KnownValue] {
        var name = left, isSquare = false
        if case .power(let base, .two) = left { (name, isSquare) = (base, true) }
        guard let letter = name.name, ["s", "\\sigma", "s_{x}", "s_{n}", "s_{n-1}", "\\sigma_{x}", "\\sigma_{n}"].contains(letter), ["\\overline{x}", "\\bar{x}", "\\mu"].contains(where: { before.scope.values[$0] != nil }), let terms = Self.data(before, line) else { return [] }
        let n = terms.count, mean = tidy(.sum(terms) / Expr(n)), squares = tidy(.sum(terms.map { .power($0 - mean, .two) })), sizes = Expr.sum(terms.map { .function(.abs, $0 - mean) })
        // With a mean from above that was wrong
        let own = ["\\overline{x}", "\\bar{x}", "\\mu"].lazyCompactMap { before.ownValues[$0] }.first.map { old -> [KnownValue] in
            [n, n - 1].map { count in
                let variance = Expr.sum(terms.map { .power($0 - old.value, .two) }) / Expr(count)
                return KnownValue(right: isSquare ? variance : .sqrt(variance), fault: old.line)
            }
        } ?? []
        return own + [n, n - 1].map { count in
            let variance = tidy(squares / Expr(count))
            if isSquare { return KnownValue(right: variance, slips: [.init(squares, .probability, "Divide the sum of the squares by the number of values as well."), .init(tidy(sizes / Expr(count)), .probability, "Square each difference from the mean before you add them."), .init(.sqrt(variance), .probability, "This is the root already: $\(letter)$, not its square.")]) }
            return KnownValue(right: .sqrt(variance), slips: [.init(variance, .probability, "The root is missing: this is $\(letter)^{2}$, and $\(letter)$ is its root."), .init(.sqrt(squares), .probability, "Divide the sum of the squares by the number of values before you take the root.")])
        }
    }
}
