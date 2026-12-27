import Foundation

/// What to say about digits and percent signs that do not fit the calculation before them.
extension Calculation {
    /// `\frac{3}{4} = 0.75\%` and `15\%\cdot 80 = 12\%`
    func percentage(_ old: Expr, _ new: Expr) -> Mistake? {
        guard old.variables.isEmpty, let share = new.unsigned.1.percentage, WrittenNumber(share) != nil else { return nil }
        var env = Env()
        let p = old.lanes(&env).v[0], q = new.lanes(&env).v[0]
        guard p.isFinite, abs(q * 100 - p) <= 1e-9 * abs(p) || Compare.values(old, new.unsigned.isNegative ? share.negated : share).isEqual else { return nil }
        let meaning = "$\(Expr.percent(share).latex)$ means $\(Difference.text(abs(q), significant: 6))$."
        if old.isAmount { return Mistake(.percentage, meaning + " Leave out the per cent sign here.", weight: 5) }
        let right = Difference.text(p * 100, significant: 5), isShort = old.size(limit: 24) < 20
        // 20\%+30\% = 0.5\%
        if old.contains(where: { $0.percentage != nil }) { return Mistake(.percentage, meaning + " \(isShort ? old.inline : "The value before") is $\(Difference.text(p, significant: 5))$, and that is $\(right)\\%$.", weight: 5) }
        return Mistake(.percentage, meaning + " To write \(isShort ? old.inline : "a number") in per cent, multiply it by $100$" + (isShort ? ": it is $\(right)\\%$." : "."), weight: 5)
    }

    /// `15\%\cdot 80 = 5.33`, which is `80:15`, and `20\%\cdot 50 = 40`, which is what is left.
    func shareOf(_ old: Expr, _ new: Expr, _ q: Double) -> Mistake? {
        guard case .product(let all) = old, all.count == 2, let i = all.firstIndex(where: { $0.percentage != nil }), let share = all[i].percentage, case let whole = all[1 - i], whole.percentage == nil, let n = whole.fractionValue?.double, let s = share.fractionValue?.double, n > 0, s > 0 else { return nil }
        func isMeant(_ value: Double) -> Bool { abs(q - value) <= 1e-9 * abs(value) || WrittenNumber(new).map { [.exact, .rounded].contains(Rounding.fit(.init(value: value, hasDecimals: true), $0)) } == true }
        let name = Expr.percent(share).inline, result = new.steps == 0 ? new.inline : "This"
        if isMeant(n / s) { return Mistake(.arithmetic, "\(name) means $\\frac{\(share.latex)}{100}$, so multiply by $\(Difference.text(s / 100, significant: 6))$. Do not divide by \(share.inline).", weight: 5) }
        if isMeant(n * (1 - s / 100)) { return Mistake(.arithmetic, "\(result) is what is left when \(name) of \(whole.inline) is taken away. Here the share itself is asked for.", weight: 5) }
        if isMeant(n * (1 + s / 100)) { return Mistake(.arithmetic, "\(result) is \(whole.inline) with \(name) added. Here only the share itself is asked for.", weight: 5) }
        if isMeant(n - s) || isMeant(n + s) { return Mistake(.arithmetic, "\(name) is not the number \(share.inline), but a part of \(whole.inline): multiply by $\(Difference.text(s / 100, significant: 6))$.", weight: 5) }
        return nil
    }

    /// `\sqrt{2} = 1.42` and `3.14159 \approx 3.15`: only the last digit is wrong.
    func rounding(_ old: Expr, _ new: Expr) -> Diagnosis? {
        var env = Env()
        guard old.variables.isEmpty, new.variables.isEmpty, !old.isComplex, case let p = old.lanes(&env).v[0], p.isFinite else { return nil }
        if let right = Rounding.rightCopy(old, new), let wrong = right.wrong, WrittenNumber(old) == nil {
            return Diagnosis(mistake: Mistake(.rounding, "Rounded like this, \(wrong.old.inline) becomes \(wrong.right.inline), not \(wrong.new.inline).", weight: 5), correction: "\\approx " + right.expr.latex)
        }
        guard let mistake = rounding(old, new, p) else { return nil }
        return Diagnosis(mistake: mistake, correction: Rounding.rounded(p, like: new).map { "\\approx " + $0.latex })
    }

    private func rounding(_ old: Expr, _ new: Expr, _ p: Double) -> Mistake? {
        if old == .pi, let number = WrittenNumber(new), abs(p - number.value) < 0.5 { return Mistake(.rounding, "Check the digits: $\\pi$ is about $3.14$.", weight: 3) }
        guard let number = WrittenNumber(new), number.hasPoint || WrittenNumber(old) != nil, case let unit = number.coarseUnit, abs(p - number.value) < unit * 1.5, unit < abs(p) else { return nil }
        // A short exact value has nothing to be rounded.
        guard old.fractionValue.map({ $0.decimalPlaces.map { $0 > 6 } ?? true }) ?? true || WrittenNumber(old) != nil, let right = Rounding.rounded(p, like: new), right != new else { return nil }
        guard WrittenNumber(old) != nil else {
            let value = new.unsigned.1.isDegrees ? "\(Difference.text(p * 180 / .pi, significant: number.digits + 2))^{\\circ}" : new.unsigned.1.percentage != nil ? "\(Difference.text(p * 100, significant: number.digits + 2))\\%" : Difference.text(p, significant: number.digits + 2)
            if value == right.latex { return Mistake(.arithmetic, "\(old.size(limit: 40) < 40 ? old.inline : "The value before") is $\(value)$, not \(new.inline).", weight: 3) }
            return Mistake(.rounding, "\(old.size(limit: 40) < 40 ? old.inline : "The value before") is about $\(value)$, which rounds to \(right.inline).", weight: 3)
        }
        let size = abs(p) / unit, next = Int(clamped: (size - (size + 1e-9).rounded(.down)) * 10 + 1e-6)
        // 20\% = 0.3: all digits are there.
        guard abs(size - size.rounded()) > 1e-6 else { return nil }
        return Mistake(.rounding, "The next digit is $\(next)$, so round \(p < 0 ? "to" : next >= 5 ? "up:" : "down:") \(right.inline).", weight: 3)
    }

    /// `0.6666 \approx 0.76`: two digits changed places. Other digits may be those of another value, as in `9.65 \approx 9.81`.
    func wrongDigits(_ old: Expr, _ new: Expr) -> Diagnosis? {
        guard let p = old.decimalValue, let number = WrittenNumber(new), number.hasPoint else { return nil }
        // 0.00456 \approx 0.046. A hundred times as much may be a percentage, a thousand times another unit.
        if [0.1, 10].contains(where: { Rounding.fit(.init(value: p * $0, hasDecimals: true), number, isApproximate: true).comparison.isEqual }) {
            return Diagnosis(mistake: Mistake(.rounding, "The digits are right, but the decimal point is in the wrong place.", weight: 3), correction: "\\approx " + Difference.text(p, significant: number.digits))
        }
        guard Rounding.areTwoDecimals(old, new), number.unit < abs(p), let right = Rounding.rounded(p, like: new), right != new, right.latex.sorted() == new.latex.sorted() else { return nil }
        let hint = old.latex.hasPrefix(right.latex) ? "Check the digits: \(right.inline) has become \(new.inline)." : "\(old.inline) rounds to \(right.inline), not \(new.inline)."
        return Diagnosis(mistake: Mistake(.rounding, hint, weight: 3), correction: "\\approx " + right.latex)
    }

    /// `0.\overline{12} = \frac{12}{100}`
    func withoutBar(_ old: Expr, _ new: Expr) -> Mistake? {
        guard let (value, cut) = old.repeating, let written = new.fractionValue?.magnitude, written == cut, written < value else { return nil }
        return Mistake(.arithmetic, "The bar means that the digits repeat without end, so \(new.inline) is not the whole number yet.", weight: 5)
    }

    /// `\frac{1}{6} = 0.\overline{16}`
    func misplacedBar(_ old: Expr, _ new: Expr) -> Diagnosis? {
        guard let value = old.fractionValue, case .number(let written) = new.unsigned.1, !written.isInteger, let right = value.repeatingDigits, let other = written.repeatingDigits, value.isNegative == new.unsigned.isNegative, right != other else { return nil }
        let isMoved = right.filter(\.isNumber) == other.filter(\.isNumber), correction = (value.isNegative ? "-" : "") + right
        return Diagnosis(mistake: Mistake(.arithmetic, isMoved ? "The bar goes over the digits that repeat, and only over those: $\(correction)$." : "Divide again: \(old.inline) is $\(correction)$.", weight: 5), correction: correction)
    }

    /// `0.1\overline{6} = \frac{16}{99}`
    func barAsFraction(_ old: Expr, _ new: Expr) -> Diagnosis? {
        guard let (value, _) = old.repeating, case .quotient(let above, let below) = new.unsigned.1, above.int != nil, let size = below.int, size > 1, let written = new.fractionValue?.magnitude, written != value else { return nil }
        let right = Expr(old.unsigned.isNegative ? -value : value).neat, correction = "\\frac{\(value.top)}{\(value.bottom)}"
        // The denominator of the longest form: 9 for every digit that repeats, 0 for every digit before them.
        guard let (period, before) = value.period else { return nil }
        let scale = (Rational.ten(period) - 1) * Rational.ten(before), whole = (value * Rational(Rational.ten(period + before))).floor, start = (value * Rational(Rational.ten(before))).floor
        let digits = "\(period == 1 ? "One digit repeats" : "\(period) digits repeat")\(before == 0 ? "" : ", after \(before == 1 ? "one that does not" : "\(before) that do not")")"
        let top = before == 0 && start.description == "0" ? "\(whole)" : "\(whole)-\(start)"
        return Diagnosis(mistake: Mistake(.arithmetic, "\(digits): the fraction is $\\frac{\(top)}{\(scale)}$.", weight: 5), correction: (old.unsigned.isNegative ? "-" : "") + correction, right: right)
    }
}

extension Difference {
    static func text(_ value: Double, significant digits: Int) -> String {
        guard value != 0, value.isFinite else { return "0" }
        let power = Int(clamped: log10(abs(value)).rounded(.down))
        if power < -3 || power > 8 { return scientific(value, digits) }
        return text(value, max(0, digits - 1 - power))
    }

    /// `3.32\cdot 10^{-19}`
    private static func scientific(_ value: Double, _ digits: Int) -> String {
        var power = Int(clamped: log10(abs(value)).rounded(.down)), front = value / pow(10, Double(power))
        if abs(front) >= 10 - 0.5 * pow(10, 1 - Double(digits)) { (power, front) = (power + 1, front / 10) }
        return text(front, max(0, digits - 1)) + "\\cdot 10^{\(power)}"
    }

    static func text(_ value: Double, _ places: Int = 3) -> String {
        if value == value.rounded(), abs(value) < 1e12 { return String(Int(value)) }
        if abs(value) < 0.5 * pow(10, -Double(places)) || abs(value) >= 1e12 { return abs(value) < 1e-300 ? "0" : scientific(value, 3) }
        var text = String(format: "%.\(places)f", value)
        while text.hasSuffix("0") { text.removeLast() }
        if text.hasSuffix(".") { text.removeLast() }
        return text == "-0" ? "0" : text
    }
}

extension Algebra {
    /// `5` for `|3-4i|`, `\frac{3\pi}{4}` for `\arg(-1+i)` and `\sqrt{2}+\sqrt{2}i` for `2e^{i\frac{\pi}{4}}`; `nil` without a short exact form.
    func complexValue(_ e: Expr) -> Expr? {
        /// `\sqrt{2}+\sqrt{2}i` instead of `\sqrt{2}i+\sqrt{2}`
        func ordered(_ e: Expr) -> Expr {
            if case .quotient(let a, let b) = e { return .quotient(ordered(a), b) }
            let all = e.terms
            guard all.count == 2, all[0].isComplex, !all[1].isComplex, !all[1].unsigned.isNegative else { return e }
            return .total([all[1], all[0]])
        }
        if let f = form(e), case let right = expr(f), right.isPlainComplex { return ordered(right) }
        guard e.variables.isEmpty, case let value = e.complex([:]), value.isFinite else { return nil }
        func whole(_ x: Double) -> Int? { abs(x - x.rounded()) < 1e-9 && abs(x) < 1e6 ? Int(clamped: x.rounded()) : nil }
        func neat(_ e: Expr) -> Expr? { form(e).map(expr) }
        switch e.unsigned.1 {
        case .function(.arg, _): return whole(value.re * 12 / .pi).flatMap { neat(.multiply([Expr(Rational($0, 12)!), .pi])) }
        case .function(.abs, _):
            guard let square = whole(value.re * value.re), let root = neat(.root(Expr(square), index: 2)) else { return nil }
            return value.re < 0 ? root.negated : root
        default:
            guard let re = whole(value.re), let im = whole(value.im) else { return nil }
            return neat(.add([Expr(re), .multiply([Expr(im), .constant(.i)])]))
        }
    }
}

extension Expr {
    /// `3-4i` or `\frac{1}{2}+\sqrt{3}i`, where nothing is left to work out.
    fileprivate var isPlainComplex: Bool {
        let all = terms
        return all.count <= 2 && all.allSatisfy { term in
            term.unsigned.1.factors.allSatisfy { factor in
                switch factor {
                case .number, .decimal, .constant(.i), .constant(.pi): return true
                case .root(let a, let n): return a.rational != nil && n.int != nil
                case .quotient(let a, let b): return a.isPlainComplex && b.rational != nil
                default: return false
                }
            }
        }
    }

    /// A share of something, such as `15\%\cdot 80`, and no share by itself, such as `20\%+30\%`. Without a percent sign, a number from 5 on.
    var isAmount: Bool {
        guard variables.isEmpty else { return false }
        func isShare(_ e: Expr) -> Bool {
            switch e {
            case .quotient(let a, let b): return e.percentage != nil || isShare(a) && !isShare(b)
            case .negative(let a), .power(let a, _): return isShare(a)
            case .sum(let all), .product(let all): return all.allSatisfy(isShare)
            default: return false
            }
        }
        var env = Env()
        let size = abs(lanes(&env).v[0])
        return contains { $0.percentage != nil } ? size > 1 && !isShare(self) : size > 5
    }

    var isDegrees: Bool { if case .degrees = self { return true } else { return false } }
}
