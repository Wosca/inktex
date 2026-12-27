import Foundation

/// A number as it stands on the page: `-0.35`, `42`, `3.2\cdot 10^{5}`, `15\%`, `36.9^{\circ}`.
struct WrittenNumber {
    var value: Double
    /// One unit of the last digit.
    var unit: Double
    /// `nil` for an angle in degrees, whose value has a `\pi` in it.
    var exact: Rational?, unitExact: Rational?
    /// A point, a power of ten or a percent sign: every digit counts.
    var hasPoint: Bool

    init?(_ e: Expr) {
        func scaled(_ a: Expr, by factor: Rational) -> WrittenNumber? {
            guard var number = WrittenNumber(a) else { return nil }
            (number.value, number.unit) = (number.value * factor.double, number.unit * factor.magnitude.double)
            (number.exact, number.unitExact) = (number.exact.map { $0 * factor }, number.unitExact.map { $0 * factor.magnitude })
            return number
        }
        switch e {
        case .number(let value) where value.isInteger: (self.value, unit, exact, unitExact, hasPoint) = (value.double, 1, value, .one, false)
        case .decimal(let value, let places) where places >= 0: (self.value, unit, exact, unitExact, hasPoint) = (value.double, pow(10, -Double(places)), value, Rational(10).raised(to: -places), places > 0)
        case .negative(let a):
            guard let number = scaled(a, by: -1) else { return nil }
            self = number
        case .degrees(let a):
            guard var number = WrittenNumber(a) else { return nil }
            (number.value, number.unit, number.exact, number.unitExact) = (number.value * .pi / 180, number.unit * .pi / 180, nil, nil)
            self = number
        case .power(10, let n):
            guard let n = n.int, abs(n) < 300, let scale = Rational(10).raised(to: n) else { return nil }
            (value, unit, exact, unitExact, hasPoint) = (scale.double, scale.double, scale, scale, true)
        case .product(let all) where all.count == 2:
            if let factor = all[1].unitFactor {
                guard let number = scaled(all[0], by: factor) else { return nil }
                self = number
                return
            }
            guard case .power(10, _) = all[1], let scale = WrittenNumber(all[1])?.exact, var number = scaled(all[0], by: scale) else { return nil }
            number.hasPoint = true
            self = number
        default:
            guard let share = e.percentage, var number = scaled(share, by: Rational(1, 100)!) else { return nil }
            number.hasPoint = true
            self = number
        }
    }

    /// Digits that count: two for `0.35`.
    var digits: Int { value == 0 ? 1 : max(1, Int(clamped: log10(abs(value) / unit) + 1.0001)) }

    /// The unit that was rounded to if the zeros at the end only fill up: `4600` for `4567`.
    var coarseUnit: Double {
        guard !hasPoint, unit == 1, value != 0 else { return unit }
        var result = 1.0
        while value.truncatingRemainder(dividingBy: result * 10) == 0 { result *= 10 }
        return result
    }
}

/// Whether numbers on a page fit once digits have been rounded away. Numbers that were given are exact. Only those in `rough`,
/// which were rounded further up on the page, may be off by half a unit of their last digit.
enum Rounding {
    enum Fit {
        case exact, rounded
        /// The digits were dropped instead of rounded: `0.66` for two thirds.
        case cut
        /// It may be meant as rounded or as exact.
        case unclear
        case off

        var comparison: Comparison {
            switch self {
            case .exact: return .equal
            case .rounded, .cut: return .equalAfterRounding
            case .unclear: return .tooCoarse
            case .off: return .different
            }
        }
    }

    /// The value that a number on the page should have.
    struct Goal {
        var value: Double
        /// What rounding further up may have changed.
        var error = 0.0
        var exact: Rational?
        /// It has digits of its own, as in `3.14159 \approx 3.14`.
        var isWritten = false
        /// Decimals are around, so results are measured rather than exact.
        var hasDecimals = false
        /// How many digits the decimals have that it is worked out with: 2 for `75\cdot 3.2`.
        var digits: Set<Int> = []
    }

    // MARK: One number

    static func fit(_ goal: Goal, _ new: WrittenNumber, isApproximate: Bool = false) -> Fit {
        let size = abs(goal.value), error = goal.error > new.unit * 1e-9 ? goal.error : 0, noise = goal.exact != nil && new.exact != nil ? 0 : size * 1e-12
        var gap = abs(goal.value - new.value)
        if let a = goal.exact, let b = new.exact {
            if a == b { return .exact }
            gap = abs((a - b).double)
        } else if gap <= size * 1e-9 {
            return .exact
        }
        let share = gap / max(size, abs(new.value))
        // Every digit of the exact value could have been written down.
        let digits = error > 0 ? nil : goal.exact.flatMap { value in new.unitExact.flatMap { value.divided(by: $0)?.decimalPlaces } }
        let isShort = digits.map { $0 <= 3 } ?? false
        if gap <= new.unit / 2 * (1 + 1e-9) + error + noise {
            if gap > new.unit / 2 * (1 + 1e-9) + noise, error > size * 0.05 { return .unclear }
            // \frac{600000}{12} \approx 100000 for 50000 is hardly an estimate.
            if isApproximate { return share > 0.4 ? .unclear : .rounded }
            // \frac{1}{6} = 0.2 is too coarse for an equals sign.
            if new.hasPoint { return isShort && share > 0.009 || share > 0.12 ? .unclear : .rounded }
            // Whole numbers for measured values: `v = \frac{100}{9.58} = 10`
            if goal.isWritten { return share <= 0.05 ? .unclear : .off }
            if goal.exact != nil, !goal.hasDecimals { return share <= 0.01 ? .unclear : .off }
            // 4.19\cdot 60 = 251 is rounded, 1.2\cdot 0.8 = 1 may be a slip.
            if isShort { return share <= 0.01 ? .rounded : share <= 0.05 ? .unclear : .off }
            // \sqrt{51} = 7 may be a slip.
            return share <= (goal.hasDecimals ? 0.05 : 0.0105) ? .rounded : share <= 0.08 ? .unclear : .off
        }
        // t = 9950 for 9953.2: three digits count.
        if !new.hasPoint, !goal.isWritten, !isShort, new.coarseUnit > 1, gap <= new.coarseUnit / 2 + error {
            if abs(new.value) >= 100 * new.coarseUnit { return .rounded }
            if abs(new.value) >= 10 * new.coarseUnit { return .unclear }
        }
        // 75\cdot 3.2^{2} = 770: two digits, as in 3.2.
        func isRounded(to count: Int) -> Bool {
            let unit = pow(10, (log10(size) + 1e-9).rounded(.down) + 1 - Double(count))
            return count > 1 && unit > 1 && gap <= unit / 2 * (1 + 1e-9) && abs((new.value / unit).rounded() * unit - new.value) < 1e-6 * unit
        }
        if !isApproximate, !new.hasPoint, !goal.isWritten, new.coarseUnit > 1, goal.digits.contains(where: isRounded) { return .unclear }
        // 7348 \approx 7400: rounded the wrong way. 240 \approx 250 goes to the nearest fifty.
        if isApproximate, !new.hasPoint, goal.isWritten, gap < new.coarseUnit {
            let fifty = new.coarseUnit * 5
            if share > 0.4 { return .unclear }
            return gap <= new.coarseUnit / 2 || new.value.truncatingRemainder(dividingBy: fifty) == 0 && gap <= fifty / 2 ? .rounded : .off
        }
        if isApproximate, !new.hasPoint {
            if gap <= new.coarseUnit / 2 + error { return share > 0.4 ? .unclear : .rounded }
            // 151501 is no estimate for 131501.
            return share <= (abs(new.value) >= 1000 * new.coarseUnit ? 0.02 : 0.15) ? .unclear : .off
        }
        if error > new.unit * 0.05, gap <= new.unit + error * 2 { return .unclear }
        let isCut = abs(new.value) < size && gap < new.unit * (1 - 1e-9) && (new.value * goal.value > 0 || new.value == 0)
        guard isCut, share <= 0.05, !goal.isWritten else { return .off }
        if !new.hasPoint { return goal.hasDecimals || goal.exact == nil ? .unclear : .off }
        return isShort ? (share <= 0.01 ? .unclear : .off) : .cut
    }

    /// Two values without letters, of which at least one has been rounded or is wrong.
    static func compare(_ old: Expr, _ new: Expr, rough: Set<Rational> = [], isApproximate: Bool = false) -> Comparison {
        let result = plain(old, new, rough, isApproximate)
        // \pi\cdot 7^{2} = \frac{22}{7}\cdot 49
        let fraction = Expr.quotient(22, 7)
        if result == .different, old.contains(where: { $0 == .pi }), new.contains(where: { $0 == fraction }), Compare.values(old, new.replacing(part: fraction, with: .pi)) == .equal { return .equalAfterRounding }
        // Many schools calculate with \pi = 3.14.
        guard result == .different, new.hasDecimals, let other = withPlainPi(old, new, rough) else { return result }
        return other
    }

    private static func plain(_ old: Expr, _ new: Expr, _ rough: Set<Rational>, _ isApproximate: Bool) -> Comparison {
        guard let goal = goal(old, rough), let back = self.goal(new, rough) else { return .unknown }
        if let number = WrittenNumber(new) {
            // 0.\overline{3} = 0.3 leaves out the bar. 0.8\overline{3} = 0.83 is rounded as well.
            if !isApproximate, number.hasPoint, let value = old.repeating, value.cut == number.exact?.magnitude, (value.value - value.cut).double > 0.005 * value.value.double { return .different }
            let result = fit(goal, number, isApproximate: isApproximate).comparison
            // More digits again, after a rounded value
            if result == .different, let first = WrittenNumber(old), first.unit > number.unit, first.hasPoint, fit(Goal(value: number.value, hasDecimals: true), first).comparison != .different { return .tooCoarse }
            return result
        }
        if let number = WrittenNumber(old), number.hasPoint {
            let result = fit(back, number, isApproximate: isApproximate).comparison
            return result == .equalAfterRounding && goal.error == 0 ? .tooCoarse : result
        }
        let gap = abs(goal.value - back.value), size = max(abs(goal.value), abs(back.value)), share = gap / size
        if gap <= goal.error + back.error { return goal.error + back.error <= 0.02 * size ? .equalAfterRounding : .tooCoarse }
        if isApproximate {
            if let copy = rightCopy(old, new) { return copy.wrong == nil ? .equalAfterRounding : .different }
            return share <= 0.025 || isRoundedCopy(old, new) ? .equalAfterRounding : share <= 0.15 ? .tooCoarse : .different
        }
        return compare(old, new, rough: rough, names: [])
    }

    private static func goal(_ e: Expr, _ rough: Set<Rational>) -> Goal? {
        var env = Env()
        env.rough = rough
        let value = e.lanes(&env)
        guard value.v[0].isFinite else { return nil }
        // An area worked out by the numbers is not a rounded value.
        let error = value.e[0] > abs(value.v[0]) * (e.hasLongSum && !e.hasDecimals && rough.isEmpty ? 1e-6 : 1e-9) ? value.e[0] : 0
        var digits: Set<Int> = []
        if e.hasDecimals { e.visit { if case .decimal = $0, let number = WrittenNumber($0) { digits.insert(number.digits) } } }
        return Goal(value: value.v[0], error: error, exact: e.fractionValue, isWritten: WrittenNumber(e) != nil, hasDecimals: e.hasDecimals, digits: digits)
    }

    /// Two decimals of about the same size, such as `0.6666` and `0.76`: one of them must be a slip. `9.65 \approx 9.81` may also compare two values.
    static func areTwoDecimals(_ old: Expr, _ new: Expr, isApproximate: Bool = false) -> Bool {
        guard let a = old.decimalValue, let b = new.decimalValue, a * b > 0, case let share = abs(a - b) / max(abs(a), abs(b)) else { return false }
        return share <= 0.35 && (!isApproximate || share > 0.12)
    }

    /// Every number replaced by one that is easier to calculate with: `61\cdot 19 \approx 60\cdot 20`.
    private static func isRoundedCopy(_ old: Expr, _ new: Expr) -> Bool {
        if old == new { return true }
        if let number = WrittenNumber(new) { return goal(old, []).map { [.exact, .rounded].contains(fit($0, number, isApproximate: true)) } ?? false }
        let (a, b) = (old.children, new.children)
        guard a.count == b.count, !a.isEmpty, old.with(b) == new else { return false }
        return zip(a, b).allSatisfy(isRoundedCopy)
    }

    /// `50\cdot 20` for `49\cdot 21 \approx 40\cdot 20`: the copy with every number rounded the right way, and the first one that was not.
    /// `nil` if the second is no copy of the first with rounder numbers.
    static func rightCopy(_ old: Expr, _ new: Expr) -> (expr: Expr, wrong: (old: Expr, new: Expr, right: Expr)?)? {
        if old == new { return (new, nil) }
        if let a = WrittenNumber(old), let b = WrittenNumber(new) {
            let gap = abs(a.value - b.value)
            guard a.unit <= b.coarseUnit, gap < b.coarseUnit, b.coarseUnit < abs(a.value) else { return nil }
            if [.exact, .rounded].contains(fit(Goal(value: a.value, exact: a.exact, isWritten: true), b, isApproximate: true)) { return (new, nil) }
            return rounded(a.value, like: new).map { ($0, ($0 == new ? nil : (old, new, $0))) }
        }
        let (a, b) = (old.children, new.children)
        guard a.count == b.count, !a.isEmpty, old.with(b) == new else { return nil }
        var parts: [Expr] = [], wrong: (old: Expr, new: Expr, right: Expr)?
        for (x, y) in zip(a, b) {
            guard let part = rightCopy(x, y) else { return nil }
            parts.append(part.expr)
            wrong = wrong ?? part.wrong
        }
        return (new.with(parts), wrong)
    }

    /// Whether a value solves an equation, exactly or rounded: `36.9^{\circ}` for `\tan\theta = \frac{3}{4}`.
    static func solves(_ left: Expr, _ right: Expr, _ x: String, _ value: Expr) -> Bool {
        var env = Env()
        let start = value.lanes(&env).v[0]
        if Solver.holds(left, right, x, start) == true { return true }
        guard let number = WrittenNumber(value), start.isFinite else { return false }
        // The solution next to it, by Newton's method
        let step = number.unit * 1e-3, residual = left - right
        var root = start
        for _ in 0..<5 {
            var env = Env()
            env.push(x, Lanes(v: Eight(root, root - step, root + step, root, root, root, root, root), e: .zero))
            let y = residual.lanes(&env).v, slope = (y[2] - y[1]) / (2 * step)
            guard y[0].isFinite, slope.isFinite, slope != 0 else { return false }
            root -= y[0] / slope
        }
        return abs(root - start) <= number.unit && fit(Goal(value: root, hasDecimals: residual.hasDecimals), number).comparison.isEqual
    }

    /// `1.62+1.18i`: both parts are rounded, each for itself. `nil` for other shapes.
    static func compareParts(_ value: Complex, _ new: Expr) -> Comparison? {
        guard new.terms.count < 3, !new.isProductOfSums else { return nil }
        var fits: [Fit] = [], isLeft = (re: true, im: true)
        for term in new.terms {
            let (isNegative, size) = term.unsigned, rest = size.factors.filter { $0 != .i }, isImaginary = rest.count < size.factors.count
            guard isImaginary ? isLeft.im : isLeft.re, rest.count == size.factors.count - (isImaginary ? 1 : 0), let number = WrittenNumber(Expr.times(rest)) else { return nil }
            if isImaginary { isLeft.im = false } else { isLeft.re = false }
            fits.append(fit(Goal(value: (isImaginary ? value.im : value.re) * (isNegative ? -1 : 1), hasDecimals: true), number))
        }
        guard !isLeft.im, !isLeft.re || abs(value.re) < 1e-9 * value.size else { return isLeft.im ? nil : .different }
        return fits.contains(.off) ? .different : fits.contains(.unclear) ? .tooCoarse : .equalAfterRounding
    }

    // MARK: Several numbers

    /// `15\tan 40^{\circ} = 15\cdot 0.839`: a new number is fine if it is the rounded value of something above. Letters have the values of `sample`.
    static func compare(_ old: Expr, _ new: Expr, rough: Set<Rational>, names: Set<String>, at sample: Env = Env()) -> Comparison {
        func values(_ e: Expr, _ rough: Set<Rational>) -> Lanes {
            var env = sample
            env.rough = rough
            return e.lanes(&env)
        }
        /// The largest gap, as a share of what rounding explains, and that as a share of all values together.
        func measure(_ a: Expr, _ b: Expr, _ rough: Set<Rational>) -> (gap: Double, blur: Double)? {
            let (p, q) = (values(a, rough), values(b, rough))
            var gap = 0.0, blur = 0.0, total = 0.0
            for i in 0..<8 where p.v[i].isFinite && q.v[i].isFinite {
                let size = max(abs(p.v[i]), abs(q.v[i])), allowed = p.e[i] + q.e[i] + size * 1e-9 + 1e-300
                (gap, blur, total) = (max(gap, abs(p.v[i] - q.v[i]) / allowed), blur + allowed, total + size)
            }
            return blur == 0 ? nil : (gap, blur / max(total, 1e-300))
        }
        let (restored, open) = restored(new, from: old)
        guard let strict = measure(old, restored, rough) else { return .unknown }
        if strict.gap <= 1 { return strict.blur <= 0.03 ? .equalAfterRounding : .tooCoarse }
        if variants(restored, from: old).contains(where: { measure(old, $0, rough).map { $0.gap <= 1 } == true }) { return .equalAfterRounding }
        // The other way round: 0.333x written as a third of x
        let isExact = new.decimals.isSubset(of: old.decimals)
        let fresh = !open.isEmpty ? open : isExact ? old.decimals.subtracting(new.decimals).filter { ($0.decimalPlaces ?? 0) > 1 } : []
        guard !fresh.isEmpty, let loose = measure(old, restored, rough.union(fresh)) else { return strict.gap <= 1.5 && strict.blur > 1e-6 ? .tooCoarse : .different }
        // 1.12\cdot 281 for 313.6: with so few digits there was nothing to round.
        if loose.gap <= 1, names.isEmpty, WrittenNumber(old) == nil, let p = old.fractionValue?.decimalPlaces, p <= 3, new.fractionValue?.decimalPlaces != nil { return .tooCoarse }
        if loose.gap <= 1 { return loose.blur <= (names.isEmpty ? 0.01 : 0.025) && !open.isEmpty ? .equalAfterRounding : .tooCoarse }
        return loose.gap <= 1.2 ? .tooCoarse : .different
    }

    /// The new expression with exact values in place of numbers that were rounded in this step, and the decimals that come from nowhere.
    static func restored(_ new: Expr, from old: Expr) -> (expr: Expr, open: Set<Rational>) { restored(new, from: [old]) }

    static func restored(_ new: Expr, from old: [Expr]) -> (expr: Expr, open: Set<Rational>) {
        let known = old.reduce(into: Set<Rational>()) { $0.formUnion($1.writtenNumbers) }
        guard !new.writtenNumbers.isSubset(of: known) else { return (new, []) }
        var sources: [(goal: Goal, expr: Expr)]?
        var open: Set<Rational> = []
        // In (10^{6}-1)^{2} = 10^{12}+1 the 10^{12} is not the rounded value of the left side.
        let isSum = new.terms.count > 1
        func walk(_ e: Expr) -> Expr {
            if let number = WrittenNumber(e) {
                let digits = e.writtenNumbers.subtracting(known)
                // Small whole numbers are no rounded values.
                guard !digits.isEmpty, number.hasPoint || abs(number.value) >= 10 else { return e }
                if sources == nil { sources = old.flatMap { e in e.constantParts.filter { !isSum || $0 != e } }.compactMap { part in goal(part, []).map { ($0, part) } } }
                var best: Expr?, isNear = false
                for source in sources! {
                    switch fit(source.goal, number) {
                    case .exact: return e
                    case .rounded, .cut: best = best ?? source.expr
                    case .unclear: break
                    // 1.42 for \sqrt{2} is wrong, not a number of its own.
                    case .off: isNear = isNear || !source.goal.isWritten && abs(source.goal.value - number.value) <= number.unit * 1.5 && number.digits > 1
                    }
                }
                if let best { return best }
                if isNear { return e }
                if number.hasPoint { open.formUnion(digits.filter { !$0.isInteger }) }
                return e
            }
            let children = e.children
            return children.isEmpty ? e : e.with(children.map(walk))
        }
        let result = walk(new)
        return (result, open)
    }

    /// `\frac{24.5}{24.5}` for `\frac{24.5}{0.0821\cdot 298}`: a rounded value may look like a number that was there already.
    private static func variants(_ new: Expr, from old: Expr) -> [Expr] {
        func count(_ e: Expr, _ value: Rational) -> Int {
            var n = 0
            e.visit { if case .decimal(value, _) = $0 { n += 1 } }
            return n
        }
        var result: [Expr] = []
        for value in new.decimals.intersection(old.decimals) {
            let all = count(new, value)
            guard all > count(old, value), all < 5, let number = WrittenNumber(.decimal(value, places: value.decimalPlaces ?? 0)),
                  let source = old.constantParts.first(where: { part in goal(part, []).map { fit($0, number) == .rounded } == true }) else { continue }
            for k in 0..<all {
                var n = -1
                result.append(new.map { node in
                    guard case .decimal(value, _) = node else { return node }
                    n += 1
                    return n == k ? source : node
                })
            }
        }
        return result
    }

    /// Decimals and larger whole numbers that were not there before.
    static func newNumbers(_ old: [Expr], _ new: [Expr]) -> Set<Rational> {
        let known = old.reduce(into: Set<Rational>()) { $0.formUnion($1.writtenNumbers) }
        return new.reduce(into: Set<Rational>()) { $0.formUnion($1.writtenNumbers) }.subtracting(known)
    }

    // MARK: Pi

    private static let plainPi: [(text: String, value: Expr)] = [
        ("3.14", .decimal(Rational(314, 100)!, places: 2)), ("\\frac{22}{7}", .quotient(22, 7)), ("3.142", .decimal(Rational(3142, 1000)!, places: 3)), ("3.1416", .decimal(Rational(31416, 10000)!, places: 4)),
    ]

    private static func withPlainPi(_ old: Expr, _ new: Expr, _ rough: Set<Rational>) -> Comparison? {
        guard old.contains(where: { $0 == .pi }), !old.contains(where: { if case .function = $0 { return true } else { return false } }), WrittenNumber(new) != nil else { return nil }
        for (_, value) in plainPi where plain(old.replacing(part: .pi, with: value), new, rough, false).isEqual { return .equalAfterRounding }
        return nil
    }

    // MARK: Remarks

    static let cutText = "is cut off."

    /// Something worth knowing about a result that is right, but for the way it was rounded.
    static func remark(_ old: Expr, _ new: Expr, rough: Set<Rational> = []) -> String? {
        guard old.variables.isEmpty else { return nil }
        guard let number = WrittenNumber(new) else { return new.hasDecimals ? onlyChange(old, new).flatMap { remark($0, $1, rough: rough) } : nil }
        guard let goal = goal(old, rough) else { return nil }
        if let note = roundedDown(old, goal, new, number) { return note }
        guard new.hasDecimals || new.unsigned.1.percentage != nil else { return nil }
        switch fit(goal, number) {
        case .cut: return rounded(goal.value, like: new).map { "\(new.inline) \(cutText) Rounded, it is \($0.inline)." }
        case .off:
            guard let pi = plainPi.first(where: { plain(old.replacing(part: .pi, with: $0.value), new, rough, false).isEqual }), old.contains(where: { $0 == .pi }) else { return nil }
            return "This uses $\\pi\\approx \(pi.text)$."
        default: return nil
        }
    }

    /// `1.03^{5}` and `1.15` in `1000\cdot 1.03^{5} = 1000\cdot 1.15`, where everything else is the same
    private static func onlyChange(_ old: Expr, _ new: Expr) -> (Expr, Expr)? {
        func rest(_ all: [Expr], without other: [Expr]) -> [Expr] {
            var other = other
            return all.filter { e in
                guard let i = other.firstIndex(of: e) else { return true }
                other.remove(at: i)
                return false
            }
        }
        switch (old, new) {
        case (.product(let a), .product(let b)):
            let gone = rest(a, without: b), added = rest(b, without: a)
            return added.count == 1 && !gone.isEmpty && gone.count < a.count ? (.times(gone), added[0]) : nil
        case (.sum(let a), .sum(let b)):
            let gone = rest(a, without: b), added = rest(b, without: a)
            return added.count == 1 && !gone.isEmpty && gone.count < a.count ? (.total(gone), added[0]) : nil
        default:
            let (a, b) = (old.children, new.children)
            guard a.count == b.count, old.with(b) == new else { return nil }
            let changed = zip(a, b).filter { $0 != $1 }
            return changed.count == 1 ? changed[0] : nil
        }
    }

    /// `2.345 \approx 2.34` and `\frac{1}{8} \approx 0.12`. The other way is in use as well, so this is only a remark.
    private static func roundedDown(_ old: Expr, _ goal: Goal, _ new: Expr, _ number: WrittenNumber) -> String? {
        guard goal.error == 0, let value = goal.exact, let written = number.exact, let unit = number.unitExact, written.double > 0, (value - written) * 2 == unit else { return nil }
        let right: Expr
        switch new {
        case .decimal(_, let places): right = .decimal(written + unit, places: places)
        case .number where goal.isWritten && old.hasDecimals: right = .number(written + unit)
        default:
            // \frac{3}{8} \approx 37\%
            guard let share = new.percentage, let last = WrittenNumber(share)?.exact, let step = WrittenNumber(share)?.unitExact else { return nil }
            if case .decimal(_, let places) = share { right = .percent(.decimal(last + step, places: places)) } else { right = .percent(.number(last + step)) }
        }
        return "A $5$ at the end is usually rounded up" + (goal.isWritten ? ": \(old.inline) becomes \(right.inline)." : ", which gives \(right.inline).")
    }

    /// A value with as many digits as another number has.
    static func rounded(_ value: Double, like other: Expr) -> Expr? {
        switch other {
        case .negative(let a): return rounded(-value, like: a)?.negated
        case .number:
            guard let unit = WrittenNumber(other)?.coarseUnit, abs(value) < 1e15 else { return nil }
            return Expr(Int(clamped: (value / unit).rounded() * unit))
        case .decimal(_, let places):
            guard value >= 0, places < 15, let near = Rational(value, places: places) else { return nil }
            return .decimal(near, places: places)
        case .degrees(let a): return rounded(value * 180 / .pi, like: a).map(Expr.degrees)
        case .product(let all) where all.count == 2:
            guard value != 0, let number = WrittenNumber(other) else { return nil }
            let places = max(0, number.digits - 1), power = Int(clamped: log10(abs(value)).rounded(.down)), front = abs(value) / pow(10, Double(power))
            guard let near = Rational(front, places: places) else { return nil }
            let result = Expr.product([places == 0 ? .number(near) : .decimal(near, places: places), .power(10, Expr(power))])
            return value < 0 ? .negative(result) : result
        default: return other.percentage.flatMap { rounded(value * 100, like: $0) }.map(Expr.percent)
        }
    }
}

extension Expr {
    /// A written number in another unit: `13.4\text{ m/s}` counted in `km/h`. The digits stay as they are.
    static func measured(_ number: Expr, by factor: Rational) -> Expr { .product([number, .power(.decimal(factor, places: -1), .one)]) }
    /// The factor behind such a number.
    var unitFactor: Rational? { if case .power(.decimal(let factor, places: -1), .one) = self { return factor } else { return nil } }

    var withoutUnitFactor: Expr { if case .product(let all) = self, all.count == 2, all[1].unitFactor != nil { return all[0] } else { return self } }

    /// `15\%` is kept apart from the fraction by its denominator `10^{2}`.
    static func percent(_ share: Expr) -> Expr {
        let (isNegative, size) = share.unsigned
        return isNegative ? .negative(.percent(size)) : .quotient(share, .power(10, 2))
    }
    /// The `15` of `15\%`.
    var percentage: Expr? { if case .quotient(let share, .power(10, 2)) = self { return share } else { return nil } }

    /// The value of a number with a point, also of one that repeats.
    var decimalValue: Double? {
        if let number = WrittenNumber(self) { return number.hasPoint ? number.value : nil }
        return repeating.map { unsigned.isNegative ? -$0.value.double : $0.value.double }
    }

    /// `0.\overline{12}`, and what is left without the bar: `0.12`. The digits up to the end of the first period.
    var repeating: (value: Rational, cut: Rational)? {
        guard case .number(let value) = unsigned.1, !value.isInteger, value.decimalPlaces == nil, let size = Int(value.bottom.description), size < 1_000_000 else { return nil }
        var rest = size, twos = 0, fives = 0
        while rest % 2 == 0 { (rest, twos) = (rest / 2, twos + 1) }
        while rest % 5 == 0 { (rest, fives) = (rest / 5, fives + 1) }
        guard let period = (1...6).first(where: { n in (0..<n).reduce(1) { power, _ in power * 10 % rest } == 1 }), let scale = Rational(10).raised(to: max(twos, fives) + period) else { return nil }
        return (value.magnitude, Rational((value.magnitude * scale).floor) * scale.inverse!)
    }

    /// Whole numbers from ten on and all decimals.
    var writtenNumbers: Set<Rational> {
        var result: Set<Rational> = []
        visit {
            switch $0 {
            case .decimal(let value, let places) where places >= 0: result.insert(value)
            case .number(let value) where value.isInteger && value.magnitude >= 10: result.insert(value)
            default: break
            }
        }
        return result
    }

    /// All numbers with a point.
    var decimals: Set<Rational> {
        var result: Set<Rational> = []
        visit { if case .decimal(let value, let places) = $0, places > 0 { result.insert(value) } }
        return result
    }

    /// Everything in an expression that has a value of its own: `\frac{2}{7}` in `\frac{2}{7}x`, and `6\pi` in `2\cdot 3\pi r`.
    var constantParts: [Expr] {
        var result: [Expr] = []
        func walk(_ e: Expr) {
            if e.children.isEmpty { return }
            if e.variables.isEmpty, !e.hasMatrix {
                result.append(e)
            } else if case .product(let all) = e {
                let numbers = all.filter { $0.variables.isEmpty && !$0.hasMatrix }
                if numbers.count > 1 { result.append(.product(numbers)) }
            } else if case .sum(let all) = e {
                let numbers = all.filter { $0.variables.isEmpty && !$0.hasMatrix }
                if numbers.count > 1 { result.append(.sum(numbers)) }
            }
            e.children.forEach(walk)
        }
        walk(self)
        return result
    }

    /// The exact value of a calculation with whole numbers, fractions and decimals, or `nil` if it is irrational or too long.
    var fractionValue: Rational? {
        func limited(_ value: Rational?) -> Rational? { value.flatMap { $0.bitWidth <= 2000 ? $0 : nil } }
        switch self {
        case .number(let value), .decimal(let value, _): return value
        case .negative(let a): return a.fractionValue.map { -$0 }
        case .sum(let all):
            var result = Rational.zero
            for term in all {
                guard let value = term.fractionValue, let next = limited(result + value) else { return nil }
                result = next
            }
            return result
        case .product(let all):
            var result = Rational.one
            for factor in all {
                guard let value = factor.fractionValue, let next = limited(result * value) else { return nil }
                result = next
            }
            return result
        case .quotient(let a, let b):
            guard let a = a.fractionValue, let b = b.fractionValue else { return nil }
            return a.divided(by: b)
        case .power(let a, let n):
            guard let n = n.fractionValue?.int, abs(n) <= 400, let a = a.fractionValue, a.bitWidth * abs(n) <= 4000 else { return nil }
            return limited(a.raised(to: n))
        case .root(let a, let index):
            guard let n = index.int, n > 0, n < 20, let a = a.fractionValue else { return nil }
            return a.root(n)
        case .function(.factorial, let a):
            guard let n = a.fractionValue?.int, n >= 0, n <= 100 else { return nil }
            return n < 2 ? .one : Rational((2...n).reduce(BigInt(1)) { $0 * BigInt($1) })
        case .function(.abs, let a): return a.fractionValue?.magnitude
        case .binomial(let a, let b):
            guard let n = a.fractionValue?.int, let k = b.fractionValue?.int, k >= 0, k <= n, n <= 1000 else { return nil }
            var result = Rational.one
            for j in 0..<min(k, n - k) { result = result * Rational(n - j, j + 1)! }
            return result
        default: return nil
        }
    }
}
