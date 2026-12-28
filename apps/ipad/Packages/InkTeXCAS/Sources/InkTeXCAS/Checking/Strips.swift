import Foundation

/// An area worked out in strips: `\int_{0}^{1}x^{2}\,dx \approx \frac{1}{4}\left(0+\frac{1}{16}+\frac{1}{4}+\frac{9}{16}\right)`.
struct Strips {
    /// Where the function is taken, and how often each value counts for a strip.
    private struct Rule {
        enum Kind { case rectangles, trapeziums, simpson }
        var kind: Kind, width: Double, places: [Double], weights: [Double]
    }

    private let f: Expr, x: String, start: Double, end: Double
    /// `\pi\cdot A` for `\pi\int_{0}^{2}x^{4}\,dx`
    private let whole: Expr
    private static let gap = "strips"

    /// `nil` if `area` has no single integral with numbers as its bounds in it.
    init?(_ area: Expr) {
        var integrals: [Expr] = []
        area.visit { if case .integral = $0 { integrals.append($0) } }
        guard integrals.count == 1, case .integral(let f, let x, let from?, let to?) = integrals[0], f.variables.isSubset(of: [x]), !f.usesCalculus, !f.hasUnknownFunction else { return nil }
        (self.f, self.x, start, end) = (f, x, from.number(), to.number())
        whole = area.map { $0 == integrals[0] ? .variable(Self.gap) : $0 }
        guard start.isFinite, end.isFinite, start != end, whole.variables == [Self.gap] else { return nil }
    }

    private func height(_ place: Double) -> Double { f.number([x: place]) }

    private func rules(_ n: Int) -> [Rule] {
        let width = (end - start) / Double(n), edges = (0...n).map { start + Double($0) * width }, ones = [Double](repeating: 1, count: n)
        var all = [Array(edges.dropLast()), Array(edges.dropFirst()), edges.dropLast().map { $0 + width / 2 }].map { Rule(kind: .rectangles, width: width, places: $0, weights: ones) }
        let isEnd = edges.indices.map { $0 == 0 || $0 == n }
        all.append(Rule(kind: .trapeziums, width: width, places: edges, weights: isEnd.map { $0 ? 0.5 : 1 }))
        if n % 2 == 0 { all.append(Rule(kind: .simpson, width: width, places: edges, weights: edges.indices.map { isEnd[$0] ? 1.0 / 3 : $0 % 2 == 1 ? 4.0 / 3 : 2.0 / 3 })) }
        return all
    }

    private func value(_ rule: Rule) -> Double { whole.number([Self.gap: zip(rule.places, rule.weights).reduce(0) { $0 + $1.1 * height($1.0) } * rule.width]) }

    /// Whether one of the rules gives `value` with at most `most` strips.
    func has(_ value: Double, within error: Double, most: Int) -> Bool {
        (1...most).contains { n in rules(n).contains { abs(self.value($0) - value) <= error + 1e-9 * max(1, abs(value)) } }
    }

    /// `1-\frac{1}{3}+\frac{1}{10}` for `\int_{0}^{1}e^{-x^{2}}\,dx`
    func isClose(_ value: Double) -> Bool { rules(40).last.map { Self.isNear(value, self.value($0)) } ?? false }

    /// `\frac{1}{4}(\frac{1}{16}+\frac{1}{4}+\frac{9}{16}+1)`: the numbers in the brackets, and the one in front of them.
    struct Sum {
        let values: [Double], front: Double

        init?(_ e: Expr) {
            var values: [Double] = [], sum = Expr.zero
            e.visit { node in
                if case .product = node { return }
                let all = Self.parts(node)
                if all.count > values.count { (values, sum) = (all, node) }
            }
            guard values.count > 1 else { return nil }
            let outside = e.map { $0 == sum ? .variable(Strips.gap) : $0 }, front = outside.number([Strips.gap: 1])
            guard front.isFinite, front != 0, abs(outside.number([Strips.gap: 2]) - 2 * front) < 1e-9 * abs(front) else { return nil }
            (self.values, self.front) = (values, front)
        }

        /// `2\cdot 3` and `2\cdot 5` for `2(3+5)`, 1, 4 and 9 for `\sum_{i=1}^{3}i^{2}`
        private static func parts(_ term: Expr) -> [Double] {
            switch term {
            case .sum(let terms): return terms.flatMap(parts)
            case .series(let a, let i, let from, let to, false):
                guard let first = from.int, let last = to.int, first < last, last - first < 40 else { return [term.number()] }
                return (first...last).map { a.number([i: Double($0)]) }
            case .product(let factors):
                guard let i = factors.firstIndex(where: { parts($0).count > 1 }) else { return [term.number()] }
                let rest = Expr.times(factors.indices.filter { $0 != i }.map { factors[$0] }).number()
                return parts(factors[i]).map { rest * $0 }
            default: return [term.number()]
            }
        }

        /// The values from one end to the other, also if both ends come first, `1+7.4+2(1.6+2.7+4.5)`, or if the values of Simpson's rule are sorted: `1+4(1.6+4.5)+2\cdot 2.7+7.4`.
        var orders: [[Double]] {
            guard values.count > 3 else { return [values] }
            let all = [values, [values[0]] + values.dropFirst(2) + [values[1]]]
            guard values.count % 2 == 1 else { return all }
            return all + all.map { v in v.indices.map { i in i == 0 || i == v.count - 1 ? v[i] : i % 2 == 1 ? v[(i + 1) / 2] : v[(v.count - 1 + i) / 2] } }
        }
    }

    /// How often the function value counts in each term. `nil` where the value is 0, and also the term.
    private func counts(_ values: [Double], _ places: [Double]) -> [Double?] {
        zip(values, places).map { term, place in
            let height = height(place)
            return abs(height) < 1e-9 ? abs(term) < 1e-9 ? nil : .infinity : term / height
        }
    }

    private static func isNear(_ a: Double, _ b: Double) -> Bool { abs(a - b) <= 0.02 * abs(b) }

    /// Whether the sum is written as one of the rules has it, term by term.
    func isRule(_ sum: Sum) -> Bool {
        guard case .variable = whole else { return false }
        return sum.orders.contains { values in
            (max(1, values.count - 1)...values.count).flatMap(rules).contains { rule in
                rule.places.count == values.count && zip(counts(values, rule.places), rule.weights).allSatisfy { count, weight in count.map { Self.isNear($0 * sum.front, weight * rule.width) } ?? true }
            }
        }
    }

    /// What is wrong with a sum that is nearly one of the rules.
    func slip(_ sum: Sum) -> String? {
        guard sum.values.count > 2, case .variable = whole else { return nil }
        return sum.orders.lazyCompactMap { slip($0, sum.front) }.first
    }

    private func slip(_ values: [Double], _ front: Double) -> String? {
        let n = values.count - 1, edges = rules(n), all = edges[3], width = all.width, times = counts(values, all.places).compactMap { $0 }
        func isFront(_ value: Double) -> Bool { Self.isNear(front, value) }
        if n == 2, isFront(width / 3), times.count > 1, let middle = counts(values, all.places)[1], Self.isNear(middle, 1) || Self.isNear(middle, 2) { return "In Simpson's rule the value in the middle counts four times." }
        if times.count > 1, times.allSatisfy({ Self.isNear($0, 1) }) {
            if isFront(width / 2) { return "In the trapezium rule every value but the first and the last counts twice." }
            if isFront(width / 3), n % 2 == 0 { return "In Simpson's rule the values between the ends count four times and twice in turn." }
            if isFront(width) { return "These are \(n + 1) values, but only \(n) strips. Leave out the value at one of the ends." }
        }
        if isFront(width / 3), n % 2 == 0, n > 2, times.count > 2, times.allSatisfy({ t in [1.0, 2, 4].contains { Self.isNear(t, $0) } }) { return "In Simpson's rule the values between the ends count four times and twice in turn, beginning with four." }
        for rule in edges.dropFirst(3) + rules(n + 1).prefix(3) {
            let counts = counts(values, rule.places), shares = zip(counts, rule.weights).map { count, weight in count.map { $0 / weight } }, known = shares.compactMap { $0 }
            guard known.count > 2 else { continue }
            // \frac{1}{4}(0+2\cdot \frac{1}{16}+2\cdot \frac{1}{4}+2\cdot \frac{9}{16}+1)
            if known.allSatisfy({ Self.isNear($0, known[0]) }), case let factor = front * known[0], abs(factor - rule.width) > 0.05 * abs(rule.width) {
                if rule.kind == .trapeziums, Self.isNear(factor, 2 * rule.width) { return "In the trapezium rule only half the width of a strip stands in front of the brackets." }
                return "Check the number in front of the brackets: each strip is $\(Difference.text(rule.width))$ wide."
            }
            let off = shares.indices.filter { i in shares[i].map { !Self.isNear($0 * front, rule.width) } ?? false }
            if off.count == 1, let share = shares[off[0]], abs(share * front - rule.width) > 0.05 * abs(rule.width) { return "Check the part of the sum for $\(x)=\(Difference.text(rule.places[off[0]]))$." }
        }
        return nil
    }
}

extension Judge {
    /// `\int_{0}^{2}x^{3}\,dx \approx 1\cdot (1+8)` is right although the integral is 4. `nil` if the two sides have to be compared as usual.
    mutating func inStrips(_ area: Expr, _ new: Expr, isApproximate: Bool) -> Finding? {
        guard area.contains(where: { if case .integral(_, _, _?, _?) = $0 { return true } else { return false } }) else { return nil }
        // \frac{h}{2}(1+2\cdot 3+7) below h = 0.5
        let new = new.variables.allSatisfy { state.scope.values[$0]?.variables.isEmpty == true } ? new.replacing(state.scope.values) : new
        guard new.variables.isEmpty, !new.usesCalculus, case let value = new.number(), value.isFinite,
              !identity.compare(area, new, explains: false, isApproximate: isApproximate).isEqual, let strips = Strips(area) else { return nil }
        let sum = Strips.Sum(new)
        guard isApproximate else {
            guard let sum, sum.values.count > 2, strips.isRule(sum) else { return nil }
            state.expression = Strand(written: new, line: line)
            return .correct(note: "The sum is only close to the integral, so $\\approx$ fits better than $=$ in front of it.")
        }
        var error = 0.0
        if case .decimal(_, let places) = new.unsigned.1 { error = 0.5 * pow(10, -Double(places)) } else if new.hasDecimals { error = 2e-3 * abs(value) }
        let hasValue = strips.has(value, within: error, most: sum == nil ? 10 : 40)
        guard hasValue || sum != nil || state.scope.values.values.contains(new) else { return nil }
        state.expression = Strand(written: new, line: line)
        // A number alone may come from a rule or from a slip.
        guard let sum else { return .silent }
        if strips.isRule(sum) || hasValue && error == 0 { return .correct() }
        if let slip = strips.slip(sum) { return .wrong(Mistake(.integral, slip, weight: 7)) }
        return hasValue || strips.isClose(value) ? .correct() : .silent
    }

    /// `T_{4} = \frac{1}{2}(0+1+4+9+16)` below `\int_{0}^{4}x^{2}\,dx`
    func ownStrips(_ name: Expr, _ right: Expr) -> Finding? {
        guard let name = name.name, ["T", "S", "M", "L", "R"].contains(name.first), let area = state.integration.origin, right.variables.isEmpty, !right.usesCalculus, let sum = Strips.Sum(right), let strips = Strips(area) else { return nil }
        guard [sum.values.count, sum.values.count - 1].contains(where: { name.dropFirst() == "_{\($0)}" }), !strips.isRule(sum), !strips.has(right.number(), within: 0, most: sum.values.count) else { return nil }
        return strips.slip(sum).map { .wrong(Mistake(.integral, $0, weight: 7)) }
    }
}
