import Foundation

/// Angles in degrees, minutes and seconds: `30^{\circ}15' = 30.25^{\circ}`, `90^{\circ}-32^{\circ}40' = 57^{\circ}20'`.
struct AngleMinutes {
    /// What the page has to remember for a line that starts with `=`.
    struct Page: Equatable {
        fileprivate var degrees: Double
        /// It ended in `65^{\circ}75'`.
        fileprivate(set) var isOpen = false
    }

    private struct Angle {
        var degrees: Double?
        var minutes: Double?
        var seconds: Double?
        /// Half a step of the last digit
        var step = 0.0
        var end = 0

        var value: Double { (degrees ?? 0) + (minutes ?? 0) / 60 + (seconds ?? 0) / 3600 }
        var hasMinutes: Bool { minutes != nil || seconds != nil }
        /// Half of the smallest unit that is written
        var tolerance: Double { hasMinutes ? 0.5 / (seconds == nil ? 60 : 3600) : step }
        var isFull: Bool { degrees != nil && ((minutes ?? 0) >= 60 || (seconds ?? 0) >= 60) }

        /// `57^{\circ}20'` for a value, like this one
        func written(_ value: Double) -> String? {
            guard hasMinutes else { return Difference.text(value, step == 0 ? 3 : max(2, Int((-log10(2 * step)).rounded()))) + "^{\\circ}" }
            let size = seconds == nil ? 60.0 : 3600, all = (value * size).rounded()
            guard value >= 0, value < 1e6, abs(value * size - all) < 1e-6 else { return nil }
            let count = Int(all), minutes = seconds == nil ? count % 60 : count / 60 % 60
            return "\(count / Int(size))^{\\circ}" + (minutes > 0 || seconds != nil ? "\(minutes)'" : "") + (seconds == nil ? "" : "\(count % 60)''")
        }
    }

    /// `30^{\circ}`, `30^{\circ}15'`, `30^{\circ}15'20''` and `15'`
    private static func angle(_ tokens: [String], _ start: Int) -> Angle? {
        var result = Angle(), i = start
        func number(_ i: Int) -> Reckoner.Value? { i < tokens.count ? Reckoner.number(tokens[i]) : nil }
        /// The length of a sign such as `'` that may stand in `^{...}`
        func length(_ sign: String, count: Int, _ i: Int) -> Int? {
            for (front, back) in [([], []), (["^"], []), (["^", "{"], ["}"])] {
                let all = front + Array(repeating: sign, count: count) + back
                if tokens[min(i, tokens.count)...].starts(with: all), front.count == 2 || i + all.count >= tokens.count || tokens[i + all.count] != sign { return all.count }
            }
            return nil
        }
        if let n = number(i), let size = length("\\circ", count: 1, i + 1) ?? length("\\degree", count: 1, i + 1) {
            (result.degrees, result.step, i) = (n.amount, n.step, i + 1 + size)
            if n.step > 0 { result.end = i; return result }
        }
        if let n = number(i), let size = length("\\prime", count: 1, i + 1) { (result.minutes, i) = (n.amount, i + 1 + size) }
        if let n = number(i), let size = length("\\prime", count: 2, i + 1) { (result.seconds, i) = (n.amount, i + 1 + size) }
        result.end = i
        return i > start ? result : nil
    }

    /// `nil` if the line is no plain calculation with such angles.
    static func judge(_ latex: String, after above: Page?) -> (finding: Finding, page: Page)? {
        let isFollowing = above != nil && latex.first == "="
        guard isFollowing || latex.contains("'") || latex.contains("prime") || latex.contains("′"), latex.contains("circ") || latex.contains("degree") || latex.contains("°"), latex.utf8.count < 200, let raw = Lexer.raw(latex) else { return nil }
        let tokens = raw.filter { $0 != "\\quad" }
        // \alpha = 30^{\circ}15' = 30.25^{\circ}
        let name = tokens.firstIndex(of: "=") ?? 0, isNamed = name > 0 && ExpressionParser.isName(tokens[0]) && !tokens[..<name].contains { ["\\circ", "+", "-", "\\cdot", "\\prime", "(", "\\degree"].contains($0) }
        guard let (sides, signs) = Reckoner.sides(tokens, from: isFollowing ? 1 : isNamed ? name + 1 : 0, { tokens, i in angle(tokens, i).map { (Reckoner.Value(amount: $0.value, power: 1, step: $0.hasMinutes ? 0 : $0.step), $0.end) } }), let last = sides.last else { return nil }
        let angles = sides.map { $0.places.compactMap { angle(tokens, $0) } }
        guard isFollowing || angles.joined().contains(where: \.hasMinutes), sides.allSatisfy({ $0.value.power == 1 }), signs.allSatisfy({ $0 == "=" || $0 == "\\approx" }) else { return nil }
        var page = Page(degrees: last.value.amount), found: Finding = sides.count > 1 || isFollowing ? .correct() : .silent
        if isFollowing, let above, abs(above.degrees - sides[0].value.amount) > (angles[0].map(\.tolerance).max() ?? 0) + 1e-9 {
            return (.wrong(Mistake(.arithmetic, "This is not the same angle as in the line above. A degree has $60$ minutes.", weight: 4), correction: angles[0].first?.written(above.degrees)), page)
        }
        for i in sides.indices.dropLast() {
            let (a, b) = (sides[i], sides[i + 1]), own = angles[i].map(\.tolerance).max() ?? 0, other = angles[i + 1].map(\.tolerance).max() ?? 0
            let isMixed = !angles[i].contains(where: \.hasMinutes) || !angles[i + 1].contains(where: \.hasMinutes), off = abs(a.value.amount - b.value.amount) - 1e-9
            if off <= (isMixed ? max(own, other) : other) { continue }
            if isMixed, off <= own + other { found = .silent; continue }
            return (difference(a, b, angles[i], angles[i + 1], tokens), page)
        }
        guard !last.isCalculation, let end = angles[angles.count - 1].first, end.isFull, found.rank == 1 else { return (found, page) }
        page.isOpen = true
        let (large, small, count) = (end.minutes ?? 0) >= 60 ? ("degree", "minutes", end.minutes!) : ("minute", "seconds", end.seconds ?? 0)
        return (.incomplete(Mistake(.units, "A \(large) has $60$ \(small), so $60$ of the $\(Difference.text(count))$ \(small) make one more \(large).", weight: 6), correction: end.written(end.value)), page)
    }

    private static func difference(_ a: Reckoner.Side, _ b: Reckoner.Side, _ first: [Angle], _ second: [Angle], _ tokens: [String]) -> Finding {
        let front = Lexer.latex(tokens[a.range]), right = second.first?.written(a.value.amount)
        guard !a.isCalculation, !b.isCalculation, let old = first.first, let new = second.first, old.hasMinutes != new.hasMinutes else {
            return .wrong(Mistake(.arithmetic, "Check $\(front)$. A degree has $60$ minutes, not $100$.", weight: 5), correction: b.isCalculation ? nil : right)
        }
        // 30^{\circ}15' = 30.15^{\circ}
        let minutes = Difference.text((old.hasMinutes ? old : new).minutes ?? 0)
        return .wrong(Mistake(.units, "A degree has $60$ minutes, so $\(minutes)'$ is $\\frac{\(minutes)}{60}$ of a degree.", weight: 6), correction: right)
    }
}
