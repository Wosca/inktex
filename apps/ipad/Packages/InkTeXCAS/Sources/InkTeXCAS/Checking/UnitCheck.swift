import Foundation

/// Looks at the units of a line once its numbers have been judged.
struct UnitCheck {
    let use: UnitUse
    let chain: Chain?
    let before: Derivation

    init?(_ line: Line, before: Derivation) {
        guard let use = line.units else { return nil }
        (self.use, self.before, chain) = (use, before, line.steps.count == 1 ? line.steps[0].claim.chain : nil)
    }

    private var name: String { chain.flatMap { $0.relations.isEmpty ? nil : $0.left?.expr.name } ?? "" }

    func settled(_ finding: Finding) -> Finding {
        guard chain != nil else { return finding }
        // `=12\text{ m}` goes on from the line above, x^{2} = 4\text{ m}^{2} does not.
        let last = name.isEmpty && chain?.left != nil ? ofPowers : before.units.quantities[name]
        let known = ([last] + use.sides).compactMap { $0 }.filter { !$0.isPlain }
        let clash = zip(known, known.dropFirst()).first { $0.powers != $1.powers }
        switch finding {
        case .wrong(let mistake, let correction, let follows):
            // 90m = 1.5h: the m is no metre.
            if let clash, !isLength(clash.0) || !isLength(clash.1) { return .silent }
            if isMultipliedByFactor { return .correct() }
            guard hasConversion || name.isEmpty && before.units.conversion != nil else { return .wrong(mistake, correction: correction.map(withUnit), follows: follows) }
            if let slip = miscalculated { return .wrong(slip.0, correction: slip.1, follows: follows) }
            let rule = conversion ?? before.units.conversion ?? prefix(of: use.units + before.units.basis)
            return .wrong(Mistake(.units, "Check the units" + (rule.map { ": \($0)." } ?? ".")), correction: converted, follows: follows)
        case .correct(let note, let follows):
            if let clash, let found = power(clash.0, clash.1) ?? otherPower(clash.0, clash.1) { return found }
            if clash == nil, let found = areaOrVolume { return found }
            if clash == nil, let found = mismatch { return found }
            return hasConversion && note != nil ? .correct(follows: follows) : finding
        case .silent: return clash == nil ? mismatch ?? converts() ?? finding : finding
        // c^{2} = 25 with c = 5\text{ cm}: lengths are positive.
        case .incomplete(let mistake, _): return mistake.kind == .missingPlusMinus && use.last != nil ? .correct() : finding
        }
    }

    /// What `x^{2}` or `ab` on the left measures, where every letter has a value with a unit.
    private var ofPowers: Quantity? {
        guard let factors = chain?.left?.expr.factors, factors.count < 4 else { return nil }
        var result = Quantity(isFull: true)
        for factor in factors {
            var (base, n) = (factor, 1)
            if case .power(let a, let index) = factor { (base, n) = (a, index.int ?? 0) }
            guard n > 0, let name = base.name, let own = before.units.quantities[name], !own.isPlain else { return nil }
            result.powers = zip(result.powers, own.powers).map { $0 + n * $1 }
        }
        return result
    }

    /// `S = \frac{40700}{373}` after `H = 40.7\text{ kJ}` and `S = \frac{H}{T}`: a number without its unit may be counted in joules.
    static func isInOtherUnit(_ line: Line, before: Derivation) -> Bool {
        guard line.steps.count == 1, let chain = line.steps[0].claim.chain, let name = chain.solvedName, let new = chain.right?.expr, new.variables.isEmpty, !before.units.basis.isEmpty, let formula = before.scope.values[name] else { return false }
        let old = (0..<3).reduce(formula) { e, _ in e.replacing(before.scope.values) }
        guard old.variables.isEmpty else { return false }
        var env = Env()
        let places = log10(abs(new.lanes(&env).v[0] / old.lanes(&env).v[0]))
        guard places.isFinite, abs(places) > 0.9 else { return false }
        return before.units.basis.flatMap(\.parts).contains { abs(abs(log10($0.scale.double)) - abs(places)) < 1e-3 }
    }

    /// `4\text{ kg}\cdot 1000 = 4000\text{ g}`: the factor between the units stands there as a number.
    private var isMultipliedByFactor: Bool {
        guard hasConversion, let chain, chain.sides.count == 2, let a = chain.left?.expr, let p = a.fractionValue, let q = chain.right?.expr.fractionValue, let ratio = p.divided(by: q), !ratio.isOne else { return false }
        let scales = use.units.compactMap { UnitTable.factor(of: $0, in: use.basis) }
        guard scales.contains(where: { x in scales.contains { x.divided(by: $0) == ratio } }) else { return false }
        if case .quotient(_, let divisor) = a { return divisor.fractionValue.flatMap { Rational.one.divided(by: $0) } == ratio }
        return a.factors.count > 1 && a.factors.contains { $0.fractionValue == ratio }
    }

    /// Two numbers next to each other that are not the same in one unit: `2.5\text{ h} = 250\text{ min}`.
    private var mismatch: Finding? {
        guard hasConversion, let chain, !chain.relations.isEmpty, chain.relations.allSatisfy(\.claimsEquality) else { return nil }
        let start = chain.left == nil ? before.expression.map { [$0.written] } ?? [] : [], sides = start + chain.sides.compactMap { $0?.expr }
        func isNumber(_ e: Expr) -> Bool { WrittenNumber(e) != nil || e.fractionValue != nil }
        guard zip(sides, sides.dropFirst()).contains(where: { isNumber($0) && isNumber($1) && (Compare.values($0, $1) == .different || isOff($0, $1)) }) else { return nil }
        return .wrong(Mistake(.units, "Check the units" + (conversion.map { ": \($0)." } ?? ".")), correction: converted)
    }

    /// `F = 0.5\cdot 9.81 = 5.9\text{ N}` below `m = 500\text{ g}`: another power of ten could come from the units, other digits do not.
    private var miscalculated: (Mistake, String?)? {
        func isPower(_ factor: Rational) -> Bool { (-9...9).contains { Rational(10).raised(to: $0) == factor } }
        guard use.units.allSatisfy({ UnitTable.factor(of: $0, in: use.basis).map(isPower) == true }), let chain, chain.relations.allSatisfy(\.claimsEquality) else { return nil }
        let sides = chain.sides.compactMap { $0?.expr.withoutUnitFactor }.filter(\.variables.isEmpty)
        guard sides.count > 1, let new = WrittenNumber(sides[sides.count - 1]) else { return nil }
        let old = sides[sides.count - 2]
        var env = Env()
        let value = old.lanes(&env).v[0], ratio = log10(abs(value / new.value))
        // Next to each other, the digits are off by a little, or by a lot.
        guard ratio.isFinite, abs(ratio - ratio.rounded()) > 0.02, abs(ratio) < 0.5, case let places = max(1, -Int(clamped: log10(new.unit).rounded())), let near = Rational(value, places: places) else { return nil }
        let right = Expr.decimal(near, places: places)
        return (Mistake(.arithmetic, "Check \(old.inline): it is about \(right.inline), not \(sides[sides.count - 1].inline).", weight: 5), prefix("\\approx ") + right.latex + (use.last?.latex ?? ""))
    }

    /// `2.5\text{ h} = 149\text{ min}`: hours are whole minutes, so nothing is rounded here. An inch has 2.54 centimetres, which many round.
    private func isOff(_ a: Expr, _ b: Expr) -> Bool {
        guard let p = WrittenNumber(a), let q = WrittenNumber(b), let old = p.exact, let new = q.exact, let unit = q.unitExact, old != new, let steps = old.divided(by: unit), steps.isInteger else { return false }
        let scales = use.units.compactMap { UnitTable.factor(of: $0, in: use.basis) }
        return !scales.isEmpty && scales.allSatisfy { scale in
            var rest = scale.magnitude.top.double * scale.magnitude.bottom.double
            guard rest < 1e15 else { return false }
            for prime in [2.0, 3, 5] { while rest > 1, rest.truncatingRemainder(dividingBy: prime) == 0 { rest /= prime } }
            return rest == 1
        }
    }

    /// A line that only changes the unit: `5\text{ km} = 5000\text{ m}`, or `d = 5000\text{ m}` below `d = 5\text{ km}`.
    private func converts() -> Finding? {
        // 3\text{ dm}^{3} = 3\text{ l}
        guard hasConversion || Set(use.units.map(\.latex)).count > 1, let chain, !chain.relations.isEmpty, chain.relations.allSatisfy(\.claimsEquality) else { return nil }
        if name.isEmpty {
            let values = chain.sides.map { $0?.expr.fractionValue }
            return !values.contains(nil) && Set(values).count == 1 ? .correct() : nil
        }
        guard chain.sides.count == 2, let new = chain.right?.expr.fractionValue, let old = before.claim?.written.chain, old.solvedName == name, let value = old.right?.expr.fractionValue, !value.isZero,
              let ratio = new.divided(by: value), let conversion else { return nil }
        if ratio == .one { return .correct() }
        // The factor was used the wrong way round, or the point is in the wrong place. Anything else may be another distance.
        let slips = (1...4).map { Rational(10).raised(to: $0)! } + [60, 3600, Rational(1296, 100)!]
        guard slips.contains(where: { $0 == ratio || $0 * ratio == .one }) || abs(ratio.double - 1) < 0.1 && chain.right.map({ isOff(old.exprs[1], $0.expr) }) == true else { return nil }
        return .wrong(Mistake(.units, "Check the units: \(conversion)."), correction: converted)
    }

    /// What the page knows about units after this line.
    static func page(after line: Line, before: Derivation) -> PageUnits {
        var page = before.units
        for step in line.steps { page.names.formUnion(step.claim.variables) }
        guard line.units != nil || !page.quantities.isEmpty else { return page }
        page.quantities[""] = nil
        let chain = line.steps.count == 1 ? line.steps[0].claim.chain : nil, name = chain.flatMap { $0.relations.isEmpty ? nil : $0.left?.expr.name }
        if let name, chain?.sides.last??.expr.variables.isEmpty == true { page.quantities[name] = nil }
        page.conversion = UnitCheck(line, before: before).flatMap { $0.hasConversion ? $0.conversion : nil }
        guard let use = line.units else { return page }
        page.basis = use.basis
        page.letters.formUnion(use.found.letters)
        page.products.formUnion(use.found.products)
        if let name, let first = use.sides.compactMap({ $0 }).first(where: { !$0.isPlain }) { page.quantities[name] = first }
        if let last = use.sides.last.flatMap({ $0 }), !last.isPlain { page.quantities[""] = use.sides.compactMap { $0 }.first { !$0.isPlain && $0.isFull } ?? last }
        return page
    }

    // MARK: Powers

    private func isLength(_ q: Quantity) -> Bool { q.powers[0] != 0 && q.powers.dropFirst().allSatisfy { $0 == 0 } }

    /// `3\text{ cm}\cdot 4\text{ cm} = 12\text{ cm}`
    private func power(_ a: Quantity, _ b: Quantity) -> Finding? {
        guard isLength(a), isLength(b), a.isFull || a.powers[0] > b.powers[0] && !a.hasBareDivisor, let unit = use.last, unit.powers == b.powers, use.lastFactor == .one else { return nil }
        let base = unit.latex.replacingOccurrences(of: "^{\(b.powers[0])}", with: ""), n = a.powers[0]
        guard n > 0, !base.contains("^"), !base.contains("/") else { return nil }
        let right = base + (n == 1 ? "" : "^{\(n)}")
        func plain(_ latex: String) -> String { "$" + latex.replacingOccurrences(of: "\\text{ ", with: "\\text{") + "$" }
        let hint = "Check the unit: this is measured in \(plain(right)), not in \(plain(unit.latex))." + (n > 1 ? " Units are multiplied as well." : "")
        return .incomplete(Mistake(.units, hint, isNotation: true), correction: chain?.sides.last??.expr.variables.isEmpty == true ? prefix() + (chain!.sides.last!!.expr.latex) + right : nil)
    }

    /// `\frac{54\text{ g}}{20\text{ cm}^{3}} = 2.7\text{ g/cm}^{2}`: the same units in another power
    private func otherPower(_ a: Quantity, _ b: Quantity) -> Finding? {
        guard a.isFull, use.sides.count > 1, use.sides.contains(a), !a.hasBareDivisor, let unit = use.last, unit.powers == b.powers, zip(a.powers, b.powers).allSatisfy({ ($0 == 0) == ($1 == 0) }) else { return nil }
        let plain = "$" + unit.latex.replacingOccurrences(of: "\\text{ ", with: "\\text{") + "$"
        return .incomplete(Mistake(.units, "Check the unit \(plain): the units on the other side do not give it. Look at the exponents.", isNotation: true), correction: nil)
    }

    /// `A = 12\text{ cm}^{4}`
    private var areaOrVolume: Finding? {
        guard let unit = use.last, let b = use.sides.last ?? nil, isLength(b), unit.powers == b.powers, chain?.right?.expr.variables.isEmpty == true else { return nil }
        let n = b.powers[0], own = name.isEmpty ? before.claim?.written.chain?.solvedName ?? "" : name
        guard own == "A" && n > 2 || own == "V" && (n == 2 || n > 3) else { return nil }
        return .incomplete(Mistake(.units, own == "A" ? "Check the unit: an area is measured in square units." : "Check the unit: a volume is measured in cubic units.", isNotation: true), correction: nil)
    }

    private func prefix(_ relation: String = "=") -> String { name.isEmpty ? (relation == "=" ? "" : relation) : name + relation }

    // MARK: Conversions

    /// Some unit on the line is not the one that everything is counted in.
    private var hasConversion: Bool { use.units.contains { UnitTable.factor(of: $0, in: use.basis) != .one } }

    /// `1\text{ km} = 1000\text{ m}`, for two units that meet here.
    private var conversion: String? {
        // First what the student wrote: minutes and hours rather than the metre behind the kilometres.
        let whole = use.units + [before.units.quantities[name]?.unit].compactMap { $0 }, parts = use.units.flatMap(\.parts)
        for (units, others) in [(use.units, whole), (parts, parts), (use.units, use.basis)] {
            for a in units.reversed() {
                guard let b = others.first(where: { $0.powers == a.powers && $0.scale != a.scale }) else { continue }
                let (large, small) = a.scale > b.scale ? (a, b) : (b, a)
                if let rule = Self.rule(large, small) { return rule }
            }
        }
        return nil
    }

    /// `1\text{ h} = 60\text{ min}`
    private static func rule(_ large: PhysicalUnit, _ small: PhysicalUnit) -> String? {
        guard let ratio = large.scale.divided(by: small.scale), let places = ratio.decimalPlaces, places < 4 else { return nil }
        var number = (ratio.isInteger ? Expr.number(ratio) : .decimal(ratio, places: places)).latex
        // 3.6\cdot 10^{6} is easier to read than all its zeros.
        if ratio.isInteger, number.count > 5 {
            let digits = String(number.reversed().drop { $0 == "0" }.reversed()), power = "10^{\(number.count - 1)}"
            if digits.count < 4 { number = digits == "1" ? power : (digits.count == 1 ? digits : "\(digits.prefix(1)).\(digits.dropFirst())") + "\\cdot " + power }
        }
        // 1 hour, but 60 minutes
        let word = large.latex.filter(\.isLetter).dropFirst(4).dropLast(), isPlural = word.count > 2 && large.latex.hasSuffix("s}") && PhysicalUnit.atoms[String(word)] != nil
        return "$1\(isPlural ? large.latex.dropLast(2) + "}" : large.latex)=\(number)\(small.latex)$"
    }

    /// `1\text{ kg} = 1000\text{ g}` for grams among newtons.
    private func prefix(of units: [PhysicalUnit]) -> String? {
        let bases = ["m", "kg", "s", "N", "J", "W", "A", "V", "\\Omega", "C", "F", "Pa", "Hz", "T"].compactMap { PhysicalUnit.atoms[$0] }
        for unit in units where unit.scale != .one {
            guard var base = bases.first(where: { $0.powers == unit.powers }) ?? (unit.powers == [1, 0, -1] + PhysicalUnit.none.powers.dropFirst(3) ? PhysicalUnit(powers: unit.powers, scale: .one, latex: "m/s") : nil) else { continue }
            base.latex = base.latex.first == "\\" ? "\\," + base.latex : "\\text{ \(base.latex)}"
            if let rule = unit.scale > .one ? Self.rule(unit, base) : Self.rule(base, unit) { return rule }
        }
        return nil
    }

    /// The last value that still fits, in the student's unit: `150\text{ min}` for `2.5\text{ h} = 2.5\cdot 100\text{ min} = 250\text{ min}`.
    private var converted: String? {
        guard let unit = use.last, let chain else { return nil }
        let sides = chain.sides.compactMap { $0?.expr }.filter(\.variables.isEmpty)
        let start = sides.indices.dropFirst().first { Compare.values(sides[$0 - 1], sides[$0]) == .different }.map { sides[$0 - 1] }
        let earlier = start ?? (sides.count > 1 ? sides[sides.count - 2] : nil) ?? before.expression.flatMap { name.isEmpty ? $0.written : nil }
            ?? before.claim?.written.chain.flatMap { $0.solvedName == name ? $0.right?.expr : nil }
        guard let earlier, earlier.variables.isEmpty else { return nil }
        var env = Env()
        let value = earlier.lanes(&env).v[0] / use.lastFactor.double
        guard value.isFinite, abs(value) > 1e-3, abs(value) < 1e6 else { return nil }
        let exact = earlier.fractionValue?.divided(by: use.lastFactor), length = exact?.decimalPlaces
        // 37.6 and not 37.584 for whoever writes 36.7
        if let written = sides.last?.withoutUnitFactor, case .decimal(_, let places) = written, length.map({ $0 > places + 1 }) ?? true, let near = Rational(value, places: places), abs(near.double - value) > 1e-9 {
            return prefix(Relation.approximately.rawValue + " ") + Expr.decimal(near, places: places).latex + unit.latex
        }
        if let exact, let places = length, places < 7 {
            return prefix() + (exact.isInteger ? Expr(exact) : .decimal(exact, places: places)).latex + unit.latex
        }
        guard let near = Rational(value, places: max(0, 3 - Int(clamped: log10(abs(value))))) else { return nil }
        return prefix() + (near.isInteger ? Expr(near) : .decimal(near, places: near.decimalPlaces ?? 3)).latex + unit.latex
    }

    /// `F=15` as `F=15\text{ N}`, and `x=-6\text{ or }x=6` with the unit behind both numbers.
    private func withUnit(_ correction: String) -> String {
        let link = "\\text{ or }", parts = correction.components(separatedBy: link)
        let isPlain = parts.allSatisfy { $0.replacingOccurrences(of: "\\frac", with: "").split(separator: "=").last?.allSatisfy { $0.isNumber || "-.{}".contains($0) } == true }
        guard let unit = use.last, isPlain else { return correction }
        return parts.map { $0 + unit.latex }.joined(separator: link)
    }
}
