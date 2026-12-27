import Foundation

/// What a side of a relation measures.
struct Quantity: Equatable, Sendable {
    /// Powers of the base units, as in `PhysicalUnit`.
    var powers = PhysicalUnit.none.powers
    /// Every number has its unit, apart from those of formulas, such as `\frac{1}{2}` and `\pi`.
    var isFull = false
    /// Something without a unit stands below a fraction bar.
    var hasBareDivisor = false
    /// The unit, if there is just one.
    var unit: PhysicalUnit?

    var isPlain: Bool { powers.allSatisfy { $0 == 0 } }
}

/// Units on a page so far.
struct PageUnits: Equatable, Sendable {
    /// The first unit of each kind. Everything is counted in these, so `d = 5\text{ km}` is 5 and `5000\text{ m}` after it is 5 as well.
    var basis: [PhysicalUnit] = []
    /// Plain letters that were read as units, and the letters of each unit that may be a product.
    var letters: Set<String> = [], products: Set<Set<String>> = []
    /// Letters that stand for something else.
    var names: Set<String> = []
    /// What the values of the names measure; the empty name is the end of the last line.
    var quantities: [String: Quantity] = [:]
    /// `1\text{ m} = 100\text{ cm}`, if the last line had both.
    var conversion: String?

    /// Whether letters of a unit all mean something on this page, so that `5km` may be `5\cdot k\cdot m`.
    func mayBeProducts(in latex: String) -> Bool { products.contains { $0.isSubset(of: names) && $0.allSatisfy(latex.contains) } }
}

/// The units of one line.
struct UnitUse: Equatable, Sendable {
    var units: [PhysicalUnit]
    var basis: [PhysicalUnit]
    var found: UnitReader.Found
    /// For `a = b = c`: what each side measures, `nil` for formulas.
    var sides: [Quantity?] = []
    /// The number at the end of the line is counted in this unit, which is so many basis units.
    var last: PhysicalUnit?
    var lastFactor = Rational.one
}

/// Turns units into factors, so that everything else only sees numbers.
struct UnitTable {
    let units: [String: PhysicalUnit]
    private(set) var basis: [PhysicalUnit]
    private var factors: [String: Rational] = [:]

    /// Kilometres, kilograms and hours, or centimetres, grams and minutes.
    private static let systems: [(reading: Reading, sizes: [Rational])] = [(.unitsInSI, [1, 1, 1]), (.unitsOfDay, [1000, 1, 3600]), (.unitsSmall, [Rational(1, 100)!, Rational(1, 1000)!, 60])]

    /// - Parameter ordered: The tokens of the units in the order in which they stand.
    init(_ units: [String: PhysicalUnit], ordered: [String], basis: [PhysicalUnit], reading: Reading, seen: inout Reading) {
        (self.units, self.basis) = (units, basis)
        for token in ordered where factors[token] == nil {
            guard let unit = units[token] else { continue }
            if let factor = Self.factor(of: unit, in: self.basis) { factors[token] = factor } else {
                self.basis.append(unit)
                factors[token] = .one
            }
        }
        for (choice, sizes) in Self.systems {
            func factor(_ unit: PhysicalUnit) -> Rational {
                zip(unit.powers, sizes).reduce(unit.scale) { $0 * ($1.1.raised(to: -$1.0) ?? .one) }
            }
            if factors.contains(where: { factor(units[$0.key]!) != $0.value }) { seen.insert(choice) }
            if reading.contains(choice) { for token in factors.keys { factors[token] = factor(units[token]!) } }
        }
    }

    /// How many basis units one unit is, or `nil` if it has nothing to do with them.
    static func factor(of unit: PhysicalUnit, in basis: [PhysicalUnit]) -> Rational? {
        if unit.powers.allSatisfy({ $0 == 0 }) { return unit.scale }
        for known in basis {
            guard let at = known.powers.firstIndex(where: { $0 != 0 }), unit.powers[at] % known.powers[at] == 0, case let n = unit.powers[at] / known.powers[at], n != 0, known.powers.map({ $0 * n }) == unit.powers else { continue }
            return known.scale.raised(to: n).flatMap { unit.scale.divided(by: $0) }
        }
        guard basis.count > 1 else { return nil }
        // Newtons out of kilograms, metres and seconds: solve for the powers.
        var rows = (0..<PhysicalUnit.count).map { i in basis.map { Rational($0.powers[i]) } + [Rational(unit.powers[i])] }
        var pivots: [Int] = [], row = 0
        for column in basis.indices {
            guard let p = (row..<rows.count).first(where: { !rows[$0][column].isZero }) else { continue }
            rows.swapAt(row, p)
            let lead = rows[row][column]
            rows[row] = rows[row].map { $0.divided(by: lead)! }
            for i in rows.indices where i != row && !rows[i][column].isZero {
                let c = rows[i][column]
                rows[i] = zip(rows[i], rows[row]).map { $0 - c * $1 }
            }
            pivots.append(column)
            row += 1
        }
        guard rows[row...].allSatisfy({ $0[basis.count].isZero }) else { return nil }
        var result = unit.scale
        for (i, column) in pivots.enumerated() {
            let power = rows[i][basis.count]
            guard let n = power.int, let size = basis[column].scale.raised(to: -n) else { return nil }
            result = result * size
        }
        return result
    }

    // MARK: Expressions

    func factor(_ e: Expr) -> Rational? { e.name.flatMap { factors[$0] } }

    /// The expression with its units worked in: `30\text{ cm}` next to metres is `0.3`.
    func resolve(_ e: Expr) -> Expr {
        if let factor = factor(e) { return factor == .one ? .one : Expr(factor) }
        guard !e.children.isEmpty else { return e }
        guard case .product(let all) = e, all.contains(where: { factor($0) != nil }) else { return e.with(e.children.map(resolve)) }
        let size = all.reduce(Rational.one) { $0 * (factor($1) ?? .one) }
        var rest = all.filter { factor($0) == nil }.map(resolve)
        guard size != .one else { return .times(rest) }
        func scaled(_ number: Expr) -> Expr? {
            guard let written = WrittenNumber(number) else { return nil }
            // 30 cm are exactly 0.3 m, 13.4 m/s are 48.2 km/h after rounding.
            guard !written.hasPoint, let value = written.exact.map({ $0 * size }), let places = value.decimalPlaces, places < 15, size.isInteger || size.top == 1 else { return .measured(number, by: size) }
            // 10 cm are 0.10 m, not something between 5 cm and 15 cm.
            return value.isInteger ? .number(value) : .decimal(value, places: max(places, size.decimalPlaces ?? 0))
        }
        if let whole = scaled(.times(rest)) { return whole }
        for (i, part) in rest.enumerated() {
            guard let number = scaled(part) else { continue }
            rest[i] = number
            return .times(rest)
        }
        return .times([Expr(size)] + rest)
    }

    /// What an expression measures, or `nil` if that cannot be said.
    func quantity(_ e: Expr) -> Quantity? {
        if let name = e.name { return units[name].map { Quantity(powers: $0.powers, isFull: true, unit: $0) } }
        switch e {
        case .number, .decimal: return Quantity()
        case .constant(.pi): return Quantity(isFull: true)
        case .negative(let a): return quantity(a)
        case .function(.abs, let a): return quantity(a)
        case .function(let f, let a) where f.isTrigonometric: return a.variables.isEmpty ? Quantity(isFull: true) : nil
        case .sum(let all):
            let parts = all.compactMap(quantity)
            guard parts.count == all.count, let first = parts.first(where: { !$0.isPlain }) ?? parts.first, parts.allSatisfy({ $0.powers == first.powers }) else { return nil }
            return Quantity(powers: first.powers, isFull: parts.allSatisfy(\.isFull), hasBareDivisor: parts.contains(where: \.hasBareDivisor), unit: parts.allSatisfy { $0.unit == first.unit } ? first.unit : nil)
        case .product(let all):
            let parts = all.compactMap(quantity)
            guard parts.count == all.count else { return nil }
            var result = Quantity(isFull: true)
            for (k, part) in parts.enumerated() {
                result.powers = zip(result.powers, part.powers).map(+)
                result.hasBareDivisor = result.hasBareDivisor || part.hasBareDivisor
                // The unit belongs to the number in front of it.
                let isCovered = k + 1 < all.count && units[all[k + 1].name ?? ""] != nil
                result.isFull = result.isFull && (part.isFull || isCovered || all[k] == 2 || all[k].isShare)
                result.unit = result.unit ?? part.unit
            }
            return result
        case .quotient(let a, let b):
            if e.isShare { return Quantity(isFull: true) }
            guard let a = quantity(a), let q = quantity(b) else { return nil }
            let isHarmless = b == 2 || b == 3
            return Quantity(powers: zip(a.powers, q.powers).map(-), isFull: a.isFull && (q.isFull || isHarmless), hasBareDivisor: a.hasBareDivisor || !q.isFull && !isHarmless, unit: a.unit)
        case .power(let a, let n):
            guard let base = quantity(a) else { return nil }
            if base.isPlain { return base }
            guard let n = n.int else { return nil }
            return Quantity(powers: base.powers.map { $0 * n }, isFull: base.isFull, hasBareDivisor: base.hasBareDivisor || n < 0, unit: base.unit)
        case .root(let a, let index):
            guard let base = quantity(a), let n = index.int, n > 0, base.powers.allSatisfy({ $0 % n == 0 }) else { return nil }
            return Quantity(powers: base.powers.map { $0 / n }, isFull: base.isFull, hasBareDivisor: true, unit: base.unit)
        default: return nil
        }
    }
}

extension Expr {
    /// `\frac{1}{2}`, `\frac{4}{3}`: a number of a formula, not a measured one.
    fileprivate var isShare: Bool {
        guard case .quotient(let a, let b) = self, let p = a.int, let q = b.int else { return false }
        return p < 5 && (q == 2 || q == 3)
    }
}

extension Line {
    /// Works the units into the numbers of all claims.
    mutating func resolveUnits(_ found: UnitReader.Found, _ page: PageUnits, _ reading: Reading, seen: inout Reading) {
        let all = steps.flatMap { $0.claim.exprs + $0.conditions.flatMap(\.exprs) }
        var ordered: [String] = []
        for e in all { e.visit { if let name = $0.name, found.units[name] != nil { ordered.append(name) } } }
        let table = UnitTable(found.units, ordered: ordered, basis: page.basis, reading: reading, seen: &seen)
        var use = UnitUse(units: ordered.compactMap { found.units[$0] }, basis: table.basis, found: found)
        if steps.count == 1, let chain = steps[0].claim.chain {
            use.sides = chain.sides.map { $0.flatMap { table.quantity($0.expr) } }
            if case .product(let parts)? = chain.sides.last??.expr.unsigned.1, let unit = parts.last?.name.flatMap({ found.units[$0] }), let factor = parts.last.flatMap(table.factor) {
                (use.last, use.lastFactor) = (unit, factor)
            }
        }
        for i in steps.indices {
            steps[i].claim = steps[i].claim.map(table.resolve)
            steps[i].conditions = steps[i].conditions.map { $0.map(table.resolve) }
        }
        units = use
    }
}
