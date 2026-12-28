import Foundation

extension Judge {
    private static let samples = [Rational(13, 7)!, Rational(9, 4)!, Rational(16, 5)!, Rational(5, 7)!, Rational(11, 3)!, Rational(23, 8)!, Rational(19, 6)!, Rational(15, 11)!]

    /// Whether equations hold together with the given ones where the letters have nothing special about them. `x = \pm a` does not follow from `x^{2} = a` and `x = \pm\sqrt{a}`, although all of them are true for `a = 0`. `nil` if no such place is found or the numbers do not settle it.
    func holdsInGeneral(_ target: [Chain], given: [Chain]) -> Bool? {
        let names = given.flatMap(\.exprs).variables
        guard names.count > given.count, given.count < 4, names.count < 9, !(given + target).contains(where: { $0.exprs.contains { $0.hasDecimals || $0.hasPlusMinus || $0.usesCalculus } }), target.flatMap(\.exprs).variables.isSubset(of: names) else { return nil }
        // One letter of each equation is worked out from the others, best the one that the line is solved for.
        var unknowns: [String] = []
        for equation in given {
            let own = equation.variables.subtracting(unknowns)
            guard let name = target.compactMap(\.solvedName).first(where: own.contains) ?? equation.solvedName.flatMap({ own.contains($0) ? $0 : nil }) ?? own.sorted().last else { return nil }
            unknowns.append(name)
        }
        // Below x = e^{ab} stands e^{ab} for x: a root that is only known in decimals settles nothing.
        var given = given, target = target
        while let i = given.firstIndex(where: { $0.exprs.count == 2 && $0.solvedName.map(unknowns.contains) == true }), let name = given[i].solvedName {
            let value = given.remove(at: i).exprs[1]
            (given, target) = (given.map { $0.replacing(name, with: value) }, target.map { $0.replacing(name, with: value) })
            unknowns.removeAll { $0 == name }
        }
        var verdicts: Set<Bool> = []
        for start in 0..<3 where budget.check() {
            var values: [String: Expr] = [:]
            for (i, name) in names.subtracting(unknowns).sorted().enumerated() { values[name] = Expr(Self.samples[(start * 3 + i) % Self.samples.count]) }
            guard let points = given.isEmpty ? [[:]] : points(given.map { $0.replacing(values) }), !points.isEmpty else { continue }
            let found = points.map { point in target.map { holds(.chain($0.replacing(values)), at: [point]) } }
            let isExact = points.allSatisfy { $0.values.allSatisfy(\.isExact) }
            if found.contains(where: { $0.allSatisfy { $0 == true } }) { verdicts.insert(true) } else if isExact, found.allSatisfy({ $0.contains(false) }) { verdicts.insert(false) }
        }
        return verdicts.count == 1 ? verdicts.first : nil
    }
}
