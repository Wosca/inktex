import Foundation

/// Systems in which no equation gives one unknown at once.
extension Solver {
    /// `x^{2} = 9`, `x^{2}-y^{2} = 5`: every solution of the first goes into the others.
    func oneByOne(_ equations: [(Expr, Expr)], _ names: Set<String>, depth: Int) -> [Point]? {
        guard let i = equations.firstIndex(where: { $0.0.variables.union($0.1.variables).count == 1 }),
              let x = equations[i].0.variables.union(equations[i].1.variables).first else { return nil }
        let found = solve(equations[i].0, equations[i].1, for: x)
        guard found.isComplete, !found.isEverything, !found.hasMany, found.roots.count < 5, found.roots.allSatisfy(\.isExact) else { return nil }
        var rest = equations, points: [Point] = []
        rest.remove(at: i)
        for root in found.roots {
            let open = rest.map { ($0.0.replacing(x, with: root.expr), $0.1.replacing(x, with: root.expr)) }
            guard let all = solve(open, depth: depth + 1), all.allSatisfy({ $0.count == names.count - 1 }) else { return nil }
            points += all.map { $0.merging([x: root]) { old, _ in old } }
        }
        return points
    }

    /// The same equations with fewer terms: `x^{2} = 9`, `y^{2} = 4` for `x^{2}+y^{2} = 13`, `x^{2}-y^{2} = 5`. `nil` if they are as short as that already.
    func eliminated(_ equations: [(Expr, Expr)]) -> [(Expr, Expr)]? {
        let table = EquationRows(equations.map { Chain($0.0, .equal, $0.1) }, algebra), rows = table.rows.compactMap { $0 }
        guard rows.count == equations.count, case let space = RowSpace(rows), Set(space.rows) != Set(rows) else { return nil }
        return space.rows.map(table.chain).map { ($0.exprs[0], $0.exprs[1]) }
    }
}
