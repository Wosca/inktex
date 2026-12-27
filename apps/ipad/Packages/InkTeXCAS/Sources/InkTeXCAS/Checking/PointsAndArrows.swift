import Foundation

/// Points, the arrows between them, and vectors that are written with unit vectors.
extension Judge {
    /// The step with columns for `2\vec i+3\vec j`, and with distances for `AB` between two points.
    mutating func withColumns(_ step: Step) -> Step {
        var step = step
        let names = step.claim.variables
        if state.unitVectors == nil { state.unitVectors = UnitVectors(names) }
        if let units = state.unitVectors {
            if units.count == 2, units.isInSpace(names) { goToSpace() }
            step.claim = state.unitVectors!.columns(step.claim)
        }
        if names.filter({ isPoint($0) }).count > 1 { step.claim = withDistances(step.claim) }
        return step
    }

    /// `\vec k` comes up: the vectors in the plane get a third entry.
    private mutating func goToSpace() {
        state.unitVectors!.count = 3
        for (name, value) in state.scope.values {
            guard case .matrix(let rows) = value, rows.count == 2, rows[0].count == 1 else { continue }
            state.scope.values[name] = .matrix(rows + [[.zero]])
        }
    }

    /// `A(1|2)` or `P_{1}(1|2)`, a capital letter with coordinates
    private func isPoint(_ name: String) -> Bool {
        guard name.utf8.count == 1 || name.hasSuffix("}"), name.first!.isUppercase, case .matrix(let rows)? = state.scope.values[name] else { return false }
        return rows[0].count == 1 && (2...3).contains(rows.count)
    }

    /// `AB`, `|AB|` and `d(A,B)` for two points are the length of the arrow from one to the other. `A\cdot B` may be a dot product.
    private func withDistances(_ claim: Claim) -> Claim {
        guard case .chain(var chain) = claim else {
            if case .all(let all) = claim { return .all(all.map(withDistances)) }
            return claim
        }
        func distance(_ a: Expr, _ b: Expr) -> Expr? {
            guard let p = a.name, let q = b.name, isPoint(p), isPoint(q) else { return nil }
            return .variable("\\overline{\(p)\(q)}")
        }
        chain.sides = chain.sides.map { side in
            guard let side, !side.latex.contains("\\cdot"), !side.latex.contains("\\times") else { return side }
            return Side(side.expr.map { node in
                switch node {
                case .product(let all) where all.count > 1:
                    let last = all[all.count - 1], rest = Array(all.dropLast(2))
                    if let length = distance(all[all.count - 2], last) { return .times(rest + [length]) }
                    if case .power(let b, let n) = last, let length = distance(all[all.count - 2], b) { return .times(rest + [.power(length, n)]) }
                    return node
                case .function(.abs, .variable(let name)) where name.hasPrefix("\\overline{"), .function(.conjugate, .variable(let name)) where name.hasPrefix("\\overline{"): return .variable(name)
                case .apply("d", 0, let ends) where ends.count == 2: return distance(ends[0], ends[1]) ?? node
                default: return node
                }
            }, latex: side.latex)
        }
        return .chain(chain)
    }
}

extension Scope {
    /// `A` and `B` for `AB`, `P_{1}` and `P_{2}` for `P_1P_2`. Nothing if there is more than letters and an index for each.
    static func points(_ text: Substring) -> [String] {
        var result: [String] = [], rest = text
        while let c = rest.popFirst() {
            guard c.isLetter else { return [] }
            guard rest.first == "_" else { result.append(String(c)); continue }
            rest.removeFirst()
            guard let end = rest.first == "{" ? rest.firstIndex(of: "}") : rest.indices.first else { return [] }
            result.append("\(c)_{\(rest[...end].filter { $0 != "{" && $0 != "}" })}")
            rest = rest[rest.index(after: end)...]
        }
        return result
    }

    /// `\vec{AB}` is `B-A` for two points, `\overline{AB}` is how long that is. `nil` if one of the points is unknown.
    func arrow(_ name: String) -> Expr? {
        guard name.last == "}", let mark = ["\\vec{", "\\overrightarrow{", "\\overline{"].first(where: name.hasPrefix), case let ends = Self.points(name.dropFirst(mark.count).dropLast()), ends.count == 2, ends[0] != ends[1], ends.allSatisfy({ $0.first!.isUppercase }) else { return nil }
        func place(_ name: String) -> Expr? {
            [name, "\\vec{O\(name)}", "\\overrightarrow{O\(name)}"].lazyCompactMap { values[$0] }.first { if case .matrix(let rows) = $0 { return rows[0].count == 1 } else { return false } }
        }
        guard let end = place(ends[1]) else { return nil }
        let start = place(ends[0])
        guard start != nil || ends[0] == "O" else { return nil }
        let arrow = start.map { Expr.sum([end, .negative($0)]) } ?? end
        return mark == "\\overline{" ? .function(.abs, arrow) : arrow
    }
}
