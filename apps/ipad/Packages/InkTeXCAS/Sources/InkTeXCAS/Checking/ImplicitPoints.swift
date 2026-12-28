import Foundation

/// The slope of a curve such as `x^{2}+y^{2} = 25` at one of its points.
extension Judge {
    /// `\left.\frac{dy}{dx}\right|_{(3,4)} = -\frac{3}{4}` after the equation was differentiated.
    mutating func slopeAtPoint(_ chain: Chain) -> Finding? {
        guard chain.isEquation, let left = chain.left?.expr, let new = chain.right?.expr, new.variables.isEmpty, !new.hasMatrix, let source = state.slopes.source, let own = state.slopes.rates else { return nil }
        guard let (y, x, point) = place(left), source.variables == [x, y], let line = rates(own.written, Step(claim: .chain(own.written))), line.x == x, line.names == [y], line.second == nil else { return nil }
        let ends = source.exprs.map { $0.replacing(point) }, rate = line.rate(y)
        guard Compare.values(ends[0], ends[1]).isEqual, let right = value(of: rate, in: line.derived(source, [y]).replacing(point)), let mine = value(of: rate, in: line.chain.replacing(point)) else { return nil }
        let (a, b) = (point[x]!, point[y]!)
        var result = Finding.correct()
        if !Compare.values(right, new).isEqual {
            if own.fault != nil, Compare.values(mine, new).isEqual { result = .correct(follows: own.fault) } else {
                let swapped = value(of: rate, in: line.chain.replacing([x: b, y: a]))
                let values = "$\(x)=\(a.latex)$ and $\(y)=\(b.latex)$", formula = line.chain.solvedName == rate ? line.chain.right!.expr.inline : "the line with \(Expr.variable(rate).inline)"
                let hint = swapped.map { Compare.values($0, new).isEqual } == true ? "The coordinates are swapped: this point has \(values)." : "Put \(values) into \(formula) again."
                result = .wrong(Mistake(.substitution, hint, weight: 5), correction: right.latex)
            }
        }
        state.expression = Strand(written: new, truth: result.rank == 1 ? nil : right, fault: result == .correct() ? nil : own.fault ?? self.line, line: self.line)
        state.slopes.touches = state.slopes.touches.suffix(5) + [Touch(name: y, x: a, value: b, slope: new, line: self.line)]
        return result
    }

    /// Which letter depends on which, and the values at the point: `y^{\prime}(3)`, `\left.y^{\prime}\right|_{(3,4)}`.
    private func place(_ e: Expr) -> (y: String, x: String, point: [String: Expr])? {
        func letters(_ e: Expr) -> (String, String)? {
            switch e {
            case .apply(let y, 1, let all): return all.count == 1 ? all[0].name.map { (y, $0) } : nil
            case .derivative(.variable(let y), let x, 1): return (y, x)
            default: return nil
            }
        }
        func value(_ name: String) -> Expr? { state.found[name] ?? state.slopes.facts[name]?.value }
        switch e {
        case .evaluated(let a, _, nil, let to):
            guard let (y, x) = letters(a) else { return nil }
            if case .matrix(let rows) = to {
                let all = rows.flatMap { $0 }
                return all.count == 2 && to.variables.isEmpty ? (y, x, [x: all[0], y: all[1]]) : nil
            }
            guard to.variables.isEmpty, let b = value(y) else { return nil }
            return (y, x, [x: to, y: b])
        case .apply(let y, 1, let all) where all.count < 3 && all.allSatisfy(\.variables.isEmpty):
            guard let b = all.count == 2 ? all[1] : value(y), let x = state.slopes.source?.variables.subtracting([y]).first else { return nil }
            return (y, x, [x: all[0], y: b])
        default: return nil
        }
    }
}
