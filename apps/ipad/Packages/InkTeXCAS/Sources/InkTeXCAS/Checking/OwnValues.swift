import Foundation

/// A named result with a slip, `b = 1` or `u' = x`, that lines further down go on with.
struct OwnValue: Equatable {
    var value: Expr
    var line: Int
}

extension Judge {
    /// Notes the number that the student goes on with, or forgets it once the name has another one.
    mutating func noteOwnValues(_ claim: Claim, _ finding: Finding) {
        for chain in claim.chains where chain.sides.count > 1 && chain.sides.count == chain.exprs.count {
            guard let left = chain.left?.expr, let last = chain.exprs.last else { continue }
            var name = left.name
            if case .apply(let f, 0, let places) = left, places.count == 1, places[0].name != nil { name = f }
            guard let name else { continue }
            state.ownValues[name] = finding.rank == 3 ? OwnValue(value: last, line: line) : nil
        }
    }

    /// `y' = x\sin x+x^{2}\cos x` below `u' = x` and `v' = \cos x`: put together as it should be, with a derivative from above that is wrong.
    func fromOwnParts(_ chain: Chain, _ before: Derivation) -> Finding? {
        guard let written = chain.exprs.last, chain.exprs.count > 1, let entry = state.slopes.entries.last, entry.path.count == 1, let body = entry.body else { return nil }
        let x = entry.path[0], parts = before.slopes.entries.filter { $0.path == [x] && $0.name != entry.name && $0.body != nil }
        guard let fault = parts.compactMap(\.value.fault).max(), parts.count < 4 else { return nil }
        func own(_ part: Slopes.Entry) -> Expr { part.value.written }
        for a in parts {
            let u = a.body!
            for b in parts where b.name != a.name {
                let v = b.body!
                if Compare.values(u * v, body).isEqual, Compare.values(own(a) * v + u * own(b), written).isEqual { return .correct(follows: fault) }
                if Compare.values(u / v, body).isEqual, Compare.values((own(a) * v - u * own(b)) / .power(v, .two), written).isEqual { return .correct(follows: fault) }
            }
        }
        return nil
    }
}
