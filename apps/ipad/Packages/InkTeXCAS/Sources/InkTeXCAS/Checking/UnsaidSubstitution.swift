import Foundation

/// `u^{2}-5u+4 = 0` straight below `x^{4}-5x^{2}+4 = 0`: the line `u = x^{2}` was only thought of.
extension Judge {
    /// The line that is missing, and the one that rests on it.
    func unsaidSubstitution(_ step: Step) -> Step? {
        guard let chain = step.claim.chain, chain.isEquation, chain.sides.count == 2, chain.exprs.count == 2, chain.solvedName == nil, chain.variables.count == 1, let u = chain.variables.first,
              let current = state.claim, current.fault == nil, let old = current.written.chain, old.isEquation, old.sides.count == 2, old.exprs.count == 2, old.solvedName == nil, old.variables.count == 1, let x = old.variables.first, x != u,
              link(u) == nil, link(x) == nil, state.scope.values[u] == nil, state.found[u] == nil, state.given[u] == nil, !(old.exprs + chain.exprs).contains(where: \.usesCalculus) else { return nil }
        func replaced(_ chain: Chain, _ g: Expr) -> Chain { chain.map { $0.replacing(u, with: g) } }
        for g in inside(old.exprs, x) {
            if Solver.isMultiple(old, replaced(chain, g)) || turned(chain).contains(where: { Solver.isMultiple(old, replaced($0, g)) }) { return Step(claim: .chain(Chain(.variable(u), .equal, g))) }
        }
        return nil
    }

    /// The same equation with another sign in front of one of its terms, if there are enough others to tell.
    private func turned(_ chain: Chain) -> [Chain] {
        guard chain.exprs[1].isZero, case let terms = chain.exprs[0].terms, terms.count == 3 else { return [] }
        return terms.indices.map { i in Chain(.total(terms.indices.map { $0 == i ? .negative(terms[$0]) : terms[$0] }), .equal, .zero) }
    }

    /// What a new letter may stand for: `x^{2}` in `x^{4}`, `2^{x}` in `4^{x}`, `\sqrt{x}`, `\sin x`, `x+1`
    private func inside(_ sides: [Expr], _ x: String) -> [Expr] {
        var found: [Expr] = []
        func add(_ e: Expr) { if e != .variable(x), e.depends(on: x), !found.contains(e) { found.append(e) } }
        for side in sides {
            side.visit { e in
                switch e {
                case .power(let a, let n) where a.depends(on: x):
                    add(a)
                    add(e)
                    if let k = n.int, k > 2 { for part in 2..<k where k % part == 0 { add(.power(a, Expr(part))) } } else if let k = n.rational, !k.isInteger { add(.power(a, tidy(.quotient(Expr(k), .two)))) }
                case .power(let a, let n):
                    add(e)
                    add(.power(a, tidy(.quotient(n, .two))))
                    guard let whole = a.int, whole > 3 else { return }
                    for k in 2...4 {
                        let root = Int(pow(Double(whole), 1 / Double(k)).rounded())
                        if root > 1, Expr(root).number([:]) > 0, pow(Double(root), Double(k)) == Double(whole) { add(.power(Expr(root), n)) }
                    }
                case .root, .function, .log: add(e)
                case .quotient(let a, let b) where a.variables.isEmpty && b.depends(on: x):
                    if case .power(let base, _) = b { add(.quotient(.one, base)) }
                    add(.quotient(.one, b))
                default: break
                }
            }
        }
        return Array(found.sorted { $0.size(limit: 40) < $1.size(limit: 40) }.prefix(12))
    }
}
