import Foundation

/// Whole numbers for formulas about choosing and arranging.
extension Env {
    /// Points where every factorial and every binomial coefficient has a value: `n \geq r \geq k` for `\frac{n!}{(n-r)!(r-k)!}`. `nil` if it does not matter or no such points are found.
    static func ordered(for all: [Expr], _ names: Set<String>, _ integers: Set<String>, seed: UInt64) -> Env? {
        let whole = names.intersection(integers).sorted()
        guard whole.count > 1, whole.count < 6 else { return nil }
        var needed: [Expr] = []
        for e in all {
            e.visit { node in
                switch node {
                case .function(.factorial, let a): needed.append(a)
                case .binomial(let a, let b): needed += [b, a - b]
                default: break
                }
            }
        }
        // The k of \sum_{k} has no value of its own.
        needed = needed.filter { !$0.variables.isEmpty && $0.variables.isSubset(of: names) }
        guard needed.contains(where: { $0.variables.count > 1 }), needed.count < 30 else { return nil }
        var result = sample(names, integers: integers), values = Dictionary(uniqueKeysWithValues: whole.map { ($0, Eight.zero) }), found = 0, random = SeededRandom(seed)
        for _ in 0..<80 where found < 8 {
            var env = result
            for name in whole {
                var v = Eight.zero
                for i in 0..<8 { v[i] = Double(Int.random(in: 0...9, using: &random)) }
                env.set(name, Lanes(v: v, e: .zero))
            }
            let checks = needed.map { $0.lanes(&env).v }
            for i in 0..<8 where found < 8 && checks.allSatisfy({ $0[i] >= 0 }) {
                for name in whole { values[name]![found] = env[name]!.v[i] }
                found += 1
            }
        }
        guard found == 8 else { return nil }
        for name in whole { result.set(name, Lanes(v: values[name]!, e: .zero)) }
        return result
    }

    /// Whether two expressions only have values together where one of the conditions leaves no choice, although each of them has more on its own.
    static func isPinned(by all: [Expr], _ names: Set<String>, _ integers: Set<String>) -> Bool {
        func conditions(_ e: Expr) -> [Expr] {
            var result: [Expr] = []
            e.visit { node in
                switch node {
                case .function(.factorial, let a): result.append(a)
                case .binomial(let a, let b): result += [b, a - b]
                default: break
                }
            }
            return result.filter { !$0.variables.isEmpty && $0.variables.isSubset(of: names) }
        }
        func pinned(_ expressions: [Expr]) -> Bool {
            guard var env = ordered(for: expressions, names, integers, seed: 5) else { return false }
            return expressions.flatMap(conditions).contains { $0.lanes(&env).v == .zero }
        }
        return pinned(all) && all.contains { !conditions($0).isEmpty && !pinned([$0]) }
    }
}

extension Expr {
    /// The letters in factorials and binomial coefficients. Solving for one of them makes no sense.
    var countingLetters: Set<String> {
        var result = Set<String>()
        visit { node in
            switch node {
            case .function(.factorial, let a): result.formUnion(a.variables)
            case .binomial(let a, let b): result.formUnion(a.variables.union(b.variables))
            default: break
            }
        }
        return result
    }
}
