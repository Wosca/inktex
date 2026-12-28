import Foundation

/// Slips in putting something into a function: `f(x+h) = x^{2}+h` for `f(x) = x^{2}`, or `g(f(x))` as `f(g(x))`.
struct ArgumentSlips {
    let functions: [String: Scope.Function]

    typealias Slip = (value: Expr, mistake: Mistake)

    /// Every such slip in one of the calls in `e`, with the others filled in.
    func slips(_ e: Expr) -> [Slip] {
        var result: [Slip] = []
        func walk(_ e: Expr, _ rebuild: @escaping (Expr) -> Expr, _ depth: Int) {
            guard depth < 8, result.count < 60 else { return }
            for slip in own(e) + lostBrackets(e) { result.append((filled(rebuild(slip.value)), slip.mistake)) }
            let children = e.children
            for i in children.indices {
                walk(children[i], { new in
                    var all = children
                    all[i] = new
                    return rebuild(e.with(all))
                }, depth + 1)
            }
        }
        walk(e, { $0 }, 0)
        return result
    }

    /// With the formula in place of every call.
    func filled(_ e: Expr) -> Expr {
        e.map { node in
            guard case .apply(let name, 0, let arguments) = node, let f = functions[name], f.parameters.count == arguments.count else { return node }
            return f.body.replacing(Dictionary(zip(f.parameters, arguments)) { a, _ in a })
        }
    }

    private func own(_ call: Expr) -> [Slip] {
        guard case .apply(let name, 0, let arguments) = call, arguments.count == 1, let f = functions[name], f.parameters.count == 1, let x = f.parameters.first else { return [] }
        let u = arguments[0], bare = Expr.apply(name, primes: 0, [.variable(x)]), body = f.body
        guard u != .variable(x), !u.variables.isEmpty else { return [] }
        var all: [Slip] = []
        func add(_ value: Expr, _ hint: String, _ weight: Int = 7) { all.append((value, Mistake(.substitution, hint, weight: weight))) }
        let rule = "For \(call.inline), \(u.inline) goes in for every \(Expr.variable(x).inline) of \(bare.inline)."
        // f(2+h) = 4+h
        if case .sum(let terms) = u, terms.count < 4 {
            for k in terms.indices where !terms[k].unsigned.isNegative {
                let rest = Expr.total(terms.indices.filter { $0 != k }.map { terms[$0] })
                add(body.replacing(x, with: terms[k]) + rest, "\(rest.inline) was only added to \(Expr.apply(name, primes: 0, [terms[k]]).inline). \(rule)")
            }
        }
        if u.factors.count > 1 || u.unsigned.isNegative, u.unsigned.1.factors.contains(.variable(x)) {
            let factors = u.unsigned.1.factors, k = factors.firstIndex(of: .variable(x))!, size = Expr.times(factors.indices.filter { $0 != k }.map { factors[$0] }), front = u.unsigned.isNegative ? size.negated : size
            if !front.depends(on: x) { add(front.isOne ? body : front == .minusOne ? .negative(body) : .product([front, body]), "This is \(front == .minusOne ? Expr.negative(bare).inline : Expr.product([front, bare]).inline). \(rule)") }
        }
        if case .apply(let inner, 0, let places) = u, places.count == 1, let g = functions[inner], g.parameters.count == 1 {
            let place = places[0], value = body.replacing(x, with: place)
            add(g.body.replacing(g.parameters[0], with: value), "This is \(Expr.apply(inner, primes: 0, [.apply(name, primes: 0, [place])]).inline). In \(call.inline), \(u.inline) is worked out first and goes into $\(name)$.")
            add(.product([value, g.body.replacing(g.parameters[0], with: place)]), "This is the product of \(Expr.apply(name, primes: 0, [place]).inline) and \(u.inline). \(rule)")
        }
        for value in partly(body, x, u) { add(value, "\(u.inline) has to go in for every \(Expr.variable(x).inline) of \(bare.inline), not only for \(count(body, x) > 2 ? "some of them" : "one of them").") }
        return all
    }

    /// `(x+h)^{2}-3x`: only some of the places were filled.
    private func partly(_ body: Expr, _ x: String, _ u: Expr) -> [Expr] {
        let n = count(body, x)
        guard (2...4).contains(n) else { return [] }
        return (1..<(1 << n) - 1).map { chosen in
            var i = -1
            return body.map { node in
                guard node == .variable(x) else { return node }
                i += 1
                return chosen & 1 << i != 0 ? u : node
            }
        }
    }

    private func count(_ e: Expr, _ x: String) -> Int { e == .variable(x) ? 1 : e.children.reduce(0) { $0 + count($1, x) } }

    /// `f(x+h)-f(x) = 2(x+h)+1-2x+1`: the minus holds for the whole formula.
    private func lostBrackets(_ e: Expr) -> [Slip] {
        guard case .negative(let call) = e, case .apply = call, case .sum(let terms) = filled(call), terms.count > 1 else { return [] }
        return [(.sum([terms[0].negated] + terms.dropFirst()), Mistake(.minusNotDistributed, "The minus in front of \(call.inline) holds for all of it. Put it in brackets: $-\\left(\(Expr.sum(terms).latex)\\right)$.", weight: 7))]
    }
}
