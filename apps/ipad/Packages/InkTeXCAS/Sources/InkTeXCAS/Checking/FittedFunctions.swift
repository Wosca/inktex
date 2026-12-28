import Foundation

/// A function with letters in it, `f(x) = ax^{2}+bx+c`: the rows from `f(1) = 2` and `f'(2) = 0`, and `f(x) = x^{2}-2x+3` once the letters have values.
extension Judge {
    /// `f(1) = 2` or `f'(2) = 0`: what the function has to fulfil.
    struct Demand: Equatable {
        var name: String, order: Int
        var place: Expr, value: Expr
        var line: Int
    }

    mutating func noteDemands(_ claim: Claim) {
        for chain in claim.chains where chain.isEquation && chain.exprs.count == 2 {
            guard case .apply(let name, let order, let places)? = chain.left?.expr, order < 3, places.count == 1, places[0].variables.isEmpty, chain.exprs[1].variables.isEmpty, !chain.exprs[1].hasMatrix else { continue }
            state.demands = state.demands.suffix(5) + [Demand(name: name, order: order, place: places[0], value: chain.exprs[1], line: line)]
        }
    }

    /// The function with this name, if it has other letters than its own
    private func form(_ name: String, _ before: Derivation) -> (f: Scope.Function, letters: Set<String>)? {
        guard let f = before.scope.functions[name], f.parameters.count == 1, !f.body.usesCalculus, !f.body.hasUnknownFunction, case let letters = f.body.variables.subtracting([f.parameter]), (1...5).contains(letters.count) else { return nil }
        return (f, letters)
    }

    /// The numbers that the page has for the letters
    private func numbers(_ letters: Set<String>, _ before: Derivation) -> [String: Expr]? {
        let solved = [before.claim?.written].compactMap { $0 }.filter(isSolved)
        // a = \pm 2 leaves two functions.
        if solved.contains(where: { if case .any = $0 { return !$0.variables.isDisjoint(with: letters) } else { return false } }) { return nil }
        let all = before.scope.values.merging(before.given) { $1 }.merging(before.found) { $1 }.merging(solved.map(plainValues).reduce(into: [:]) { $0.merge($1) { $1 } }) { $1 }
        return all.filter { letters.contains($0.key) && $0.value.variables.isEmpty && !$0.value.hasPlusMinus }
    }

    /// `a+b+c = 2` below `f(1) = 2`
    func rowOfDemand(_ chain: Chain, _ before: Derivation) -> Finding? {
        guard let last = before.demands.last, last.line >= line - 1, chain.isEquation, chain.sides.count == 2, chain.exprs.count == 2, let (f, letters) = form(last.name, before), !chain.variables.isEmpty, chain.variables.isSubset(of: letters), chain.solvedName == nil || letters.count == 1, let known = numbers(letters, before), let own = parts(chain.exprs[0] - chain.exprs[1], letters) else { return nil }
        func body(_ order: Int) -> Expr { tidy((0..<order).reduce(f.body) { e, _ in e.differentiated(by: f.parameter) }) }
        func row(_ demand: Demand) -> Expr { tidy(body(demand.order).replacing(f.parameter, with: demand.place)) - demand.value }
        func isMultiple(_ a: [String: Rational], _ b: [String: Rational]) -> Bool {
            guard let key = b.keys.sorted().first(where: { !b[$0]!.isZero }), let k = a[key]!.divided(by: b[key]!), !k.isZero else { return false }
            return b.allSatisfy { a[$0.key]! == k * $0.value }
        }
        let all = before.demands.filter { $0.name == last.name }, put = parts((chain.exprs[0] - chain.exprs[1]).replacing(known), letters) ?? own
        // The lines above may have values for some of the letters, and the row may belong to another condition.
        for demand in all {
            let right = row(demand)
            if parts(right, letters).map({ isMultiple(own, $0) }) == true || parts(right.replacing(known), letters).map({ isMultiple(put, $0) }) == true { return .correct() }
        }
        var found: [(mistake: Mistake, right: String)] = []
        for demand in all where demand.line == last.line {
            let whole = row(demand), title = demand.name + String(repeating: "'", count: demand.order), at = "$\(title)(\(demand.place.latex))=\(demand.value.latex)$", form = body(demand.order)
            func add(_ hint: String, _ right: Expr) { found.append((Mistake(.substitution, hint, weight: 7), tidy(right + demand.value).latex + "=" + demand.value.latex)) }
            // -a+b+c for a(-1)^{2}
            if demand.place.unsigned.isNegative, case let size = demand.place.unsigned.1 {
                var power: Expr?
                let flat = form.map { node in
                    guard case .power(.variable(f.parameter), let n) = node, let k = n.int, k % 2 == 0 else { return node }
                    power = power ?? n
                    return .negative(.power(size, n))
                }
                if let power, let slip = parts(flat.replacing(f.parameter, with: demand.place) - demand.value, letters), isMultiple(own, slip) {
                    add("Put the minus sign in brackets: $(\(demand.place.latex))^{\(power.latex)}$ is positive.", whole)
                    continue
                }
            }
            let used = known.filter { !chain.variables.contains($0.key) && whole.variables.contains($0.key) }
            guard let right = parts(whole.replacing(used), letters) else { continue }
            for sign in [Rational.one, -.one] {
                let off = right.keys.sorted().filter { own[$0]! * sign != right[$0]! }
                guard off.count == 1, own.contains(where: { !$0.key.isEmpty && !$0.value.isZero && right[$0.key]! == $0.value * sign }) else { continue }
                if !off[0].isEmpty { add("Put $\(f.parameter)=\(demand.place.latex)$ into $\(title)(\(f.parameter))=\(form.latex)$ again and look at the number in front of $\(off[0])$.", whole.replacing(used)) }
                // a+b+c = 1
                else if used.isEmpty { add("\(at) says that the right side is $\(demand.value.latex)$.", whole) }
                else { add("\(at) also needs " + used.keys.sorted().map { "$\($0)=\(used[$0]!.latex)$" }.joined(separator: " and ") + ". Put \(used.count == 1 ? "it" : "them") in and collect the numbers on the right side.", whole.replacing(used)) }
                break
            }
        }
        return found.count == 1 ? .wrong(found[0].mistake, correction: found[0].right) : nil
    }

    /// The numbers in front of the letters, and the one without a letter under an empty name
    private func parts(_ e: Expr, _ letters: Set<String>) -> [String: Rational]? {
        // The other rules may have used up all the work of the shared one.
        let algebra = Algebra()
        var parts: [String: Rational] = [:]
        for letter in letters.sorted() {
            guard let k = algebra.form(e.differentiated(by: letter))?.constant else { return nil }
            parts[letter] = k
        }
        guard let k = algebra.form(e.replacing(Dictionary(uniqueKeysWithValues: letters.map { ($0, .zero) })))?.constant else { return nil }
        parts[""] = k
        return parts
    }

    /// `f(x) = x^{2}-2x+3` below `a = 1`, `b = -2` and `c = 3`
    func fittedFunction(_ chain: Chain, _ before: Derivation) -> Finding? {
        guard case .apply(let name, 0, let places)? = chain.left?.expr, places.count == 1, let (f, letters) = form(name, before), places[0] == .variable(f.parameter), let written = chain.exprs.last, chain.exprs.count == chain.sides.count, written.depends(on: f.parameter), written.variables.isSubset(of: letters.union([f.parameter])), !written.usesCalculus, !written.hasPlusMinus,
              let known = numbers(letters, before), !known.isEmpty, case let right = f.body.replacing(known), right.variables == written.variables else { return nil }
        if Compare.values(right, written).isEqual { return before.claim?.fault.map { .correct(follows: $0) } ?? .correct() }
        guard right.variables == [f.parameter], case .different = Compare.values(right, written) else { return nil }
        // The next function has other terms.
        let steps = known.keys.sorted().map { ($0, f.body.differentiated(by: $0).replacing(known)) }, gap = written - right
        let off = steps.compactMap { letter, step in algebra.form(.quotient(gap, step))?.constant.map { _ in letter } }, correction = chain.left!.latex + "=" + tidy(right).latex
        if let letter = off.first { return .wrong(Mistake(.substitution, "The lines above say $\(letter)=\(known[letter]!.latex)$. Put it into $\(name)(\(f.parameter))=\(f.body.latex)$.", weight: 7), correction: correction) }
        // f(x) = -2x^{2}+x+3
        for (i, a) in steps.enumerated() {
            for b in steps.dropFirst(i + 1) where Compare.values(f.body.replacing(known.merging([a.0: known[b.0]!, b.0: known[a.0]!]) { $1 }), written).isEqual {
                return .wrong(Mistake(.substitution, "The values of $\(a.0)$ and $\(b.0)$ changed places: $\(a.0)=\(known[a.0]!.latex)$ and $\(b.0)=\(known[b.0]!.latex)$.", weight: 7), correction: correction)
            }
        }
        if case .different(let found?) = identity.compare(right, written), found.isExplained, found.mistake.weight >= 5 { return .wrong(found.mistake.weight > 6 ? found.mistake : Mistake(found.mistake.kind, found.mistake.hint, weight: 7), correction: correction) }
        if let k = algebra.form(gap)?.constant, !k.isZero { return .wrong(Mistake(.substitution, "Only the letters get values. The rest of $\(name)(\(f.parameter))=\(f.body.latex)$ stays as it is.", weight: 7), correction: correction) }
        return nil
    }
}
