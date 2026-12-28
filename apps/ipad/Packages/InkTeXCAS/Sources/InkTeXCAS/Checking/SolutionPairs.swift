import Foundation

/// The solutions of a system one by one: `x_{1} = 3, y_{1} = 4` and `x_{2} = 4, y_{2} = 3`.
struct SolutionPairs: Equatable {
    /// `y_{1} = 4`
    struct Part: Equatable {
        var name: String
        var index: String
        /// `y = 4`
        var chain: Chain

        init?(_ claim: Claim) {
            guard let chain = claim.chain, chain.sides.count > 1, chain.relations.allSatisfy({ $0 == .equal || $0 == .approximately }), let whole = chain.left?.expr.name, let value = chain.right?.expr, value.variables.isEmpty, !value.hasPlusMinus, !value.hasMatrix,
                  let start = whole.range(of: "_{"), whole.hasSuffix("}") else { return nil }
            (name, index) = (String(whole[..<start.lowerBound]), String(whole[start.upperBound...].dropLast()))
            // x_{S} is the place where two graphs meet.
            guard Int(index) != nil || index == "S" else { return nil }
            self.chain = Chain([Side(.variable(name)), chain.sides.last!], [chain.relations.last!])
        }

        var latex: String { "\(name)_{\(index)}" }
    }

    /// The equation that the system starts with
    let equation: Chain
    /// What is known of each solution: `x = 3, y = 4` for the index `1`
    var points: [String: [String: Chain]] = [:]
}

extension Judge {
    /// Equations that hold together, and the points where they do.
    func crossings() -> (given: [Chain], points: [Solver.Point])? {
        let given = state.known.filter(\.isEquation), names = given.flatMap(\.exprs).variables
        guard given.count > 1, (2...4).contains(names.count), !state.hasMatrixLetters, !given.flatMap(\.exprs).contains(where: \.usesCalculus), let points = points(given), !points.isEmpty, points.allSatisfy({ names.isSubset(of: $0.keys) }) else { return nil }
        return (given, points)
    }

    /// `y_{1} = 4` belongs to `x_{1} = 3`, and both together have to solve the system.
    mutating func numberedPair(_ claim: Claim) -> Finding? {
        guard state.known.count > 1 else { return nil }
        let claims: [Claim]
        switch claim {
        case .chain: claims = [claim]
        case .all(let all), .any(let all): claims = all
        default: return nil
        }
        let parts = claims.compactMap(SolutionPairs.Part.init)
        // x_{2} = -2 is a second solution below z = x^{2} and z_{1} = 4, z_{2} = 9: the letter z only stands for a part of the equation.
        guard !parts.isEmpty, parts.count == claims.count, state.trail.links.isEmpty, let (given, points) = crossings(), case let names = given.flatMap(\.exprs).variables, parts.allSatisfy({ names.contains($0.name) && !names.contains($0.latex) }) else { return nil }
        var pairs = state.pairs.flatMap { $0.equation == given[0] ? $0 : nil } ?? SolutionPairs(equation: given[0])
        for part in parts { pairs.points[part.index, default: [:]][part.name] = part.chain }
        state.pairs = pairs
        // x_{1} = 3, x_{2} = 4 below an equation in x are its solutions.
        if let x = state.claim.flatMap({ single($0.written) }), parts.allSatisfy({ $0.name == x && Int($0.index) != nil }) { return nil }
        // u_{1} = 4 on its own is a solution of what stands above.
        guard parts.contains(where: { pairs.points[$0.index]!.count > 1 || $0.index == "S" }) else { return nil }
        // y_{1} = 7-3 = 5
        for case .chain(let chain) in claims where chain.sides.count > 2 {
            guard zip(chain.exprs.dropFirst(), chain.exprs.dropFirst(2)).allSatisfy({ identity.compare($0, $1, explains: false).isEqual }) else { return nil }
        }
        var result = Finding.correct(), corrected: [String] = []
        for index in Set(parts.map(\.index)).sorted() {
            let own = parts.filter { $0.index == index }, (finding, right) = placed(pairs.points[index]!, after: Set(own.map(\.name)), given, points)
            if finding == .silent, result.rank == 1 { result = .silent }
            if finding.rank > 1, result.rank < 2 { result = finding }
            corrected += own.map { part in "\(part.latex)=\(right?[part.name]?.expr.latex ?? part.chain.exprs[1].latex)" }
            if finding.rank > 1, right == nil { corrected.append("") }
        }
        guard case .wrong(let mistake, _, let follows) = result else { return result }
        return .wrong(mistake, correction: corrected.contains("") ? nil : corrected.joined(separator: ",\\ "), follows: follows)
    }

    /// `y_{1} = 9, y_{2} = 1` for the curves `y_{1} = x^{2}` and `y_{2} = 2x+3` that meet at `x_{1} = 3` and `x_{2} = -1`: the numbers now belong to the points, not to the curves.
    func heightsOfCurves(_ claim: Claim) -> Finding? {
        let claims: [Claim] = if case .all(let all) = claim { all } else { [claim] }
        let parts = claims.compactMap(SolutionPairs.Part.init)
        guard !parts.isEmpty, parts.count == claims.count else { return nil }
        if let result = heights(parts) { return result }
        var result = Finding.correct(), right: [String] = []
        for part in parts {
            let curves = state.scope.values.filter { $0.key.hasPrefix(part.name + "_{") && $0.value.variables.count == 1 }.sorted { $0.key < $1.key }
            guard curves.count > 1, let own = curves.first(where: { $0.key == part.latex }), let x = own.value.variables.first, curves.allSatisfy({ $0.value.variables == [x] }) else { return nil }
            let place = "\(x)_{\(part.index)}"
            guard let at = state.found[place] ?? state.trail.values[place], at.variables.isEmpty else { return nil }
            let heights = curves.map { $0.value.replacing(x, with: at) }
            if heights.contains(where: { identity.compare($0, part.chain.exprs[1], isApproximate: true).isEqual }) { right.append("\(part.latex)=\(part.chain.exprs[1].latex)"); continue }
            guard heights.dropFirst().allSatisfy({ identity.compare($0, heights[0], explains: false).isEqual }) else { return nil }
            right.append("\(part.latex)=\(tidy(heights[0]).latex)")
            if result.rank == 1 { result = .wrong(Mistake(.substitution, "Put $\(place)=\(at.latex)$ into $\(own.value.latex)$ again.", weight: 5)) }
        }
        guard case .wrong(let mistake, _, _) = result else { return result }
        return .wrong(mistake, correction: right.joined(separator: ",\\ "))
    }

    /// `y_{1} = -2` for `f(x) = x^{3}-3x` at `x_{1} = 1`. The next line may be `x_{2} = -1`, so nothing else changes. If it does not fit, it may belong to another function, unless two of them meet there.
    private func heights(_ parts: [SolutionPairs.Part]) -> Finding? {
        let functions = state.scope.functions.values.filter { $0.parameters.count == 1 && $0.body.variables == Set($0.parameters) }
        guard !functions.isEmpty, let x = functions.first?.parameters.first, parts.allSatisfy({ part in part.name != x && !functions.contains { $0.parameters[0] != x } && !state.known.contains { $0.variables.contains(part.name) } }) else { return nil }
        let places = parts.map { part in state.trail.values["\(x)_{\(part.index)}"] }
        guard places.allSatisfy({ $0?.variables.isEmpty == true }) else { return nil }
        let heights = places.map { place in functions.map { $0.body.replacing(x, with: place!) } }
        let fits = zip(parts, heights).map { part, all in all.contains { identity.compare($0, part.chain.exprs[1], isApproximate: true).isEqual } }
        guard let i = fits.firstIndex(of: false) else { return .correct() }
        guard functions.count > 1, heights.allSatisfy({ all in all.dropFirst().allSatisfy { identity.compare(all[0], $0, explains: false).isEqual } }) else { return .silent }
        let simplest = state.scope.functions.filter { functions.contains($0.value) }.map { "\($0.key)(\(x))=\($0.value.body.latex)" }.min { ($0.count, $0) < ($1.count, $1) }!
        return .wrong(Mistake(.differentSolution, "Put $\(x)=\(places[i]!.latex)$ into $\(simplest)$ again to find $\(parts[i].name)$.", weight: 4), correction: zip(parts, heights).map { "\($0.latex)=\(tidy($1[0]).latex)" }.joined(separator: ",\\ "))
    }

    /// Whether these values belong to one solution, and the solution that was meant.
    ///
    /// - Parameter new: The letters whose values are new; the others were there before.
    func placed(_ values: [String: Chain], after new: Set<String>, _ given: [Chain], _ points: [Solver.Point]) -> (Finding, Solver.Point?) {
        let names = values.keys.sorted { a, b in new.contains(a) == new.contains(b) ? a < b : new.contains(b) }
        func fits(_ name: String, _ point: Solver.Point) -> Bool? { holds(.chain(values[name]!), at: [point]) }
        let verdicts = points.map { point in names.map { fits($0, point) } }
        if let i = verdicts.firstIndex(where: { $0.allSatisfy { $0 == true } }) { return (.correct(), points[i]) }
        guard !verdicts.contains(where: { !$0.contains(false) }), names.count > 1 else { return (.silent, nil) }
        let here = points.filter { fits(names[0], $0) == true }, first = values[names[0]]!
        guard let name = names.dropFirst().first(where: { name in here.allSatisfy { fits(name, $0) == false } }) else { return (.silent, nil) }
        let second = values[name]!
        /// Whether an equation holds with the values as they are.
        func isSolved(_ equation: Chain) -> Bool? {
            let put = equation.replacing(values.mapValues { $0.exprs[1] })
            guard put.variables.isEmpty, equation.variables.contains(name), equation.variables.contains(names[0]) else { return nil }
            return identity.compare(put.exprs[0], put.exprs[1], explains: false).isEqual
        }
        // The first value has a slip already.
        if here.isEmpty {
            let fault = state.claim?.fault
            // y_{1} = 5 for x_{1} = 2 and y = 2x+1 is a point of this line.
            if given.contains(where: { isSolved($0) == true && (fault != nil || $0.solvedName == name) }) { return (.correct(follows: fault), nil) }
            if fault == nil || first.exprs[1].hasDecimals || second.exprs[1].hasDecimals || first.relations != [.equal] { return (.silent, nil) }
        }
        let off = given.filter { isSolved($0) == false }, solved = off.filter { $0.solvedName == name }
        guard let equation = (solved.isEmpty ? off : solved).min(by: { $0.latex.count < $1.latex.count }) else { return (.silent, nil) }
        let isElsewhere = !here.isEmpty && points.contains { fits(name, $0) == true }, x = "$\(first.latex)$", y = "$\(second.latex)$"
        // Of three unknowns, any two may be the ones that fit.
        if points[0].count > 2, let mistake = misfit(.all(names.map { .chain(values[$0]!) }), given) { return (.wrong(mistake), here.count == 1 ? here[0] : nil) }
        let hint = isElsewhere ? "\(y) does not belong to \(x). Put \(x) into \(EquationDiagnosis.equation(equation.exprs[0], equation.exprs[1])) to see which value does." : "Put \(x) into \(EquationDiagnosis.equation(equation.exprs[0], equation.exprs[1])) again to find $\(name)$."
        return (.wrong(Mistake(.differentSolution, hint, weight: 4), follows: here.isEmpty ? state.claim?.fault : nil), here.count == 1 ? here[0] : nil)
    }

    /// `x = 3: y = 4` below a system
    mutating func pairOfSystem(_ claim: Claim, _ step: Step) -> Finding? {
        let values = step.conditions.map(plainValues).reduce(into: [:]) { $0.merge($1) { $1 } }
        guard !values.isEmpty, state.known.count > 1, let name = claim.chain?.solvedName, values[name] == nil, claim.exprs[1].variables.isEmpty, state.claim?.fault == nil, let (given, points) = crossings(), points[0].keys.contains(name), values.keys.allSatisfy(points[0].keys.contains) else { return nil }
        var chains = [name: claim.chain!]
        for (x, value) in values { chains[x] = Chain(.variable(x), .equal, value) }
        let (finding, right) = placed(chains, after: [name], given, points)
        guard case .wrong(let mistake, _, let follows) = finding else { return finding.rank == 1 ? finding : nil }
        return .wrong(mistake, correction: right?[name].map { "\(name)=\($0.expr.latex)" }, follows: follows)
    }

    /// `(3, 4)` or `S_{1}(3|4)` as a solution of a system: silent if it is another point, and `nil` if there is nothing wrong with it.
    ///
    /// - Parameters:
    ///   - isSure: Whether these have to be solutions. Any other point may have a name as well.
    ///   - isWhole: Whether these should be all solutions, as in a set.
    mutating func checkedPoints(_ all: [Claim], isSure: Bool, isWhole: Bool) -> Finding? {
        guard state.claim?.fault == nil, !state.worked.contains(where: { $0.fault != nil }), let (given, points) = crossings() else { return nil }
        let verdicts = all.map { holds($0, atOne: points) }
        guard !verdicts.contains(nil) else { return nil }
        let names = all[0].chains.compactMap(\.solvedName), tables = all.map { claim in Dictionary(claim.chains.map { ($0.solvedName ?? "", $0) }) { a, _ in a } }
        guard names.count > 1, tables.allSatisfy({ $0.count == names.count && $0[""] == nil }) else { return nil }
        func isSwapped(_ values: [String: Chain], _ point: Solver.Point) -> Bool {
            names.count == 2 && zip(names, names.reversed()).allSatisfy { a, b in point[b].map { abs($0.value - number(values[a]!.exprs[1])) < 1e-9 } ?? false }
        }
        /// How many of the coordinates are those of a solution, the first one before the others
        func matches(_ values: [String: Chain], _ point: Solver.Point) -> Int {
            let verdicts = names.map { holds(.chain(values[$0]!), at: [point]) == true }
            return !verdicts.contains(false) ? 100 : isSwapped(values, point) ? 50 : verdicts.reduce(0) { 2 * $0 + ($1 ? 1 : 0) }
        }
        // The solutions in the order of the page
        var rest = points, order: [Solver.Point] = []
        for values in tables { if let i = rest.indices.max(by: { matches(values, rest[$0]) < matches(values, rest[$1]) }) { order.append(rest.remove(at: i)) } }
        func text(_ points: [Solver.Point]) -> String { points.map { point in "\\left(\(names.map { point[$0]!.expr.latex }.joined(separator: ",\\ "))\\right)" }.joined(separator: ",\\ ") }
        guard let i = verdicts.firstIndex(of: false) else {
            let missing = points.filter { point in !tables.contains { matches($0, point) == 100 } }
            guard isWhole, !missing.isEmpty, points.count < 4, state.limits.isEmpty else { return nil }
            return .incomplete(Mistake(.lostSolution, "$\(text(missing))$ \(missing.count == 1 ? "solves" : "solve") the equations as well."), correction: "\\left\\{\(text(order + rest))\\right\\}")
        }
        let values = tables[i], swapped = points.first { isSwapped(values, $0) }
        guard isSure || swapped != nil || names.allSatisfy({ name in points.contains { holds(.chain(values[name]!), at: [$0]) == true } }) else { return .silent }
        let correction = points.count > 3 || points.count < all.count ? nil : text(all.count == 1 ? order : order + rest)
        if swapped != nil { return .wrong(Mistake(.differentSolution, "The values are swapped: $\(names[0])$ comes first, then $\(names[1])$.", weight: 4), correction: correction) }
        // L = \{(3|2)\} below x = 3 and y = 1
        let own = names.compactMap { name in state.found[name].map { (name, $0, holds(.chain(values[name]!), at: [[name: Root(value: number($0), expr: $0)]])) } }
        if all.count == 1, own.count == names.count, own.filter({ $0.2 == false }).count == 1, let (name, value, _) = own.first(where: { $0.2 == false }) {
            return .wrong(Mistake(.differentSolution, "Above you found $\(name)=\(value.latex)$.", weight: 4), correction: correction)
        }
        if case .wrong(let mistake, _, _) = placed(values, after: [], given, points).0 { return .wrong(mistake, correction: correction) }
        return misfit(all[i], given).map { .wrong($0, correction: correction) }
    }

    private func holds(_ claim: Claim, atOne points: [Solver.Point]) -> Bool? {
        let verdicts = points.map { point in claim.chains.map { holds(.chain($0), at: [point]) } }
        return verdicts.contains { $0.allSatisfy { $0 == true } } ? true : verdicts.allSatisfy { $0.contains(false) } ? false : nil
    }
}
