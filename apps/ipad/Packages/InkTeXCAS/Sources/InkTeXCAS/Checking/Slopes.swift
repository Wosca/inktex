import Foundation

/// The derivatives that stand on the page, as they were written and as they should be.
struct Slopes: Equatable {
    struct Entry: Equatable {
        /// `f`
        var name: String
        /// The letters by which it was differentiated, in order: `["x", "x"]` for `f''`.
        var path: [String]
        /// The formula of the function at that time. `nil` if there is none.
        var body: Expr?
        var value: Strand<Expr>
    }

    /// `y' = 2\cdot 1+3`: the slope at a point, as it stands on the page
    struct Value: Equatable {
        var name: String
        var path: [String]
        var written: Expr
        var line: Int
    }

    /// `f'(x) = a` with another derivative than a. The next line may show that it was an equation for a place.
    struct Doubt: Equatable {
        var right: Expr
        var written: Expr
        var line: Int
    }

    var value: Value?
    var doubt: Doubt?
    private(set) var entries: [Entry] = []
    /// The equation that was differentiated last, and the line with rates that came out: `x^{2}+y^{2} = 25` and `2x+2y\frac{dy}{dx} = 0`.
    var source: Chain?
    var rates: Strand<Chain>?
    /// The last line was about `\partial`, where the other letters stay constant.
    var isPartial = false
    /// The points at which the function and its derivative were worked out.
    var touches: [Touch] = []
    /// Values at one moment: `r = 5`, and `\frac{dr}{dt} = 3` under the name `\dot{r}`.
    var facts: [String: Fact] = [:]
    /// `x^{2}` for y after `y = x^{2}` and `y = 9`.
    var curves: [String: Expr] = [:]
    /// Other formulas with the same name, as for the two curves `y = x^{2}` and `y = 2x+3`.
    var others: [String: [Expr]] = [:]
    /// The number that a letter had last: 3 after `x = 3`.
    var values: [String: Expr] = [:]
    /// The last point on the page, `(3, 9)`.
    var place: [Expr]?

    /// The letters whose primes mean change with time, from `A' = 2\pi rr'` on.
    var timed: Timed?

    struct Timed: Equatable {
        var names: Set<String>
        var line: Int
    }

    struct Fact: Equatable {
        var value: Expr
        var line: Int
    }

    /// What the student wrote last for this derivative.
    func last(_ name: String, _ path: [String], of body: Expr?) -> Strand<Expr>? {
        entries.last { $0.name == name && $0.path == path && $0.body == body }?.value
    }

    mutating func add(_ entry: Entry) {
        entries.removeAll { $0.name == entry.name && $0.path == entry.path }
        entries = entries.suffix(11) + [entry]
    }

    mutating func forgetLast() { _ = entries.popLast() }

    /// The entry that a line starting with `=` goes on from.
    mutating func update(from old: Strand<Expr>?, to new: Strand<Expr>?) {
        guard let new, let i = entries.indices.last, entries[i].value == old else { return }
        entries[i].value = new
    }
}

/// A derivative as it stands on the left: `f'(x)`, `f''(2)`, `\frac{dy}{dx}`, `f_{xy}(1,2)`.
struct Slope {
    var name: String
    var path: [String]
    /// The values put in for the letters. Empty for the derivative as a function.
    var point: [String: Expr] = [:]
    /// What is differentiated, with everything known put in. `nil` if there is no formula for it.
    var body: Expr?
    /// `x'(t)` for a curve `x(t), y(t)`, where `\frac{dy}{dx} = \frac{y'(t)}{x'(t)}`.
    var pace: Expr?
    /// `f'` for the only function on the page, which is called y there.
    var isGuess = false

    /// Differentiates once by one of the letters.
    func derived(_ e: Expr, by x: String) -> Expr {
        let slope = e.differentiated(by: x)
        return pace.map { .quotient(slope, $0) } ?? slope
    }

    /// Under which name it is remembered. `\frac{dy}{dx}` and `\frac{dy}{dt}` of a curve have the same path.
    var key: String { pace == nil ? name : name + "/" }

    /// The right derivative, before anything is put in.
    var formula: Expr? {
        guard let body else { return nil }
        let result = path.reduce(body) { derived($0, by: $1) }
        return result.isUndefined || result.size(limit: 400) >= 400 ? nil : result
    }

    /// The letters of the function and of its derivative.
    var letters: Set<String> { (body?.variables ?? []).union(path) }

    func placed(_ e: Expr) -> Expr { point.isEmpty ? e : e.replacing(point) }
}

/// Lines with derivatives.
extension Judge {
    /// Judges a line if it is about calculus; `nil` leaves it to the rules for any other line.
    mutating func slopes(_ chain: Chain, _ step: Step) -> Finding? {
        guard chain.sides.count > 1, chain.modulus == nil, !state.hasMatrixLetters else { return nil }
        noteTouch(chain)
        if let result = tangent(chain, step) { return result }
        if let result = twoSlopes(chain) { return result }
        let isHere = slopeHere(chain)
        if chain.sides.count == 2, let isHere { return isHere }
        if isHere == nil, let result = slopeThere(chain, step) { return result }
        guard let left = chain.left?.expr else {
            // `= 6x` below `f'(x) = 2x+4x`
            guard let old = state.expression, state.slopes.entries.last?.value == old else { return nil }
            return links(chain, from: 0, step)
        }
        // 0 = y' = 2x-4
        if left.isZero, chain.sides.count > 2, chain.relations.allSatisfy({ $0 == .equal }), let rate = chain.sides[1]?.expr, slope(rate) != nil { return slopes(Chain(chain.sides.dropFirst() + [chain.sides[0]], chain.relations), step) }
        // m = f'(3) = 10 is about f'(3) = 10.
        if left.name != nil, chain.sides.count > 2, chain.relations.allSatisfy({ $0 == .equal }), let rate = chain.sides[1]?.expr, slope(rate)?.point.isEmpty == false {
            var other = self
            let found = other.slopes(Chain(Array(chain.sides.dropFirst()), Array(chain.relations.dropFirst())), step)
            switch found {
            case .wrong?, .correct(_, _?)?:
                let whole = self.chain(chain, step)
                if case .correct = whole { return whole }
                state = other.state
                return found
            default: break
            }
        }
        if case .matrix(let rows) = left { return gradient(rows.flatMap { $0 }, chain, step) }
        if let slope = slope(left), let result = judge(slope, chain, step) {
            if result == .silent, let isHere { return isHere }
            return isHere == nil && chain.sides.count > 2 && result.isAccepted && isElsewhere(chain) ? mixedPlace(chain) ?? .silent : result
        }
        let result = slopeAtPoint(chain) ?? motion(left, chain, step) ?? implicit(chain, step)
        guard isHere == nil, chain.sides.count > 2 else { return result }
        if result?.isAccepted == true { _ = slopeHere(chain) }
        // y' = -\frac{x}{y} = -\frac{4}{3} at (3, 4)
        if result?.rank ?? 0 < 1, isElsewhere(chain), let mixed = mixedPlace(chain) { return mixed }
        guard result == nil, isElsewhere(chain) else { return result }
        let whole = self.chain(chain, step)
        return whole.isAccepted ? .silent : whole
    }

    /// `-\frac{x}{y} = -\frac{3}{6}` at (3, 4): one of the two is put in rightly.
    private func mixedPlace(_ chain: Chain) -> Finding? {
        for (a, b) in zip(chain.exprs.dropFirst(), chain.exprs.dropFirst(2)) where a.variables.count == 2 && b.variables.isEmpty {
            let known = a.variables.reduce(into: [String: Expr]()) { $0[$1] = self.known($1) }
            guard let own = a.values(in: b), known.count == 2, own.count == 2, case let off = own.filter({ Compare.values($1, known[$0]!) == .different }), off.count == 1, let (name, value) = off.first, Compare.values(value.unsigned.1, known[name]!.unsigned.1) == .different else { continue }
            // Another point of the curve
            if let curve = state.slopes.source, identity.compare(curve.exprs[0].replacing(own), curve.exprs[1].replacing(own), explains: false).isEqual { return nil }
            return .wrong(Mistake(.substitution, "Above, $\(name)=\(known[name]!.latex)$. Here \(value.inline) is put in for it.", weight: 5), correction: tidy(a.replacing(known)).latex)
        }
        return nil
    }

    /// `\nabla f = (2x+3y, 3x)`, one component after the other.
    private mutating func gradient(_ left: [Expr], _ chain: Chain, _ step: Step) -> Finding? {
        guard chain.relations[0] == .equal, let right = chain.sides[1]?.expr, case let slopes = left.compactMap({ slope($0) }), slopes.count == left.count, let parts = right.components(left.count) else { return summed(left, chain) }
        var results: [Finding] = [], strands: [Strand<Expr>] = []
        for (slope, part) in zip(slopes, parts) {
            guard let result = judge(slope, Chain([Side(.zero), Side(part)], [.equal]), step) else { return nil }
            results.append(result)
            strands.append(state.expression ?? Strand(written: part, line: line))
        }
        func matrix(_ all: [Expr]) -> Expr { .matrix(all.map { [$0] }) }
        let fault = strands.compactMap(\.fault).first
        state.expression = Strand(written: matrix(strands.map(\.written)), truth: fault == nil ? nil : matrix(strands.map { $0.truth ?? $0.written }), fault: fault, line: line)
        var result = results.dropFirst().reduce(results[0], Finding.worse)
        if results.contains(.silent), result.rank == 1 { result = .silent }
        if case .wrong(let mistake, _, let follows) = result, let i = results.firstIndex(of: result) {
            // The components in order, one of them put right.
            let right = zip(results, parts).map { finding, part -> String in if case .wrong(_, let correction?, _) = finding { return correction } else { return part.latex } }
            var named = mistake
            named.hint = "Component \(i + 1): " + mistake.hint
            // (3x, 2x+3y) for (2x+3y, 3x)
            if parts.count == 2, let first = strands[0].truth, let second = strands[1].truth, Compare.values(first, parts[1]) == .equal, Compare.values(second, parts[0]) == .equal {
                named.hint = "The two components have changed places: \(left[0].inline) comes first, then \(left[1].inline)."
            }
            result = .wrong(named, correction: "\\begin{pmatrix}" + right.joined(separator: "\\\\") + "\\end{pmatrix}", follows: follows)
        }
        guard chain.sides.count > 2 else { return result }
        return .worse(result, self.chain(Chain([nil] + chain.sides.dropFirst(2), Array(chain.relations.dropFirst())), step))
    }

    /// `\nabla f = 2x+2y`
    private mutating func summed(_ left: [Expr], _ chain: Chain) -> Finding? {
        guard chain.relations[0] == .equal, let right = chain.sides[1]?.expr, !right.hasMatrix, !right.hasOpenPart, right.variables.isDisjoint(with: ["i", "j", "k"]) else { return nil }
        let parts = left.compactMap { slope($0) }.compactMap { slope in slope.formula.map(slope.placed) }
        guard parts.count == left.count, Compare.values(.sum(parts), right).isEqual else { return nil }
        let shaped = parts.map { DerivativeDiagnosis(algebra: algebra, budget: budget).shaped($0).latex }
        return .wrong(Mistake(.derivative, "The gradient is a vector with one component for each letter. The partial derivatives are not added.", weight: 6), correction: "\\begin{pmatrix}" + shaped.joined(separator: "\\\\") + "\\end{pmatrix}")
    }

    // MARK: What stands on the left

    /// Reads a side as a derivative of something on this page.
    func slope(_ e: Expr) -> Slope? {
        switch e {
        case .apply(let name, let order, let arguments) where order > 0 && arguments.count == 1 && order < 9:
            return slope(name, order, arguments[0])
        case .derivative(let a, let x, let order):
            if let name = a.name, name != x { return slope(name, order, .variable(x)) }
            if case .apply(let name, 0, let arguments) = a, arguments == [.variable(x)] { return slope(name, order, .variable(x)) }
            guard var inner = slope(a), inner.point.isEmpty, inner.pace == nil else { return nil }
            inner.path += Array(repeating: x, count: order)
            return inner
        case .evaluated(let a, let x, nil, let to):
            guard var inner = slope(a), inner.point.isEmpty else { return nil }
            if case .matrix(let rows) = to {
                guard let f = state.scope.functions[inner.name], f.parameters.count == rows.count, rows.allSatisfy({ $0.count == 1 }) else { return nil }
                inner.point = Dictionary(zip(f.parameters, rows.map { $0[0] }), uniquingKeysWith: { a, _ in a })
                return inner
            }
            guard inner.path.last == x || inner.pace != nil else { return nil }
            inner.point = [x: to]
            return inner
        case .variable(let name): return partial(name, [])
        case .apply(let name, 0, let arguments) where arguments.count > 1: return partial(name, arguments)
        default: return nil
        }
    }

    func slope(_ name: String, _ order: Int, _ argument: Expr) -> Slope? {
        func path(_ x: String) -> [String] { Array(repeating: x, count: order) }
        if let f = state.scope.functions[name] {
            let body = state.scope.resolve(f.body)
            if f.parameters.count > 1 {
                guard let x = argument.name, f.parameters.contains(x) else { return nil }
                return Slope(name: name, path: path(x), body: body)
            }
            let x = f.parameter
            return Slope(name: name, path: path(x), point: argument == .variable(x) ? [:] : [x: argument], body: whole(body, by: x))
        }
        // u' next to u = \frac{y}{x} in a differential equation: y depends on x as well.
        if let value = state.scope.values[name], !value.variables.isDisjoint(with: state.scope.moving.subtracting([name])) { return nil }
        if let value = curveValue(name), !value.depends(on: name), !value.hasMatrix {
            if let x = argument.name {
                // y = \sin(x^{2}) = \sin u: the slope by x comes from the first one.
                let value = value.depends(on: x) ? value : formula(of: name, by: x) ?? value, body = whole(value, by: x)
                if body.depends(on: x) || value.variables.isEmpty { return Slope(name: name, path: path(x), body: body, isGuess: curveValue(name) != state.scope.values[name] && !state.slopes.entries.contains { $0.name == name && $0.body == value }) }
                // y' for y = t^{2}
                if x == "x", state.scope.values[x] == nil, state.scope.functions[x] == nil, value.variables.count == 1, let t = value.variables.first { return Slope(name: name, path: path(t), body: value) }
                return parametric(name, value, x, path(x))
            }
            guard argument.variables.isEmpty, value.variables.count == 1, let x = value.variables.first else { return nil }
            return Slope(name: name, path: path(x), point: [x: argument], body: value)
        }
        // f' for the function that was only called y, and the other way round.
        let known = Array(state.scope.functions.filter { $0.value.parameters.count == 1 }.keys) + state.scope.values.filter { $0.key == "y" }.keys
        if ["f", "y"].contains(name), known.count == 1, known[0] != name, ["f", "y"].contains(known[0]), var other = slope(known[0], order, argument) {
            other.isGuess = true
            return other
        }
        let x = argument.name ?? state.slopes.entries.last { $0.name == name }?.path.first ?? "x"
        return Slope(name: name, path: path(x), point: argument.name == nil ? [x: argument] : [:])
    }

    /// What the page says about `y` with this letter: `(2x-1)^{3}` for `y = (2x-1)^{3} = u^{3}`
    func formula(of name: String, by x: String) -> Expr? {
        state.known.lazy.filter { $0.isEquation && $0.left?.expr.name == name }.flatMap { $0.exprs.dropFirst() }.first { $0.depends(on: x) && !$0.depends(on: name) && !$0.usesCalculus && !$0.hasOpenPart && !$0.hasMatrix }
    }

    /// With `u = 2x+1` and the like put in, so that it shows how it depends on x.
    private func whole(_ e: Expr, by x: String) -> Expr {
        var e = e
        for _ in 0..<4 {
            let inner = e.variables.filter { name in name != x && (state.scope.values[name].map { !$0.depends(on: name) && !$0.hasMatrix } ?? false) }
            let isWithout = !e.depends(on: x), values = state.scope.values.filter { inner.contains($0.key) && (isWithout || $0.value.depends(on: x)) }
            if values.isEmpty { break }
            e = e.replacing(values)
        }
        return e
    }

    /// `x = t^{2}`, `y = t^{3}`
    private func parametric(_ name: String, _ value: Expr, _ x: String, _ path: [String]) -> Slope? {
        guard path.count < 3 else { return nil }
        let other = state.scope.values[x] ?? state.scope.functions[x].flatMap { $0.parameters.count == 1 ? $0.body : nil }
        guard let other, other.variables.count == 1, let t = other.variables.first, value.variables == [t], t != name else { return nil }
        let pace = other.differentiated(by: t)
        guard !pace.isUndefined, !pace.isZero else { return nil }
        return Slope(name: name, path: path.map { _ in t }, body: value, pace: pace)
    }

    /// `f_{x}`, `f_{xy}(1,2)`, and `z_{x}` for `z = x^{2}y`
    private func partial(_ name: String, _ arguments: [Expr]) -> Slope? {
        guard let at = name.range(of: "_{"), name.hasSuffix("}") else { return nil }
        let base = String(name[..<at.lowerBound]), path = name[at.upperBound...].dropLast().map(String.init)
        guard !path.isEmpty, path.count < 5 else { return nil }
        var names: [String], body: Expr
        if let f = state.scope.functions[base], f.parameters.count > 1 { (names, body) = (f.parameters, f.body) }
        else if let value = state.scope.values[base], value.variables.isSuperset(of: path), value.variables.isSubset(of: Scope.places), !value.depends(on: base) { (names, body) = (value.variables.sorted(), value) }
        else { return nil }
        guard path.allSatisfy(names.contains), arguments.isEmpty || arguments.count == names.count else { return nil }
        let point = Dictionary(zip(names, arguments), uniquingKeysWith: { a, _ in a }).filter { $1 != .variable($0) }
        return Slope(name: base, path: path.sorted(), point: point, body: state.scope.resolve(body))
    }

    // MARK: What the page says about it

    /// The derivative as the student has it so far: written in this line's order, or one order lower.
    private func own(_ slope: Slope) -> Strand<Expr>? {
        if let same = state.slopes.last(slope.key, slope.path, of: slope.body) { return same }
        guard slope.path.count > 1 else { return nil }
        for i in slope.path.indices.reversed() {
            var path = slope.path
            let x = path.remove(at: i)
            guard let lower = state.slopes.last(slope.key, path, of: slope.body), lower.fault != nil || slope.body == nil else { continue }
            let next = slope.derived(lower.written, by: x)
            guard !next.isUndefined else { return nil }
            return Strand(written: next, truth: lower.truth.map { slope.derived($0, by: x) }, fault: lower.fault, line: lower.line)
        }
        return nil
    }

    /// Everything known put in: `5u^{4}\cdot 2` with `u = 2x+1`.
    private func opened(_ e: Expr, _ slope: Slope) -> Expr {
        let x = slope.path[0], names = e.variables.filter { $0 != x && state.scope.values[$0].map { !$0.hasMatrix } == true }
        // 3u^{2}\cdot u': first the derivative by its own letter, then u
        return names.isEmpty ? e : whole(worked(e), by: x)
    }

    mutating func judge(_ slope: Slope, _ raw: Chain, _ step: Step) -> Finding? {
        guard let side = raw.sides[1]?.expr else { return nil }
        let new = state.scope.resolve(side), own = own(slope), formula = slope.formula
        // \frac{dx}{dt} = 2 after x = 6: that was a value at one moment.
        if state.scope.functions[slope.name] == nil, let body = slope.body, body.variables.isEmpty, !new.isZero { return nil }
        guard !new.hasMatrix, formula != nil || own != nil && slope.body == nil else {
            keep(slope, new, nil, after: nil)
            return nil
        }
        // What it should be, and what it is if the student goes on from the own derivative.
        let letters = new.variables.union(slope.path), truth = filled(formula ?? own!.written, keeping: letters), right = slope.placed(truth), mine = own.map { slope.placed(filled($0.written, keeping: letters)) }
        let strand = Strand(written: mine ?? right, truth: own?.fault == nil ? nil : right, fault: own?.fault, line: line)
        guard raw.relations[0].claimsEquality else {
            guard raw.relations[0].isInequality else { return nil }
            return demand(strand, raw.relations[0], Side(new, latex: raw.sides[1]!.latex), step)
        }
        // F(x) = \int_{1}^{x^{2}}f(t)\,dt with an f that nobody knows
        if slope.path.count == 1, slope.pace == nil, slope.point.isEmpty, let body = slope.body, case .integral = body, body.hasUnknownFunction, case .wrong(let mistake, _, _)? = generalRule(.derivative(body, by: slope.path[0], order: 1), new) {
            state.expression = Strand(written: new, truth: right, fault: line, line: line)
            return .wrong(mistake, correction: right.neat.latex)
        }
        guard !new.hasOpenPart else { return behind(slope, raw, step) }
        var result: Finding?
        if identity.compare(right, new, explains: false).isEqual || isSameForPositive(right, new, slope.path[0]) {
            result = .correct()
            state.expression = Strand(written: new, line: line)
        } else if let mine, own?.fault != nil, identity.compare(mine, new, explains: false).isEqual {
            result = .correct(follows: own?.fault)
            state.expression = Strand(written: new, truth: right, fault: own?.fault, line: line)
        } else if let finding = misplaced(slope, mine ?? right, right, new) ?? again(slope, new) {
            state.slopes.value = .init(name: slope.key, path: slope.path, written: new, line: line)
            state.expression = Strand(written: new, line: line)
            return raw.sides.count > 2 ? .worse(finding, links(raw, from: 1, step)) : finding
        } else if isAsked(slope, right, new) || raw.sides.count == 2 && isEquation(slope, side) {
            result = demand(strand, .equal, Side(new, latex: raw.sides[1]!.latex), step)
            return raw.sides.count > 2 ? links(raw, from: 1, step) : result
        } else if let other = otherCurve(slope, new) {
            return judge(other, raw, step)
        } else {
            result = differs(slope, truth, own, new, step)
        }
        if case .wrong(let mistake, let correction, let follows)? = result, mistake.weight < 5, let above = own?.written ?? formula, let left = raw.left, let again = putInAgain(above, truth, Chain([left, Side(above)], [.equal])) { result = .wrong(again, correction: correction, follows: follows) }
        guard let result else { return behind(slope, raw, step) }
        keep(slope, new, state.expression, after: result)
        if raw.sides.count == 2, slope.point.isEmpty, own?.fault == nil, result.rank == 3 { state.slopes.doubt = .init(right: right, written: new, line: line) }
        return raw.sides.count > 2 ? .worse(result, links(raw, from: 1, step, of: slope)) : result
    }

    /// `\frac{dy}{dx} = \frac{dy}{du}\cdot\frac{du}{dx} = 6(2x-1)^{2}` and `y' = -\frac{x}{y} = -\frac{x}{\sqrt{1-x^{2}}}`: the first link says nothing yet, the next one does.
    private mutating func behind(_ slope: Slope, _ raw: Chain, _ step: Step) -> Finding? {
        guard raw.sides.count > 2, slope.body != nil, raw.relations[1].claimsEquality, slope.formula?.isZero == false, let link = raw.sides[1]?.expr else { return nil }
        // \gamma' = \frac{1}{\sqrt{1-v'^{2}}} is about another v.
        guard !link.contains(where: { if case .apply(let name, 1..., _) = $0 { return slope.letters.contains(name) } else { return false } }) else { return nil }
        let before = state
        if let result = judge(slope, Chain([raw.sides[0]] + raw.sides.dropFirst(2), Array(raw.relations.dropFirst())), step), result != .silent { return result }
        state = before
        return nil
    }

    /// `y' = 5` below `y' = 2\cdot 1+3`
    private mutating func again(_ slope: Slope, _ new: Expr) -> Finding? {
        guard let last = state.slopes.value, last.line == line - 1, last.name == slope.key, last.path == slope.path, slope.point.isEmpty, new.variables.isEmpty else { return nil }
        let before = state, finding = rewrite(Strand(written: last.written, line: line), new, isCertain: true)
        if finding == .silent { state = before }
        return finding == .silent ? nil : finding
    }

    /// `V' = 13` below `V' = 3x^{2}` and `x = 2`: a value at the place that stands right above.
    private func misplaced(_ slope: Slope, _ own: Expr, _ truth: Expr, _ new: Expr) -> Finding? {
        let x = slope.path[0]
        guard new.variables.isEmpty, !new.isZero, slope.point.isEmpty, slope.pace == nil, own.variables == [x], let above = state.claim, above.line == line - 1, let chain = above.written.chain, chain.isEquation, chain.solvedName == x, let place = chain.right?.expr, place.rational != nil,
              case let value = tidy(own.replacing(x, with: place)), value.rational != nil else { return nil }
        if identity.compare(value, new, explains: false).isEqual { return .correct(follows: own == truth ? nil : above.fault) }
        guard Compare.values(value, new) == .different, case let (a, b) = (number(value), number(new)), a == a.rounded() && !new.hasDecimals || abs(a - b) > 0.06 * max(1, abs(a)) else { return nil }
        return .wrong(Mistake(.substitution, "Put $\(x)=\(place.latex)$ into \(own.inline) again.", weight: 5), correction: own.hasDecimals ? String(format: "%.4g", number(truth.replacing(x, with: place))) : tidy(truth.replacing(x, with: place)).latex)
    }

    /// `y' = 2x` belongs to the first of the curves `y = x^{2}` and `y = 2x+3`, which had no derivative so far.
    private mutating func otherCurve(_ slope: Slope, _ new: Expr) -> Slope? {
        guard let all = state.slopes.others[slope.name], state.scope.functions[slope.name] == nil, slope.point.isEmpty, slope.pace == nil, let current = state.scope.values[slope.name] else { return nil }
        for (i, body) in all.enumerated() where body != slope.body && state.slopes.last(slope.name, slope.path, of: body) == nil && budget.check() {
            var other = slope
            other.body = body
            guard let right = other.formula, identity.compare(right, new, explains: false).isEqual else { continue }
            (state.scope.values[slope.name], state.slopes.others[slope.name]![i]) = (body, current)
            return other
        }
        return nil
    }

    /// `\frac{\pi}{\sqrt{Lg}}` for the derivative of `2\pi\sqrt{\frac{L}{g}}`: the same as long as g is positive.
    private func isSameForPositive(_ right: Expr, _ new: Expr, _ x: String) -> Bool {
        let constants = right.variables.subtracting([x])
        guard !constants.isEmpty, constants.count < 5, new.variables == right.variables, new.contains(where: { if case .root = $0 { return true } else { return false } }), !right.usesCalculus, !new.usesCalculus else { return false }
        let squares = Dictionary(uniqueKeysWithValues: constants.map { ($0, Expr.power(.variable($0), 2)) })
        return Compare.values(right.replacing(squares), new.replacing(squares)).isEqual
    }

    /// Whether `f'(x) = 0` asks for a place, instead of saying what the derivative is.
    private func isAsked(_ slope: Slope, _ right: Expr, _ new: Expr) -> Bool {
        guard new.variables.isEmpty, !right.variables.isEmpty else { return false }
        // \frac{d^{2}y}{dx^{2}} = \frac{3}{2} for x = t^{2}, y = t^{3}: \frac{dy}{dx} was differentiated by t.
        if slope.pace != nil, slope.path.count == 2, !new.isZero, DerivativeDiagnosis(algebra: algebra, budget: budget).parametric(slope, new).weight > 5 { return false }
        if new.rational.map({ Expr($0) == new }) == true || new.hasDecimals || !slope.point.isEmpty { return true }
        switch new.unsigned.1 {
        case .product, .sum: break
        case .quotient: if let body = slope.body, DerivativeDiagnosis(algebra: algebra, budget: budget).slip(body, slope.path[0], new) != nil { return false } else { return true }
        default: return true
        }
        // f'(x) = 2\cdot 3 = 6 with the value for x put in
        var values = [Expr](), known = [Expr]()
        new.visit { if $0.rational != nil { values.append($0) } }
        for x in right.variables.sorted() { if let value = state.found[x] ?? state.scope.values[x] { known.append(value) } }
        return (values + known).contains { value in right.variables.sorted().contains { identity.compare(right.replacing($0, with: value), new, explains: false).isEqual } }
    }

    /// `2x+a = a` below `f'(x) = a`: that was an equation for a place, and it goes on from there.
    mutating func settleDoubt(_ claim: Claim) {
        guard let doubt = state.slopes.doubt else { return }
        state.slopes.doubt = nil
        guard doubt.line == line - 1, let chain = claim.chain, chain.isEquation, chain.sides.count == 2, let i = chain.exprs.firstIndex(where: { state.scope.resolve($0) == doubt.written }),
              identity.compare(doubt.right, state.scope.resolve(chain.exprs[1 - i]), explains: false).isEqual else { return }
        cleared.pose(doubt.line)
        state.slopes.forgetLast()
        state.expression = nil
        state.claim = Strand(written: .chain(Chain([Side(doubt.right), Side(doubt.written)], [.equal])), line: doubt.line)
    }

    /// `f'(x) = f(x)`, `f'(x) = g'(x)` and `f_{x} = f_{y}` ask where two known functions are the same.
    private func isEquation(_ slope: Slope, _ side: Expr) -> Bool {
        guard slope.point.isEmpty, slope.pace == nil, let x = slope.path.last else { return false }
        let factors = side.unsigned.1.factors.filter { $0.rational == nil }
        // \frac{\partial f}{\partial x} = \frac{\partial f}{\partial y}
        if factors.count == 1, let other = self.slope(factors[0]), other.name == slope.name, other.path != slope.path, slope.letters.isSuperset(of: other.path) { return true }
        func isCall(_ e: Expr, of name: String? = nil) -> Bool {
            guard case .apply(let f, _, [.variable(x)]) = e, name == nil || name == f else { return false }
            return state.scope.functions[f] != nil
        }
        return side.contains { isCall($0, of: slope.name) } || factors.count == 1 && isCall(factors[0])
    }

    /// `f'(x) = 0` or `f''(x) > 0`: an equation or inequality to be solved, for the derivative that the student has.
    private mutating func demand(_ strand: Strand<Expr>, _ relation: Relation, _ value: Side, _ step: Step) -> Finding {
        let written = tidyIfOpen(strand.written)
        if written.variables.isEmpty, value.expr.variables.isEmpty, relation.isInequality { return sign(written, relation, value.expr) }
        let own = Chain([Side(written), value], [relation])
        condition(own)
        guard let fault = strand.fault, let truth = strand.truth else { return .silent }
        state.claim = Strand(written: .chain(own), truth: .chain(Chain([Side(tidyIfOpen(truth)), value], [relation])), fault: fault, line: line)
        return .silent
    }

    private func tidyIfOpen(_ e: Expr) -> Expr { e.usesCalculus ? tidy(worked(e)) : e.neat }

    /// `f''(1) = 2 < 0`: whether the numbers are in that order.
    private func sign(_ a: Expr, _ relation: Relation, _ b: Expr) -> Finding {
        let (p, q) = (number(a), number(b))
        guard p.isFinite, q.isFinite, abs(p - q) > 1e-9 * max(1, abs(p), abs(q)) || relation.isStrict && algebra.form(a) == algebra.form(b) else { return .silent }
        let holds = relation == .less || relation == .lessOrEqual ? p < q : p > q
        if holds { return .correct() }
        let words = p == q ? "\(tidy(a).inline) is equal to \(b.inline)" : "\(tidy(a).inline) is \(p < q ? "less" : "greater") than \(b.inline)"
        return .wrong(Mistake(.inequalityFlip, "Check the inequality sign: \(words)."))
    }

    /// The links of a chain behind side `start`, which go on from `state.expression`. Every side of a chain for `slope` is this derivative.
    mutating func links(_ chain: Chain, from start: Int, _ step: Step, of slope: Slope? = nil) -> Finding {
        var result = Finding.silent
        for i in start..<(chain.sides.count - 1) {
            guard var next = chain.sides[i + 1], let old = state.expression else { continue }
            if state.hasBareLimit, case .limit(_, let h, let to, let side) = old.written, next.expr.depends(on: h) { next.expr = .limit(next.expr, by: h, to: to, side: side) }
            let relation = chain.relations[i], new = state.scope.resolve(next.expr)
            var finding = Finding.silent
            if relation.isInequality || relation.claimsEquality && isCondition(old.written, new) && !new.isInfinite && slope?.formula?.variables.isEmpty != true {
                finding = demand(Strand(written: old.written, truth: old.truth, fault: old.fault, line: line), relation, Side(new, latex: next.latex), step)
                if relation.isInequality { state.expression = Strand(written: new, line: line) }
            } else {
                let before = state
                finding = self.chain(Chain([nil, next], [relation]), step)
                // -\frac{1}{u^{2}} = -\frac{1}{(x^{2}+1)^{2}} with a u that is only meant cannot be compared.
                let isMeant = slope.map { !old.written.variables.subtracting(new.variables).isSubset(of: $0.letters) } ?? false
                if let slope, relation == .equal, !finding.isAccepted || finding == .silent, isMeant || saysLittle(finding) || chain.sides[i].map(\.expr).map(isPlainRate) == true {
                    // What the link left behind is no reason to doubt the comparison.
                    let after = state
                    state = before
                    if let own = direct(slope, from: old, new, step), own != .silent || isMeant { finding = own } else { state = after }
                }
                state.slopes.update(from: old, to: state.expression)
            }
            // y' = 2x-4 = 0 asks for a place. Nothing is left open there.
            let isQuestion = new.isZero && !old.written.variables.isEmpty
            if finding == .silent, relation == .equal, !isQuestion { (state.openLinks, state.hasOpenEnd) = (state.openLinks + 1, i == chain.sides.count - 2) }
            result = .worse(result, finding)
        }
        return result
    }

    /// `v'(t) = 5t` is the step in which the derivative was worked out.
    func isPlainRate(_ e: Expr) -> Bool { if case .apply(_, 1..., _) = e { return true } else if case .derivative = e { return true } else { return false } }

    /// Nothing at all, or only that two values differ: which rule was missed says more.
    private func saysLittle(_ finding: Finding) -> Bool {
        if case .wrong(let mistake, _, _) = finding { return mistake.kind == .notEqual }
        return finding == .silent
    }

    /// `= 6(2x-1)^{2}` after `\frac{dy}{dx} = 3u^{2}\cdot u'`: a link with rates or letters of its own that says nothing is compared with the derivative itself.
    private mutating func direct(_ slope: Slope, from old: Strand<Expr>, _ new: Expr, _ step: Step) -> Finding? {
        guard old.fault == nil, slope.point.isEmpty, let formula = slope.formula, !new.hasOpenPart, new.depends(on: slope.path[0]) || formula.variables.isEmpty || new != opened(new, slope) else { return nil }
        guard old.written.usesCalculus || !old.written.variables.isSubset(of: slope.letters) else { return nil }
        if identity.compare(formula, opened(new, slope), explains: false).isEqual {
            state.expression = Strand(written: new, line: line)
            return .correct()
        }
        return differs(slope, formula, nil, new, step)
    }

    private mutating func keep(_ slope: Slope, _ new: Expr, _ strand: Strand<Expr>?, after finding: Finding?) {
        guard slope.point.isEmpty, !new.hasOpenPart, !new.usesCalculus, !new.depends(on: slope.name), new.depends(on: slope.path[0]) || finding != nil || slope.body == nil && !new.variables.isEmpty else { return }
        state.slopes.add(.init(name: slope.key, path: slope.path, body: slope.body, value: strand ?? Strand(written: new, line: line)))
    }

    // MARK: Wrong derivatives

    /// f_{xx} = 2x for x^{2}y+y^{3}, where only y is left, claims a derivative: it is no equation for a place, because that has the letters of the derivative.
    private func isClaim(_ slope: Slope, _ new: Expr, _ right: Expr) -> Bool {
        guard let body = slope.body, slope.point.isEmpty, slope.pace == nil, !slope.isGuess else { return false }
        return new.variables.isSubset(of: body.variables) && !new.variables.isSubset(of: right.variables) && slope.path.contains { body.depends(on: $0) }
    }

    mutating func differs(_ slope: Slope, _ formula: Expr, _ own: Strand<Expr>?, _ new: Expr, _ step: Step) -> Finding? {
        let right = slope.placed(formula), written = opened(new, slope)
        func accept(_ finding: Finding, _ truth: Expr? = nil, _ fault: Int? = nil) -> Finding {
            state.expression = Strand(written: new, truth: truth, fault: fault, line: line)
            return finding
        }
        if written != new {
            if identity.compare(right, written, explains: false).isEqual { return accept(.correct()) }
            if let own, own.fault != nil, identity.compare(opened(slope.placed(own.written), slope), written, explains: false).isEqual { return accept(.correct(follows: own.fault), right, own.fault) }
        }
        if let result = withIncrement(slope, right, written) { return result }
        // y' = 2y may be an equation for y, and is one about the curve in any case.
        if new.depends(on: slope.name) { return nil }
        guard case .different = identity.compare(right, written, explains: false) else { return accept(.silent) }
        if step.conditions.contains(where: { $0.contains { (r: Relation) in r.isInequality } }) || slope.body == nil && own == nil { return accept(.silent) }
        var found = diagnosis(slope, formula, own, written)
        found.mistake = found.mistake.about(slope.path[slope.path.count - 1], in: slope.body ?? formula)
        // f'(x) = 2+4 = 6: the letter is lost.
        if new.variables.isEmpty, !right.variables.isEmpty, slope.point.isEmpty { return accept(state.hasGap || slope.isGuess ? .silent : .wrong(found.mistake, correction: found.correction, follows: own?.fault), right, own?.fault ?? line) }
        // Old and new as they are compared for the usual doubts: other letters, rounding, facts that link the letters.
        let old = slope.path.count == 1 && slope.pace == nil && slope.body != nil && slope.point.isEmpty ? Expr.derivative(slope.body!, by: slope.path[0], order: 1) : right
        // x = 1 is only a place on the curve: f''(x) = 7x is wrong there as well.
        let facts = state.known
        if slope.body != nil, new.depends(on: slope.path[0]) { state.known.removeAll { $0.variables == [slope.path[0]] } }
        var result = finding(.different(found), old, written, isCertain: true)
        state.known = facts
        if case .wrong(let mistake, let correction, _) = result {
            if slope.isGuess && mistake.weight < 5 || state.hasGap && mistake.weight < 5 { result = .silent }
            else if let fault = own?.fault { result = .wrong(mistake, correction: correction, follows: fault) }
        }
        if result == .silent, !state.hasGap, isClaim(slope, new, right) { result = .wrong(found.mistake, correction: found.correction) }
        guard case .wrong = result else { return accept(result) }
        return accept(result, right, own?.fault ?? line)
    }

    /// `f'(x) = 2x+h` and `f'(x) = \frac{(x+h)^{2}-x^{2}}{h}`: the derivative is the limit for h to 0.
    private mutating func withIncrement(_ slope: Slope, _ right: Expr, _ new: Expr) -> Finding? {
        let extra = new.variables.subtracting(right.variables).subtracting(slope.body?.variables ?? []).subtracting([slope.path[0]])
        guard extra.count == 1, let h = extra.first, ["h", "k", "\\Delta x", "\\Delta t", "\\varepsilon", "\\epsilon", "\\delta"].contains(h) else { return nil }
        let whole = Expr.limit(new, by: h, to: .zero, side: 0)
        guard Compare.values(whole, right).isEqual else { return nil }
        (state.expression, state.hasBareLimit) = (Strand(written: whole, line: line), true)
        if algebra.form(new.replacing(h, with: .zero)) != nil, new.depends(on: h), algebra.form(new)?.isPolynomial == true {
            return .wrong(Mistake(.limit, "The derivative is the limit for $\(h)\\to 0$, so $\(h)$ cannot be left in it. Put $\(h)=0$ in.", weight: 6), correction: DerivativeDiagnosis(algebra: algebra, budget: budget).shaped(right).latex)
        }
        return .incomplete(Mistake(.limit, "The derivative is the limit of this quotient: write $\\lim_{\(h)\\to 0}$ in front."), correction: whole.latex)
    }

    /// Looks for the slip in the step that the student took: from the line above, from the derivative one order lower, or from the function.
    private func diagnosis(_ slope: Slope, _ formula: Expr, _ own: Strand<Expr>?, _ new: Expr) -> Diagnosis {
        let explains = DerivativeDiagnosis(algebra: algebra, budget: budget), right = slope.placed(formula)
        var same = state.slopes.last(slope.key, slope.path, of: slope.body)
        // y' = 3u^{2} with a u that is only meant is no line to compare with.
        if let old = same, slope.body != nil, !old.written.variables.isSubset(of: slope.letters.union(state.scope.values.keys)) { same = nil }
        if !slope.point.isEmpty {
            // f'(3) = 9 for f(x) = x^{2}
            if slope.path.count == 1, slope.pace == nil, let body = slope.body, case let value = slope.placed(body), value != body, new.steps == 0, !new.isZero, !new.isOne, identity.compare(value, new, explains: false).isEqual {
                let name = slope.name.isEmpty ? "the function" : "$\(slope.name)$"
                return Diagnosis(mistake: Mistake(.substitution, "This is the value of \(name) itself. Put \(Self.words(slope.point)) into the derivative.", weight: 6), correction: explains.shaped(right).latex, right: right)
            }
            if same == nil, slope.path.count == 1, slope.pace == nil, let body = slope.body, let mistake = explains.slip(body, slope.path[0], new, at: slope.placed) { return Diagnosis(mistake: mistake, correction: explains.shaped(right).latex, right: right) }
            if let body = slope.body, body.variables != right.variables || !slope.placed(body).variables.isEmpty == !new.variables.isEmpty, identity.compare(slope.placed(body), new, explains: false).isEqual {
                return Diagnosis(mistake: Mistake(.substitution, "This is the value of the function itself. Put \(Self.words(slope.point)) into its derivative.", weight: 6), correction: explains.shaped(right).latex, right: right)
            }
            return explains.explain(value: new, of: same?.written ?? explains.shaped(formula), at: slope.point)
        }
        let shaped = explains.shaped(formula)
        func corrected(_ mistake: Mistake) -> Diagnosis { Diagnosis(mistake: mistake, correction: shaped.latex, right: shaped) }
        // The derivative above, rewritten with a slip.
        if let same, var found = explains.rewritten(same.written, new, isRight: same.fault == nil) {
            // With a slip further up, the result belongs to the function and not to the line above.
            if same.fault != nil, found.right.map({ Compare.values($0, shaped).isEqual }) != true { found.correction = nil }
            if found.correction == nil, found.right.map({ Compare.values($0, shaped).isEqual }) != true { found.right = shaped }
            return Diagnosis(mistake: found.mistake, correction: correction(found, same.written, new) ?? shaped.latex, right: shaped)
        }
        if slope.pace != nil { return corrected(explains.parametric(slope, new)) }
        let x = slope.path[slope.path.count - 1]
        let lower = slope.path.count == 1 ? slope.body : state.slopes.last(slope.key, Array(slope.path.dropLast()), of: slope.body)?.written ?? slope.body.map { explains.result($0, by: Array(slope.path.dropLast())) }
        guard let lower else { return corrected(Mistake(.derivative, "Check this derivative again.", weight: 2)) }
        return Diagnosis(mistake: explains.explain(lower, x, new).mistake, correction: explains.shaped(shaped, of: lower, by: x, like: new).latex, right: shaped)
    }

    /// `x = 2 and y = 3` in dollars
    static func words(_ point: [String: Expr]) -> String { point.keys.sorted().map { "$\($0)=\(point[$0]!.latex)$" }.joined(separator: " and ") }
}

extension Expr {
    /// The parts of a vector, written as a row or column, or with unit vectors: `2x\\hat{i}+3y\\hat{j}`.
    func components(_ count: Int) -> [Expr]? {
        if case .matrix(let rows) = self {
            let all = rows.flatMap { $0 }
            return all.count == count && (rows.count == 1 || rows.allSatisfy { $0.count == 1 }) ? all : nil
        }
        guard count < 4 else { return nil }
        let units = [["i", "x"], ["j", "y"], ["k", "z"]].map { names in Set(names.flatMap { ["\\hat{\($0)}", "\\vec{\($0)}", "\\mathbf{\($0)}", "\\vec{e}_{\($0)}"] }) }
        let names = variables, own = units.map { $0.intersection(names) }
        guard own.contains(where: { !$0.isEmpty }), own.dropFirst(count).allSatisfy(\.isEmpty) else { return nil }
        return (0..<count).map { k in
            var values: [String: Expr] = [:]
            for (i, names) in own.enumerated() { for name in names { values[name] = i == k ? .one : .zero } }
            return replacing(values).neat
        }
    }
}
