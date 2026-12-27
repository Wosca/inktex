import Foundation

struct Root: Equatable {
    var value: Double
    /// Written exactly where possible.
    var expr: Expr
    /// `false` if `expr` only shows some digits of the value.
    var isExact = true

    /// The value if it is a fraction.
    var plain: Rational? { isExact ? expr.fractionValue : nil }
}

/// All real solutions of an equation in one unknown.
struct Solutions {
    var roots: [Root] = []
    /// Values that solve it after clearing fractions and the like, but not as it was written.
    var excluded: [Root] = []
    /// It holds for every value.
    var isEverything = false
    /// Infinitely many, or more than can be listed.
    var hasMany = false
    /// The equation as a polynomial, constant first, if it is one.
    var coefficients: [Double] = []
    /// Nothing outside `roots` solves it.
    var isComplete = true
}

/// Solves equations exactly where a method is known, and by values elsewhere.
struct Solver {
    let algebra: Algebra

    private static func value(_ e: Expr) -> Lanes {
        var env = Env()
        return e.lanes(&env)
    }

    /// Whether both sides are defined and agree at a value.
    static func holds(_ left: Expr, _ right: Expr, _ x: String, _ value: Double, error: Double = 0, env: Env = Env()) -> Bool? {
        var env = env
        let isRough = error > abs(value) * 1e-10
        env.push(x, Lanes(v: Eight(repeating: value), e: Eight(repeating: max(error, abs(value) * 1e-15))))
        let a = left.lanes(&env), b = right.lanes(&env)
        // 10^{500} is too large for a sample, but its logarithm is not.
        if a.v[0].isInfinite, b.v[0].isInfinite, a.v[0] == b.v[0], let p = left.logarithm(&env), let q = right.logarithm(&env) { return abs(p - q) <= 1e-12 * p }
        guard a.v[0].isFinite, b.v[0].isFinite else { return nil }
        return Region.compare(.equal, a, b, isRough: isRough)[0]
    }

    func solve(_ left: Expr, _ right: Expr, for x: String) -> Solutions {
        var result = Solutions()
        let residual = left - right
        guard residual.variables == [x] else {
            if residual.variables.isEmpty { result.isEverything = Self.holds(left, right, x, 0) == true }
            return result
        }
        // 10^{x} = 10^{500}
        if case .power(let base, let u) = left, case .power(base, let v) = right, let value = base.rational, value > .zero, !value.isOne { return solve(u, v, for: x) }
        if let exact = exact(residual, x, depth: 0) {
            if exact.isEverything { return exact }
            result = exact
            var seen: [Root] = []
            for root in exact.roots where !seen.contains(where: { abs($0.value - root.value) <= 1e-9 * max(abs($0.value), abs(root.value)) }) {
                seen.append(root)
                let holds = Self.holds(left, right, x, root.value)
                // A value a hair outside the domain: try the exact one.
                if holds == true || holds == nil && isDefinedExactly(left, right, x, root) { continue }
                seen.removeLast()
                result.excluded.append(root)
            }
            result.roots = seen.sorted { $0.value < $1.value }
            return result
        }
        let scan = Scan.run(residual, x, Env())
        result.isEverything = scan.isZeroEverywhere
        result.hasMany = scan.hasMany
        result.isComplete = false
        result.roots = scan.roots.map { root in Root(value: root, expr: Self.written(root), isExact: false) }
        return result
    }

    private func isDefinedExactly(_ left: Expr, _ right: Expr, _ x: String, _ root: Root) -> Bool {
        let l = left.replacing(x, with: root.expr), r = right.replacing(x, with: root.expr)
        if l == r { return true }
        guard let a = algebra.form(l), let b = algebra.form(r) else { return false }
        return a == b
    }

    /// All the digits of a value, to go on with.
    static func precise(_ value: Double) -> Expr {
        let parts = String(format: "%.16e", abs(value)).split(separator: "e")
        guard parts.count == 2, let digits = Rational(decimal: String(parts[0])), let power = Int(parts[1]) else { return written(value) }
        let size = Expr.multiply([.number(digits), .power(10, Expr(power))])
        return value < 0 ? .negative(size) : size
    }

    /// A fraction, a simple root, a multiple of \pi, or three decimals, and three digits for small values such as `0.000159`.
    static func written(_ value: Double) -> Expr {
        if let near = Rational(near: value, largestDivisor: 400, tolerance: 1e-9) { return Expr(near) }
        if let near = Rational(near: value / .pi, largestDivisor: 24, tolerance: 1e-9) { return .multiply([Expr(near), .pi]) }
        // Among the squares of large values there is always one that fits, and all small ones are close to zero.
        let size = value * value
        if let square = Rational(near: size, largestDivisor: 60, tolerance: size < 1 ? 1e-9 * size : max(1e-9 / size, 1e-14)) { return value < 0 ? .negative(.sqrt(Expr(square))) : .sqrt(Expr(square)) }
        if let power = value > 0 ? Rational(near: log(value), largestDivisor: 12, tolerance: 1e-10) : nil { return .power(.e, Expr(power)) }
        let places = abs(value) < 0.1 ? min(2 - Int(clamped: log10(abs(value)).rounded(.down)), 12) : 3
        guard let near = Rational(decimal: String(format: "%.\(places)f", abs(value))), !near.isZero else { return .number(.zero) }
        return value < 0 ? .negative(.decimal(near, places: places)) : .decimal(near, places: places)
    }

    /// `nil` if no exact method fits. The roots still have to be tried in the original equation.
    private func exact(_ residual: Expr, _ x: String, depth: Int) -> Solutions? {
        guard depth < 4 else { return nil }
        // e^{-0.000121t} = 0.3 is too much for the algebra.
        guard let f = algebra.form(residual) else { return byExponents(residual.terms, x, depth) }
        if f.isZero { return Solutions(isEverything: true) }
        let kernels = f.top.atoms.filter { !algebra.isConstant($0) }
        func terms(_ sum: Poly) -> [Expr] { sum.terms.count > 2 ? [] : sum.terms.sorted { Monomial.precedes($0.key, $1.key) }.map { algebra.expr(Poly($0.key, $0.value)) } }
        // Only a number is left: no solution.
        if kernels.isEmpty { return Solutions() }
        guard kernels.count == 1, let kernel = kernels.first else { return byExponents(terms(f.top), x, depth) }
        let c = f.top.coefficients(in: kernel)
        // x^{100} = x^{98} has zero as a root and leaves x^{2} = 1.
        let low = c.count > 13 ? c.firstIndex { !$0.isZero } ?? 0 : 0
        guard c.count - low <= 13 else { return byExponents(terms(f.top), x, depth) }
        let roots = low > 0 ? polynomialRoots(Array(c[low...])).map { $0 + [Root(value: 0, expr: .zero)] } : polynomialRoots(c)
        guard var roots else { return nil }
        let inner = algebra.atoms[kernel]
        if inner == .variable(x) {
            let numbers = c.compactMap { Self.value(algebra.expr($0)).v[0] }
            return Solutions(roots: roots, coefficients: numbers)
        }
        if case .power = inner, roots.contains(where: { !$0.isExact }), let found = byExponents(terms(f.top), x, depth) { return found }
        // k(x) = c for each root c: undo k.
        var result = Solutions()
        roots.sort { $0.value < $1.value }
        for root in roots {
            var targets: [(Expr, Expr)] = []
            let c = root.isExact ? root.expr : Self.precise(root.value)
            switch inner {
            case .function(.ln, let u): targets = [(u, .power(.e, c))]
            case .function(.log, let u): targets = [(u, .power(10, c))]
            case .log(let base, let u): targets = [(u, .power(base, c))]
            case .power(let base, let u) where !base.depends(on: x): if root.value > 0 { targets = [(u, base == .e ? .function(.ln, c) : .log(base: base, c))] }
            case .root(let u, let index) where !index.depends(on: x): if root.value >= 0 || index.int.map({ $0 % 2 == 1 }) == true { targets = [(u, .power(c, index))] }
            case .function(.abs, let u): if root.value >= 0 { targets = root.value == 0 ? [(u, .zero)] : [(u, c), (u, .negative(c))] }
            case .function(let name, let u) where name.isInverseTrigonometric:
                let outer: MathFunction? = [.arcsin: .sin, .arccos: .cos, .arctan: .tan][name]
                guard let outer else { return nil }
                targets = [(u, .function(outer, c))]
            default: return nil
            }
            for (u, value) in targets {
                guard let part = exact(u - value, x, depth: depth + 1) else { return nil }
                if part.isEverything { return nil }
                result.roots += root.isExact ? part.roots : part.roots.map { Root(value: $0.value, expr: Self.written($0.value), isExact: false) }
            }
        }
        return result
    }

    private func byExponents(_ sum: [Expr], _ x: String, _ depth: Int) -> Solutions? {
        guard let (rest, isNatural) = exponents(sum, x) else { return nil }
        guard let rest else { return Solutions() }
        guard var found = exact(rest, x, depth: depth + 1), !found.isEverything else { return nil }
        // \frac{\ln 3}{\ln 101-2\ln 2-2\ln 5} says less than 110.41.
        if !isNatural { found.roots = found.roots.map { Root(value: $0.value, expr: Self.written($0.value), isExact: false) } }
        found.coefficients = []
        return found
    }

    /// Roots of a polynomial whose coefficients are numbers, exact up to degree two after splitting off rational ones.
    func polynomialRoots(_ c: [Poly]) -> [Root]? {
        let numbers = c.map { Self.value(algebra.expr($0)).v[0] }
        guard numbers.allSatisfy(\.isFinite) else { return nil }
        func quadratic(_ c: [Poly]) -> [Root]? {
            guard c.count == 3, let b = try? algebra.fraction(algebra.expr(c[1])), let square = try? algebra.multiply(b, b), let product = try? algebra.multiply(Fraction(c[2]), Fraction(c[0].scaled(by: 4))),
                  let d = try? algebra.subtract(square, product) else { return nil }
            let size = Self.value(algebra.expr(d)).v[0]
            if size < 0 { return [] }
            guard let root = try? algebra.root(d, 2), let below = Optional(Fraction(c[2].scaled(by: 2))) else { return nil }
            return [Fraction(-1), .one].compactMap { sign in
                guard let part = try? algebra.multiply(sign, root), let top = try? algebra.add(-b, part), let x = try? algebra.divide(top, below) else { return nil }
                let e = algebra.expr(x)
                return Root(value: Self.value(e).v[0], expr: e)
            }
        }
        if c.count == 2 {
            guard let x = try? algebra.divide(Fraction(-c[0]), Fraction(c[1])) else { return nil }
            let e = algebra.expr(x)
            return [Root(value: Self.value(e).v[0], expr: e)]
        }
        if c.count == 3 { return quadratic(c) }
        var rest = c.compactMap(\.constant), result: [Root] = []
        guard rest.count == c.count else { return Roots.real(numbers).map { Root(value: $0, expr: Self.written($0), isExact: false) } }
        rest = Self.squareFree(rest)
        for root in Roots.real(rest.map(\.double)) {
            guard let exact = Rational(near: root, largestDivisor: 5000, tolerance: 1e-9) else { continue }
            var isRoot = false
            // Divide it out as often as it goes.
            while rest.count > 1 {
                var quotient = Array(repeating: Rational.zero, count: rest.count - 1), carry = Rational.zero
                for i in rest.indices.reversed() {
                    carry = carry * exact + rest[i]
                    if i > 0 { quotient[i - 1] = carry }
                }
                guard carry.isZero else { break }
                rest = quotient
                isRoot = true
            }
            if isRoot { result.append(Root(value: exact.double, expr: algebra.number(exact))) }
        }
        if rest.count == 3 { return result + (quadratic(rest.map { Poly($0) }) ?? []) }
        // x^{4}-5x^{2}+5 is a quadratic in x^{2}.
        if rest.count == 5, rest[1].isZero, rest[3].isZero, let squares = quadratic([Poly(rest[0]), Poly(rest[2]), Poly(rest[4])]) {
            return result + squares.filter { $0.value >= 0 }.flatMap { square -> [Root] in
                let root = algebra.form(.sqrt(square.expr)).map(algebra.expr) ?? .sqrt(square.expr)
                return square.value == 0 ? [Root(value: 0, expr: .zero)] : [Root(value: -square.value.squareRoot(), expr: root.negated), Root(value: square.value.squareRoot(), expr: root)]
            }
        }
        // x^{3} = 5
        if rest.count > 3, rest[1..<(rest.count - 1)].allSatisfy(\.isZero), let value = (-rest[0]).divided(by: rest[rest.count - 1]) {
            let n = rest.count - 1, real = Roots.real(rest.map(\.double))
            return result + real.map { root in
                let exact = Expr.root(Expr(value.magnitude), index: Expr(n)), e = algebra.form(exact).map(algebra.expr) ?? exact
                return Root(value: root, expr: root < 0 ? e.negated : e)
            }
        }
        return rest.count <= 1 ? result : result + Roots.real(rest.map(\.double)).map { Root(value: $0, expr: Self.written($0), isExact: false) }
    }

    // MARK: Several unknowns

    typealias Point = [String: Root]

    /// The points that solve all equations, or `nil` if there are infinitely many or no method fits.
    func solve(_ equations: [(Expr, Expr)], depth: Int = 0) -> [Point]? {
        guard depth < 5, !equations.isEmpty, equations.count <= 8 else { return nil }
        var open: [(Expr, Expr)] = []
        for (left, right) in equations {
            let names = left.variables.union(right.variables)
            if names.isEmpty {
                guard let holds = Self.holds(left, right, "x", 0) else { return nil }
                if !holds { return [] }
            } else if algebra.form(left - right)?.isZero != true {
                open.append((left, right))
            }
        }
        let names = open.reduce(into: Set<String>()) { $0.formUnion($1.0.variables.union($1.1.variables)) }
        if open.isEmpty { return names.isEmpty && depth > 0 ? [[:]] : nil }
        if open.count < names.count { return nil }
        if names.count == 1, let x = names.first {
            // The shortest first, then try its roots in the others.
            let first = open.min { ($0.0 - $0.1).size(limit: 80) < ($1.0 - $1.1).size(limit: 80) }!
            let found = solve(first.0, first.1, for: x)
            if found.isEverything || found.hasMany { return nil }
            return found.roots.filter { root in open.allSatisfy { Self.holds($0.0, $0.1, x, root.value) != false } }.map { [x: $0] }
        }
        if let point = linear(open, names.sorted()) { return point }
        // One of them linear in some unknown: put it into the others.
        for (i, equation) in open.enumerated() {
            guard let f = algebra.form(equation.0 - equation.1) else { continue }
            for name in names.sorted() {
                let atom = algebra.atom(.variable(name)), c = f.top.coefficients(in: atom)
                guard c.count == 2, !f.atoms.contains(where: { $0 != atom && algebra.atoms[$0].depends(on: name) }), c[1].constant != nil || depth > 0 || !hasEasier(open, names),
                      let value = try? algebra.divide(Fraction(-c[0]), Fraction(c[1])) else { continue }
                let e = algebra.expr(value)
                var rest = open
                rest.remove(at: i)
                guard let points = solve(rest.map { ($0.0.replacing(name, with: e), $0.1.replacing(name, with: e)) }, depth: depth + 1) else { continue }
                // The rest left a letter of it free: infinitely many
                guard points.allSatisfy({ e.variables.isSubset(of: $0.keys) }) else { return nil }
                return points.compactMap { point in
                    let exact = e.replacing(point.mapValues(\.expr)), written = algebra.form(exact).map(algebra.expr) ?? exact
                    let value = Self.value(written).v[0]
                    guard value.isFinite else { return nil }
                    var point = point
                    point[name] = Root(value: value, expr: written)
                    return point
                }
            }
        }
        return oneByOne(open, names, depth: depth) ?? eliminated(open).flatMap { solve($0, depth: depth + 1) }
    }

    private func hasEasier(_ equations: [(Expr, Expr)], _ names: Set<String>) -> Bool {
        equations.contains { pair in
            guard let f = algebra.form(pair.0 - pair.1) else { return false }
            return names.contains { name in
                let c = f.top.coefficients(in: algebra.atom(.variable(name)))
                return c.count == 2 && c[1].constant != nil
            }
        }
    }

    /// `[]` for a contradiction, `nil` if it is not a linear system with one solution.
    private func linear(_ equations: [(Expr, Expr)], _ names: [String]) -> [Point]? {
        let atoms = names.map { algebra.atom(.variable($0)) }
        var rows: [[Fraction]] = []
        for (left, right) in equations {
            guard let f = algebra.form(left - right), f.top.terms.keys.allSatisfy({ $0.degree <= 1 }), f.top.atoms.allSatisfy(atoms.contains) else { return nil }
            rows.append(atoms.map { Fraction(f.top.terms[Monomial(atom: $0)] ?? .zero) } + [Fraction(-(f.top.terms[.one] ?? .zero))])
        }
        guard let (reduced, pivots) = try? algebra.rowReduced(rows) else { return nil }
        if pivots.last == names.count { return [] }
        guard pivots.count == names.count else { return nil }
        var point: Point = [:]
        for (i, name) in names.enumerated() {
            let value = reduced[i][names.count].constant!
            point[name] = Root(value: value.double, expr: algebra.number(value))
        }
        return [point]
    }

    /// Values of one unknown that solve an equation while all others are fixed by `env`.
    static func numericRoots(_ left: Expr, _ right: Expr, for x: String, _ env: Env) -> [Double]? {
        Memo.roots(left, right, x, env) { scannedRoots(left, right, for: x, env) }
    }

    private static func scannedRoots(_ left: Expr, _ right: Expr, for x: String, _ env: Env) -> [Double]? {
        let residual = left - right
        var probe = env
        probe.push(x, Lanes(v: Eight(-3, -1.5, 0.25, 0.5, 1, 2, 3.5, 5), e: .zero))
        let y = residual.lanes(&probe)
        if all(y.isFinite) {
            // A line or a parabola through three points that also meets the others.
            let xs = [-1.5, 1, 3.5], ys = [y.v[1], y.v[4], y.v[6]]
            let d1 = (ys[1] - ys[0]) / (xs[1] - xs[0]), d2 = (ys[2] - ys[1]) / (xs[2] - xs[1]), a = (d2 - d1) / (xs[2] - xs[0])
            let b = d1 - a * (xs[0] + xs[1])
            // The value at zero itself, so that 0 comes out as 0 and small roots keep their digits.
            var origin = env
            origin.push(x, Lanes(0))
            let start = residual.lanes(&origin), fitted = ys[0] - xs[0] * (b + a * xs[0])
            let c = !start.v[0].isFinite ? fitted : abs(start.v[0]) <= 40 * start.e[0] ? 0 : start.v[0]
            let size = abs(a) * 25 + abs(b) * 5 + abs(c)
            if (0..<8).allSatisfy({ i in abs(a * probe[x]!.v[i] * probe[x]!.v[i] + b * probe[x]!.v[i] + c - y.v[i]) < 1e-10 * size + 40 * y.e[i] }) {
                if size == 0 { return nil }
                return abs(a) * 25 < 1e-10 * size ? (abs(b) * 5 < 1e-10 * size ? [] : [-c / b]) : Roots.real([c, b, a])
            }
        }
        let scan = Scan.run(residual, x, env, isListed: false)
        return scan.isZeroEverywhere || scan.hasMany ? nil : scan.roots
    }
}

extension Expr {
    /// The natural logarithm of a large positive value, worked out from its parts.
    func logarithm(_ env: inout Env) -> Double? {
        let value = lanes(&env).v[0]
        if value.isFinite { return value > 0 ? Foundation.log(value) : nil }
        switch self {
        case .power(let base, let n):
            guard let size = base.logarithm(&env), case let exponent = n.lanes(&env).v[0], exponent.isFinite else { return nil }
            return size * exponent
        case .product(let all):
            var sum = 0.0
            for part in all {
                guard let size = part.logarithm(&env) else { return nil }
                sum += size
            }
            return sum
        default: return nil
        }
    }
}
