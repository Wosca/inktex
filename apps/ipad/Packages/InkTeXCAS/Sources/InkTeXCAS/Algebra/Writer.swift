import Foundation

/// Turns exact forms back into expressions as one would write them.
extension Algebra {
    func expr(_ f: Fraction) -> Expr {
        if f.isPolynomial { return expr(f.top) }
        // 1/e^{x} = e^{-x}
        if f.bottom.terms.count == 1, let (m, c) = f.bottom.terms.first, m.powers.allSatisfy({ if case .power(.constant(.e), _) = atoms[$0.atom] { return true } else { return false } }) {
            let exponent = Expr.negative(.multiply([.one, .add(m.powers.map { part in
                guard case .power(_, let n) = atoms[part.atom] else { return .zero }
                return .multiply([Expr(part.power), n])
            })]))
            let top = f.top.scaled(by: c.inverse!)
            let power = Expr.power(.e, tidied(exponent))
            return top.isOne ? power : top.terms.count == 1 ? .multiply([expr(top), power]) : .product([expr(top), power])
        }
        if let whole = withFractionalBase(f) { return whole }
        // Whole numbers above and below.
        let content = f.top.content, scale = Rational(content.bottom)
        let top = f.top.scaled(by: scale), bottom = f.bottom.scaled(by: scale)
        if top.terms.count == 1, content.isNegative { return .negative(.quotient(expr(-top), expr(bottom))) }
        return .quotient(expr(top), expr(bottom))
    }

    private func tidied(_ e: Expr) -> Expr { form(e).map(expr) ?? e }

    /// `10^{x}` for `2^{x}\cdot 5^{x}`, if the student has the base 10.
    func joined(_ powers: [(atom: Int, power: Int)], isFractional: Bool = false) -> (used: Set<Int>, powers: [Expr]) {
        var used = Set<Int>(), result: [Expr] = []
        guard bases.contains(where: { base in !isFractional || base.primes.contains { $0.count < 0 } }) else { return (used, result) }
        var groups: [Expr: [Int: (atom: Int, power: Int)]] = [:]
        for part in powers {
            if case .power(let base, let n) = atoms[part.atom], let prime = base.int, !n.variables.isEmpty { groups[n, default: [:]][prime] = part }
        }
        for (n, parts) in groups.sorted(by: { $0.key.latex < $1.key.latex }) {
            let found = bases.compactMap { base -> (base: Expr, primes: [Int], count: Int)? in
                guard !isFractional || base.primes.contains(where: { $0.count < 0 }), let first = base.primes.first, let part = parts[first.prime], part.power % first.count == 0 else { return nil }
                let count = part.power / first.count
                guard base.primes.allSatisfy({ parts[$0.prime]?.power == $0.count * count }) else { return nil }
                return (base.base, base.primes.map(\.prime), count)
            }
            guard let best = found.max(by: { ($0.primes.count, abs($0.count)) < ($1.primes.count, abs($1.count)) }) else { continue }
            used.formUnion(best.primes.compactMap { parts[$0]?.atom })
            result.append(.power(best.base, best.count == 1 ? n : tidied(.multiply([Expr(best.count), n]))))
        }
        return (used, result)
    }

    /// `60\cdot 1.2^{t}` for `\frac{60\cdot 2^{t}\cdot 3^{t}}{5^{t}}`
    private func withFractionalBase(_ f: Fraction) -> Expr? {
        guard f.top.terms.count == 1, f.bottom.terms.count == 1, let (m, c) = f.top.terms.first, let (k, d) = f.bottom.terms.first else { return nil }
        let (used, powers) = joined(m.powers + k.powers.map { ($0.atom, -$0.power) }, isFractional: true)
        guard !powers.isEmpty, let rest = try? Fraction(Poly(used.reduce(m) { $0.without($1) }, c), Poly(used.reduce(k) { $0.without($1) }, d)) else { return nil }
        return rest == .one ? .times(powers) : .multiply([expr(rest)] + powers)
    }

    /// Sorted by degree, constants last.
    func expr(_ p: Poly) -> Expr {
        if p.isZero { return .zero }
        if let value = p.constant { return number(value) }
        let isNumber = p.atoms.allSatisfy(isConstant)
        // (1+\sqrt{5})/2 rather than two halves
        if isNumber, p.terms.count > 1, !style.hasDegrees {
            let bottom = p.content.bottom
            if !bottom.isOne { return .quotient(sum(p.scaled(by: Rational(bottom)), isNumber: true), number(Rational(bottom))) }
        }
        return sum(p, isNumber: isNumber)
    }

    private func sum(_ p: Poly, isNumber: Bool) -> Expr {
        struct Key {
            var degree = 0, kernels = 0
            var names: [(String, Int)] = []
        }
        func key(_ m: Monomial) -> Key {
            var key = Key()
            for (atom, power) in m.powers {
                if case .variable(let name) = atoms[atom] {
                    key.degree += power
                    key.names.append((name, power))
                } else if !isConstant(atom) {
                    key.kernels += power
                    key.names.append((atoms[atom].latex, power))
                }
            }
            key.names.sort { letters.precedes($0.0, $1.0) }
            return key
        }
        // The constant of integration
        func isLast(_ key: Key) -> Bool { key.kernels == 0 && key.names.count == 1 && key.names[0] == ("C", 1) }
        func hasImaginary(_ m: Monomial) -> Bool { isNumber && m.powers.contains { atoms[$0.atom] == .i } }
        let terms = p.terms.map { (monomial: $0.key, value: $0.value, key: key($0.key)) }.sorted { a, b in
            if isLast(a.key) != isLast(b.key) { return isLast(b.key) }
            if a.key.degree != b.key.degree { return a.key.degree > b.key.degree }
            if a.key.kernels != b.key.kernels { return a.key.kernels > b.key.kernels }
            for (x, y) in zip(a.key.names, b.key.names) {
                if x.0 != y.0 { return letters.precedes(x.0, y.0) }
                if x.1 != y.1 { return x.1 > y.1 }
            }
            // 3+4i, -5+12i
            if hasImaginary(a.monomial) != hasImaginary(b.monomial) { return hasImaginary(b.monomial) }
            // 1+\sqrt{2}, but \pi-3
            if a.monomial.isOne != b.monomial.isOne { return isNumber ? a.monomial.isOne != a.value.isNegative && (a.monomial.isOne || b.value.isNegative) : b.monomial.isOne }
            return Monomial.precedes(b.monomial, a.monomial)
        }
        // 3-x rather than -x+3
        if terms.count == 2, terms[0].value.isNegative, !terms[1].value.isNegative, !isLast(terms[1].key), !isNumber || !hasImaginary(terms[1].monomial) { return .total([term(terms[1].monomial, terms[1].value), term(terms[0].monomial, terms[0].value)]) }
        return .total(terms.map { term($0.monomial, $0.value) })
    }

    /// A number the way the student writes them, always exact.
    func number(_ value: Rational) -> Expr { style.number(value) ?? Expr(value) }

    /// Short functions first, `\sin^{2}x\cos x` rather than `\cos x\sin^{2}x`, and `|a|^{3}|b|`.
    private static func place(of e: Expr) -> (Int, String, Int) {
        let base = { if case .power(let a, _) = e { return a } else { return e } }(), size = e.size(limit: 20)
        guard case .function(let name, let inside) = base else { return (size, "~", 0) }
        if name == .abs, let letter = inside.name { return (base.size(limit: 20), letter, size) }
        guard let i = [MathFunction.sin, .cos, .tan].firstIndex(of: name) else { return (size, "~", 0) }
        return (base.size(limit: 20), "\(i)", size)
    }

    /// `c\cdot m` with everything in its usual place.
    private func term(_ m: Monomial, _ value: Rational) -> Expr {
        let size = value.magnitude
        if m.isOne { return value.isNegative ? .negative(number(size)) : number(size) }
        if style.hasDegrees, let pi = m.powers.first(where: { atoms[$0.atom] == .pi }), pi.power == 1 {
            let angle = Expr.degrees(term(m.without(pi.atom), size * 180))
            return value.isNegative ? .negative(angle) : angle
        }
        var constants: [Expr] = [], variables: [(String, Expr)] = [], functions: [Expr] = [], exponents: [Expr] = [], signs: [Expr] = [], radicand: [Int: Rational] = [:], last: [Expr] = []
        let joined = joined(m.powers)
        functions += joined.powers
        for (atom, power) in m.powers where !joined.used.contains(atom) {
            let base = atoms[atom]
            switch base {
            case .plusMinus: signs.append(base)
            case .constant(.e): exponents.append(Expr(power))
            case .power(.constant(.e), let n): exponents.append(.multiply([Expr(power), n]))
            case .power(let b, let n): (b.variables.isEmpty && n.variables.isEmpty ? { constants.append($0) } : { functions.append($0) })(.power(b, power == 1 ? n : tidied(.multiply([Expr(power), n]))))
            case .root(.number(let inside), let index) where index.int != nil: radicand[index.int!] = (radicand[index.int!] ?? .one) * (inside.raised(to: power) ?? .one)
            case .variable(let name): variables.append((name, .raise(base, Expr(power))))
            case .constant(.i): last.append(base)
            default: if isConstant(atom) { constants.append(.raise(base, Expr(power))) } else { functions.append(.raise(base, Expr(power))) }
            }
        }
        variables.sort { letters.precedes($0.0, inProductWith: $1.0) }
        let roots = radicand.sorted { $0.key < $1.key }.map { Expr.root(Expr($0.value), index: Expr($0.key)) }
        let sum = exponents.isEmpty ? nil : exponents.count == 1 ? exponents[0] : tidied(.add(exponents))
        var parts = signs, numeric = constants + roots
        let power = sum.map { Expr.raise(.e, $0) }
        if let power, sum!.variables.isEmpty { numeric.append(power) }
        // 2xyi, but 2i\sin x
        var rest = variables.map(\.1) + (power != nil && !sum!.variables.isEmpty ? [power!] : []) + (functions.isEmpty ? last : last + functions.sorted { Self.place(of: $0) < Self.place(of: $1) })
        // u'v, but uv'; f'(g(x))g'(x)
        let named = functions.compactMap(\.nameOfFunction)
        if named.count == functions.count, power == nil, last.isEmpty, !named.isEmpty {
            rest = variables.map(\.1)
            for (name, function) in zip(named, functions).sorted(by: { $0.0 < $1.0 }) { rest.insert(function, at: rest.firstIndex { e in (e.nameOfFunction ?? e.name).map { $0 > name && !["x", "y", "z", "t"].contains($0) } ?? false } ?? rest.count) }
        }
        // \frac{\sqrt{3}}{2}, \frac{\pi}{6}, but \frac{5}{6}x
        if !numeric.isEmpty, !size.isInteger, rest.isEmpty || !roots.isEmpty, style.number(size) == nil {
            let top = size.top.isOne ? numeric : [Expr(Rational(size.top))] + numeric
            parts.append(.quotient(.times(top), Expr(Rational(size.bottom))))
        } else if style.hasLettersAbove, !rest.isEmpty, !size.isInteger, style.number(size) == nil {
            let top = (size.top.isOne ? [] : [Expr(Rational(size.top))]) + numeric + rest
            let whole = Expr.times(signs + [.quotient(.times(top), Expr(Rational(size.bottom)))])
            return value.isNegative ? .negative(whole) : whole
        } else {
            if !size.isOne { parts.append(number(size)) }
            parts += numeric
        }
        parts += rest
        return value.isNegative ? .negative(.times(parts)) : .times(parts)
    }
}

extension Rational {
    /// Digits behind the point if the value can be written with finitely many.
    var decimalPlaces: Int? {
        guard var n = bottom.word else { return nil }
        var twos = 0, fives = 0
        while n % 2 == 0 { (n, twos) = (n / 2, twos + 1) }
        while n % 5 == 0 { (n, fives) = (n / 5, fives + 1) }
        return n == 1 ? max(twos, fives) : nil
    }
}

private extension Expr {
    /// `u` for `u'` and `f` for `f(x)`
    var nameOfFunction: String? { if case .apply(let name, _, _) = self, name.count == 1 { return name } else { return nil } }
}

// MARK: - Factoring

extension Algebra {
    /// Constant factor and irreducible (or at least smaller) factors with their powers.
    func factors(of p: Poly) -> (content: Rational, parts: [(poly: Poly, power: Int)]) {
        guard !p.isZero, p.constant == nil else { return (p.constant ?? .zero, []) }
        let content = p.content
        var parts: [(poly: Poly, power: Int)] = []
        func note(_ q: Poly) {
            guard q.constant == nil else { return }
            if let i = parts.firstIndex(where: { $0.poly == q }) { parts[i].power += 1 } else { parts.append((q, 1)) }
        }
        var rest = p.scaled(by: content.inverse!)
        let monomial = rest.monomialContent
        for (atom, power) in monomial.powers { parts.append((Poly(atom: atom), power)) }
        rest = rest.divided(by: Poly(monomial)) ?? rest
        var queue = [rest], steps = 0
        while let next = queue.popLast() {
            steps += 1
            if steps < 40, let (a, b) = split(next) { queue += [b, a] } else { note(next) }
        }
        return (content, parts)
    }

    private func split(_ p: Poly) -> (Poly, Poly)? {
        guard p.terms.count > 1 else { return nil }
        func pair(_ q: Poly) -> (Poly, Poly)? {
            let q = q.primitive
            guard q.constant == nil, q != p, let other = p.divided(by: q), other.constant == nil else { return nil }
            return (q, other.primitive)
        }
        let atoms = p.atoms.sorted()
        // A common factor of the coefficients, as in ax+ay+bx+by.
        for atom in atoms {
            var shared = Poly.zero
            for c in p.coefficients(in: atom) where !c.isZero { shared = Poly.gcd(shared, c) }
            if let result = pair(shared) { return result }
        }
        // (3x+1)^{4}: what it has in common with its derivative.
        for atom in atoms where p.degree(in: atom) >= 3 && p.terms.count <= 40 {
            if let result = pair(Poly.gcd(p, p.derivative(in: atom))) { return result }
        }
        if atoms.count == 1 {
            let c = p.coefficients(in: atoms[0]).map { $0.constant! }
            if c.count == 2 { return nil }
            // x^{1100}-1 has too many roots to look for. It still splits as a difference of squares.
            for root in c.count > 60 ? [] : Roots.real(c.map(\.double)) {
                guard let exact = Rational(near: root, largestDivisor: 5000, tolerance: 1e-9), c.reversed().reduce(Rational.zero, { $0 * exact + $1 }).isZero else { continue }
                var line = Poly(atom: atoms[0]).scaled(by: Rational(exact.bottom))
                line.add(.one, -Rational(exact.top))
                if let result = pair(line) { return result }
            }
        }
        // A quadratic in one atom splits if its discriminant is a square.
        for atom in atoms where p.degree(in: atom) == 2 {
            let c = p.coefficients(in: atom)
            guard let square = try? Poly.times(c[1], c[1]), let product = try? Poly.times(c[2], c[0]), let root = try? perfectRoot(square - product.scaled(by: 4)) else { continue }
            var line = c[2].scaled(by: 2).multiplied(by: Monomial(atom: atom))
            line = line + c[1] - root
            if let result = pair(Poly.gcd(p, line)) { return result }
        }
        // a^{3} \pm b^{3}, a^{4}-b^{4}
        if p.terms.count == 2 {
            for n in [3, 2] {
                let terms = Array(p.terms)
                func root(_ m: Monomial, _ c: Rational) -> Poly? {
                    guard m.powers.allSatisfy({ $0.power % n == 0 }), let value = c.root(n) else { return nil }
                    return Poly(m.powers.reduce(Monomial.one) { $0 * Monomial(atom: $1.atom, power: $1.power / n) }, value)
                }
                if n == 3, let a = root(terms[0].key, terms[0].value), let b = root(terms[1].key, terms[1].value), let result = pair(a + b) { return result }
                if n == 2, let plus = terms.first(where: { !$0.value.isNegative }), let minus = terms.first(where: { $0.value.isNegative }), let a = root(plus.key, plus.value), let b = root(minus.key, -minus.value), let result = pair(a - b) { return result }
            }
        }
        return nil
    }

    /// `x/\sqrt{x^{2}+1}` rather than `x\sqrt{x^{2}+1}/(x^{2}+1)`.
    func withRootBelow(_ f: Fraction) -> Expr? {
        guard !f.isPolynomial else { return nil }
        let roots = rules.sorted { $0.key < $1.key }.filter { atom, rule in rule.power == 2 && !isConstant(atom) && f.bottom.degree(in: atom) == 0 && f.top.degree(in: atom) == 1 }
        // \frac{1}{2\sqrt{ax}} for \frac{\sqrt{a}\sqrt{x}}{2ax}
        if roots.count > 1, roots.count < 4 {
            let all = roots.reduce(Monomial.one) { $0 * Monomial(atom: $1.key) }
            if let top = f.top.divided(by: Poly(all)), let bottom = roots.reduce(f.bottom, { $0?.divided(by: $1.value.value) }), bottom.constant?.isNegative != true {
                let scale = Rational(top.content.bottom), above = expr(top.scaled(by: scale)), isNegative = above.terms.count == 1 && above.unsigned.isNegative
                let inside = tidied(.multiply(roots.map { expr($0.value.value) }))
                let result = Expr.quotient(isNegative ? above.unsigned.1 : above, .multiply([expr(bottom.scaled(by: scale)), .sqrt(inside)]))
                return isNegative ? .negative(result) : result
            }
        }
        // \frac{1}{\sqrt[3]{x}} for \frac{(\sqrt[3]{x})^{2}}{x}
        for (atom, rule) in rules.sorted(by: { $0.key < $1.key }) where rule.power > 2 && !isConstant(atom) && f.bottom.degree(in: atom) == 0 {
            guard case .root(_, let index) = atoms[atom], index.int == rule.power, case let n = f.top.degree(in: atom), n > 0, let top = f.top.divided(by: Poly(Monomial(atom: atom, power: n))), let bottom = f.bottom.divided(by: rule.value), bottom.constant?.isNegative != true else { continue }
            let scale = Rational(top.content.bottom), above = expr(top.scaled(by: scale)), isNegative = above.terms.count == 1 && above.unsigned.isNegative
            let result = Expr.quotient(isNegative ? above.unsigned.1 : above, .multiply([expr(bottom.scaled(by: scale)), .root(.raise(expr(rule.value), Expr(rule.power - n)), index: index)]))
            return isNegative ? .negative(result) : result
        }
        for (atom, rule) in roots {
            let root = Poly(atom: atom)
            guard let top = f.top.divided(by: root), let bottom = f.bottom.divided(by: rule.value) else { continue }
            // 4-x^{2} below and not x^{2}-4, when that is what the root is of
            let isTurned = !bottom.isZero && rule.value.leading.value.isNegative != bottom.leading.value.isNegative && bottom.divided(by: rule.value) != nil
            let scale = Rational(top.content.bottom) * (isTurned || bottom.constant?.isNegative == true ? -1 : 1), below = bottom.scaled(by: scale)
            let split = below.terms.count > 1 ? factored(Fraction(below)) : nil, rest = split.flatMap { $0.unsigned.isNegative ? nil : $0 } ?? expr(below)
            let above = expr(top.scaled(by: scale)), isNegative = above.terms.count == 1 && above.unsigned.isNegative
            let result = Expr.quotient(isNegative ? above.unsigned.1 : above, .multiply([rest, expr(root)]))
            return isNegative ? .negative(result) : result
        }
        return nil
    }

    /// Written as a product. `nil` if there is nothing to pull out.
    func factored(_ f: Fraction) -> Expr? {
        func write(_ p: Poly) -> (Expr, Int) {
            let (content, parts) = factors(of: p)
            let sums = parts.filter { $0.poly.terms.count > 1 }.map { (expr($0.poly), $0.power) }.sorted { ($0.0.size(limit: 50), $0.0.latex) < ($1.0.size(limit: 50), $1.0.latex) }
            let monomial = parts.filter { $0.poly.terms.count == 1 }.reduce(Monomial.one) { $0 * Monomial(atom: $1.poly.leading.key.powers[0].atom, power: $1.power) }
            var all = sums.map { Expr.raise($0.0, Expr($0.1)) }
            if !content.magnitude.isOne || !monomial.isOne || all.isEmpty { all = expr(Poly(monomial, content.magnitude)).factors + all }
            let product = Expr.times(all)
            return (content.isNegative ? .negative(product) : product, parts.reduce(content.magnitude.isOne ? 0 : 1) { $0 + $1.power })
        }
        if f.isPolynomial {
            let (whole, count) = write(f.top)
            return count > 1 ? whole : nil
        }
        // Whole numbers above and below
        let scale = Rational(f.top.content.bottom)
        let (top, count) = write(f.top.scaled(by: scale)), (bottom, below) = write(f.bottom.scaled(by: scale))
        guard count > 1 || below > 1 else { return nil }
        if case .negative(let size) = top { return .negative(.quotient(size, bottom)) }
        return .quotient(top, bottom)
    }
}

extension Expr {
    /// `-0.75` for the number, and the fraction if it has no end as a decimal
    static func written(_ value: Rational) -> Expr {
        guard !value.isInteger, let places = value.decimalPlaces, places < 9 else { return Expr(value) }
        return value.isNegative ? .negative(.decimal(value.magnitude, places: places)) : .decimal(value, places: places)
    }

    /// `30e^{0.3t}` for `100\cdot 0.3e^{0.3t}`, and `\frac{0.25}{\sqrt{x}}` for `\frac{0.5}{2\sqrt{x}}`: decimals stay decimals.
    var withNumbersJoined: Expr {
        map { node in
            let (isNegative, body) = node.unsigned
            var above = [Expr](), below = [Expr](), value = Rational.one
            func take(_ factors: [Expr], isBelow: Bool) {
                for factor in factors {
                    if let number = factor.rational, !(isBelow && number.isZero) { value = isBelow ? value.divided(by: number)! : value * number }
                    else if case .quotient(let a, let b) = factor { take(a.factors, isBelow: isBelow); take(b.factors, isBelow: !isBelow) }
                    else if isBelow { below.append(factor) } else { above.append(factor) }
                }
            }
            switch body {
            case .product, .quotient: take(body.factors, isBelow: false)
            default: return node
            }
            guard node.hasDecimals, !above.isEmpty || !below.isEmpty, let places = value.decimalPlaces, places < 7 else { return node }
            let size = value.magnitude, top = Expr.times(size.isOne && !above.isEmpty ? above : [.written(size)] + above), result = Expr.divide(top, .times(below))
            return isNegative != value.isNegative ? .negative(result) : result
        }
    }
}
