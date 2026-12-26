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
        // Whole numbers above and below.
        let content = f.top.content, scale = Rational(content.bottom)
        let top = f.top.scaled(by: scale), bottom = f.bottom.scaled(by: scale)
        if top.terms.count == 1, content.isNegative { return .negative(.quotient(expr(-top), expr(bottom))) }
        return .quotient(expr(top), expr(bottom))
    }

    private func tidied(_ e: Expr) -> Expr { form(e).map(expr) ?? e }

    /// Sorted by degree, constants last.
    func expr(_ p: Poly) -> Expr {
        if p.isZero { return .zero }
        if let value = p.constant { return number(value) }
        let isNumber = p.atoms.allSatisfy(isConstant)
        // (1+\sqrt{5})/2 rather than two halves
        if isNumber, p.terms.count > 1 {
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
            key.names.sort { Self.precedes($0.0, $1.0) }
            return key
        }
        // The constant of integration
        func isLast(_ key: Key) -> Bool { key.kernels == 0 && key.names.count == 1 && key.names[0] == ("C", 1) }
        let terms = p.terms.map { (monomial: $0.key, value: $0.value, key: key($0.key)) }.sorted { a, b in
            if isLast(a.key) != isLast(b.key) { return isLast(b.key) }
            if a.key.degree != b.key.degree { return a.key.degree > b.key.degree }
            if a.key.kernels != b.key.kernels { return a.key.kernels > b.key.kernels }
            for (x, y) in zip(a.key.names, b.key.names) {
                if x.0 != y.0 { return Self.precedes(x.0, y.0) }
                if x.1 != y.1 { return x.1 > y.1 }
            }
            // 1+\sqrt{2}, but \pi-3
            if a.monomial.isOne != b.monomial.isOne { return isNumber ? a.monomial.isOne != a.value.isNegative && (a.monomial.isOne || b.value.isNegative) : b.monomial.isOne }
            return Monomial.precedes(b.monomial, a.monomial)
        }
        // 3-x rather than -x+3
        if terms.count == 2, terms[0].value.isNegative, !terms[1].value.isNegative, !isLast(terms[1].key) { return .total([term(terms[1].monomial, terms[1].value), term(terms[0].monomial, terms[0].value)]) }
        return .total(terms.map { term($0.monomial, $0.value) })
    }

    /// Alphabetical, small letters first, so that a constant `C` comes last.
    private static func precedes(_ a: String, _ b: String) -> Bool {
        func rank(_ s: String) -> Int { s.first?.isLowercase == true ? 0 : s.first == "\\" ? 1 : 2 }
        return rank(a) != rank(b) ? rank(a) < rank(b) : a < b
    }

    func number(_ value: Rational) -> Expr {
        guard prefersDecimals, !value.isInteger, let places = value.decimalPlaces, places <= 6 else { return Expr(value) }
        return value.isNegative ? .negative(.decimal(-value, places: places)) : .decimal(value, places: places)
    }

    /// For a hint: next to decimals a long fraction is shown as one too.
    func shown(_ value: Rational) -> Expr {
        guard prefersDecimals, !value.isInteger, value.decimalPlaces.map({ $0 > 6 }) ?? (value.bottom > 99), let rounded = Rational(value.double, places: max(0, 4 - Int(log10(max(abs(value.double), 1))))) else { return number(value) }
        return number(rounded)
    }

    /// `c\cdot m` with everything in its usual place.
    private func term(_ m: Monomial, _ value: Rational) -> Expr {
        let size = value.magnitude
        if m.isOne { return value.isNegative ? .negative(number(size)) : number(size) }
        var constants: [Expr] = [], variables: [(String, Expr)] = [], functions: [Expr] = [], exponents: [Expr] = [], signs: [Expr] = [], radicand: [Int: Rational] = [:], last: [Expr] = []
        for (atom, power) in m.powers {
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
        variables.sort { Self.precedes($0.0, $1.0) }
        let roots = radicand.sorted { $0.key < $1.key }.map { Expr.root(Expr($0.value), index: Expr($0.key)) }
        let sum = exponents.isEmpty ? nil : exponents.count == 1 ? exponents[0] : tidied(.add(exponents))
        var parts = signs, numeric = constants + roots
        let power = sum.map { Expr.raise(.e, $0) }
        if let power, sum!.variables.isEmpty { numeric.append(power) }
        let rest = variables.map(\.1) + (power != nil && !sum!.variables.isEmpty ? [power!] : []) + functions.sorted { $0.size(limit: 20) < $1.size(limit: 20) } + last
        // \frac{\sqrt{3}}{2}, \frac{\pi}{6}, but \frac{5}{6}x
        if !numeric.isEmpty, !size.isInteger, rest.isEmpty || !roots.isEmpty, !(prefersDecimals && size.decimalPlaces != nil) {
            let top = size.top.isOne ? numeric : [Expr(Rational(size.top))] + numeric
            parts.append(.quotient(.times(top), Expr(Rational(size.bottom))))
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
        guard var n = bottom.int else { return nil }
        var twos = 0, fives = 0
        while n % 2 == 0 { (n, twos) = (n / 2, twos + 1) }
        while n % 5 == 0 { (n, fives) = (n / 5, fives + 1) }
        return n == 1 ? max(twos, fives) : nil
    }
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
            for root in Roots.real(c.map(\.double)) {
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
        for (atom, rule) in rules where rule.power == 2 && !isConstant(atom) && f.bottom.degree(in: atom) == 0 && f.top.degree(in: atom) == 1 {
            let root = Poly(atom: atom)
            guard let top = f.top.divided(by: root), let bottom = f.bottom.divided(by: rule.value), let below = try? Poly.times(bottom, root) else { continue }
            let content = top.content, scale = Rational(content.bottom)
            return .quotient(expr(top.scaled(by: scale)), expr(below.scaled(by: scale)))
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
        let (top, count) = write(f.top)
        if f.isPolynomial { return count > 1 ? top : nil }
        let (bottom, below) = write(f.bottom)
        guard count > 1 || below > 1 else { return nil }
        if case .negative(let size) = top { return .negative(.quotient(size, bottom)) }
        return .quotient(top, bottom)
    }
}
