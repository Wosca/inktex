import Foundation

/// The algebra got too large or left the known ground. Never shown to anyone: the checker goes on with numbers.
enum AlgebraFailure: Error { case tooLarge, unsupported, undefined }

/// A product of powers of atoms, sorted by atom. Atoms are numbered by `Algebra`.
struct Monomial: Hashable {
    /// Atom in the upper half, exponent in the lower.
    private(set) var parts: [UInt32]

    static let one = Monomial(parts: [])
    /// What fits into the lower half
    static let highest = 0xffff

    private init(parts: [UInt32]) { self.parts = parts }
    init(atom: Int, power: Int = 1) { parts = power == 0 ? [] : [UInt32(atom) << 16 | UInt32(power)] }

    var isOne: Bool { parts.isEmpty }
    var degree: Int { parts.reduce(0) { $0 + Int($1 & 0xffff) } }
    var highestPower: Int { parts.reduce(0) { max($0, Int($1 & 0xffff)) } }
    var powers: [(atom: Int, power: Int)] { parts.map { (Int($0 >> 16), Int($0 & 0xffff)) } }

    func power(of atom: Int) -> Int {
        for part in parts where part >> 16 == UInt32(atom) { return Int(part & 0xffff) }
        return 0
    }

    func without(_ atom: Int) -> Monomial { Monomial(parts: parts.filter { $0 >> 16 != UInt32(atom) }) }

    /// `Poly.times` makes sure that no exponent goes beyond `highest`.
    static func * (a: Monomial, b: Monomial) -> Monomial {
        if a.parts.isEmpty { return b }
        if b.parts.isEmpty { return a }
        var result: [UInt32] = [], i = 0, j = 0
        result.reserveCapacity(a.parts.count + b.parts.count)
        while i < a.parts.count || j < b.parts.count {
            if j == b.parts.count || i < a.parts.count && a.parts[i] >> 16 < b.parts[j] >> 16 {
                result.append(a.parts[i])
                i += 1
            } else if i == a.parts.count || b.parts[j] >> 16 < a.parts[i] >> 16 {
                result.append(b.parts[j])
                j += 1
            } else {
                result.append(a.parts[i] & 0xffff_0000 | min(a.parts[i] & 0xffff + b.parts[j] & 0xffff, 0xffff))
                (i, j) = (i + 1, j + 1)
            }
        }
        return Monomial(parts: result)
    }

    /// `nil` if it does not divide.
    func divided(by b: Monomial) -> Monomial? {
        if b.parts.isEmpty { return self }
        var result: [UInt32] = [], j = 0
        for part in parts {
            if j < b.parts.count, b.parts[j] >> 16 == part >> 16 {
                let (p, q) = (part & 0xffff, b.parts[j] & 0xffff)
                guard p >= q else { return nil }
                if p > q { result.append(part - q) }
                j += 1
            } else {
                result.append(part)
            }
        }
        return j == b.parts.count ? Monomial(parts: result) : nil
    }

    static func shared(_ a: Monomial, _ b: Monomial) -> Monomial {
        Monomial(parts: a.parts.compactMap { part in
            let q = UInt32(b.power(of: Int(part >> 16)))
            return q == 0 ? nil : part & 0xffff_0000 | min(part & 0xffff, q)
        })
    }

    /// Lexicographic, so that division ends.
    static func precedes(_ a: Monomial, _ b: Monomial) -> Bool {
        for (p, q) in zip(a.parts, b.parts) where p != q { return p >> 16 == q >> 16 ? p < q : p >> 16 > q >> 16 }
        return a.parts.count < b.parts.count
    }
}

/// A polynomial in atoms with rational coefficients.
struct Poly: Hashable {
    private(set) var terms: [Monomial: Rational] = [:]

    static let zero = Poly()
    static let one = Poly(.one)
    static let largest = 260

    init() {}
    init(_ value: Rational) { if !value.isZero { terms[.one] = value } }
    init(_ monomial: Monomial, _ value: Rational = .one) { if !value.isZero { terms[monomial] = value } }
    init(atom: Int, power: Int = 1) { terms[Monomial(atom: atom, power: power)] = .one }

    var isZero: Bool { terms.isEmpty }
    var isOne: Bool { constant?.isOne == true }
    /// The value if there are no atoms.
    var constant: Rational? { terms.isEmpty ? .zero : terms.count == 1 ? terms[.one] : nil }
    var atoms: Set<Int> { terms.keys.reduce(into: []) { result, m in for p in m.powers { result.insert(p.atom) } } }
    private var highestPower: Int { terms.keys.reduce(0) { max($0, $1.highestPower) } }
    var leading: (key: Monomial, value: Rational) { terms.max { Monomial.precedes($0.key, $1.key) }.map { ($0.key, $0.value) } ?? (.one, .zero) }

    mutating func add(_ monomial: Monomial, _ value: Rational) {
        guard let old = terms[monomial] else {
            if !value.isZero { terms[monomial] = value }
            return
        }
        let sum = old + value
        terms[monomial] = sum.isZero ? nil : sum
    }

    static func + (a: Poly, b: Poly) -> Poly {
        if a.terms.count < b.terms.count { return b + a }
        var result = a
        for (m, c) in b.terms { result.add(m, c) }
        return result
    }

    static prefix func - (a: Poly) -> Poly { a.scaled(by: -1) }
    static func - (a: Poly, b: Poly) -> Poly { a + -b }

    func scaled(by value: Rational) -> Poly {
        if value.isOne { return self }
        var result = Poly()
        if !value.isZero { result.terms = terms.mapValues { $0 * value } }
        return result
    }

    static func times(_ a: Poly, _ b: Poly) throws -> Poly {
        if let c = a.constant { return b.scaled(by: c) }
        if let c = b.constant { return a.scaled(by: c) }
        let size = a.terms.count * b.terms.count
        guard size <= 12_000, size < 200 || !Deadline.isOver, a.highestPower + b.highestPower <= Monomial.highest else { throw AlgebraFailure.tooLarge }
        var result = Poly()
        for (m, c) in a.terms { for (n, d) in b.terms { result.add(m * n, c * d) } }
        guard result.terms.count <= largest, result.terms.values.allSatisfy({ $0.bitWidth < 3000 }) else { throw AlgebraFailure.tooLarge }
        return result
    }

    func multiplied(by monomial: Monomial, _ value: Rational = .one) -> Poly {
        var result = Poly()
        for (m, c) in terms { result.terms[m * monomial] = c * value }
        return result
    }

    /// The exact quotient, or `nil` if there is a rest.
    func divided(by b: Poly) -> Poly? {
        if let c = b.constant { return c.inverse.map(scaled) }
        let lead = b.leading
        // Every term by itself, which never takes long
        if b.terms.count == 1 {
            var result = Poly()
            for (m, c) in terms {
                guard let m = m.divided(by: lead.key), let c = c.divided(by: lead.value) else { return nil }
                result.add(m, c)
            }
            return result
        }
        var rest = self, result = Poly()
        for _ in 0..<600 {
            if rest.isZero { return result }
            let top = rest.leading
            guard let m = top.key.divided(by: lead.key), let c = top.value.divided(by: lead.value), c.bitWidth < 3000, !Deadline.isOver else { return nil }
            result.add(m, c)
            for (n, d) in b.terms { rest.add(n * m, -(c * d)) }
            guard rest.terms.count <= Self.largest * 2 else { return nil }
        }
        return nil
    }

    func degree(in atom: Int) -> Int { terms.keys.reduce(0) { max($0, $1.power(of: atom)) } }

    /// Coefficients by power of one atom, lowest first.
    func coefficients(in atom: Int) -> [Poly] {
        var result = Array(repeating: Poly(), count: degree(in: atom) + 1)
        for (m, c) in terms { result[m.power(of: atom)].terms[m.without(atom)] = c }
        return result
    }

    func derivative(in atom: Int) -> Poly {
        coefficients(in: atom).enumerated().dropFirst().reduce(Poly()) { sum, part in sum + part.element.multiplied(by: Monomial(atom: atom, power: part.offset - 1), Rational(part.offset)) }
    }

    /// The rational factor that leaves whole coefficients without a common divisor and a positive leading one.
    var content: Rational {
        guard !terms.isEmpty else { return .one }
        var top = BigInt.zero, bottom = BigInt.one
        for c in terms.values {
            top = BigInt.gcd(top, c.top)
            bottom = bottom / BigInt.gcd(bottom, c.bottom) * c.bottom
        }
        let size = Rational(top.magnitude, bottom)!
        return leading.value.isNegative ? -size : size
    }

    var monomialContent: Monomial {
        var result: Monomial?
        for m in terms.keys {
            result = result.map { Monomial.shared($0, m) } ?? m
            if result?.isOne == true { break }
        }
        return result ?? .one
    }

    func replacing(_ atom: Int, with value: Poly) throws -> Poly {
        var result = Poly()
        for c in coefficients(in: atom).reversed() { result = try Poly.times(result, value) + c }
        return result
    }

    // MARK: Greatest common divisor

    static func gcd(_ a: Poly, _ b: Poly) -> Poly {
        var work = 400
        return gcd(a, b, &work) ?? .one
    }

    /// `nil` if it takes too long. The result has whole coefficients without a common divisor.
    private static func gcd(_ a: Poly, _ b: Poly, _ work: inout Int) -> Poly? {
        work -= 1
        guard work > 0, work & 7 != 0 || !Deadline.isOver else { return nil }
        if a.isZero { return b.primitive }
        if b.isZero { return a.primitive }
        if a.constant != nil || b.constant != nil { return .one }
        let (a, b) = (a.primitive, b.primitive)
        if a == b { return a }
        let monomial = Monomial.shared(a.monomialContent, b.monomialContent)
        if a.terms.count == 1 || b.terms.count == 1 { return Poly(monomial) }
        let (inA, inB) = (a.atoms, b.atoms)
        // An atom of only one of them cannot be in the common part, so only its coefficients count.
        if let only = inA.subtracting(inB).min() { return gcd(content(a, only, &work), b, &work) }
        if let only = inB.subtracting(inA).min() { return gcd(a, content(b, only, &work), &work) }
        guard let atom = inA.sorted().min(by: { a.degree(in: $0) + b.degree(in: $0) < a.degree(in: $1) + b.degree(in: $1) }) else { return .one }
        guard let ca = content(a, atom, &work), let cb = content(b, atom, &work), let shared = gcd(ca, cb, &work),
              var p = a.divided(by: ca), var q = b.divided(by: cb) else { return nil }
        if p.degree(in: atom) < q.degree(in: atom) { swap(&p, &q) }
        while !q.isZero {
            work -= 1
            guard work > 0 else { return nil }
            if q.degree(in: atom) == 0 {
                p = .one
                break
            }
            guard var rest = pseudoRemainder(p, q, atom) else { return nil }
            if !rest.isZero {
                guard let c = content(rest, atom, &work), let smaller = rest.divided(by: c) else { return nil }
                rest = smaller.primitive
            }
            (p, q) = (q, rest)
        }
        return (try? times(shared, p))?.primitive
    }

    private static func gcd(_ a: Poly?, _ b: Poly?, _ work: inout Int) -> Poly? {
        guard let a, let b else { return nil }
        return gcd(a, b, &work)
    }

    var primitive: Poly { isZero ? self : scaled(by: content.inverse!) }

    /// The common divisor of the coefficients in one atom.
    private static func content(_ a: Poly, _ atom: Int, _ work: inout Int) -> Poly? {
        var result = Poly.zero
        for c in a.coefficients(in: atom) where !c.isZero {
            guard let next = gcd(result, c, &work) else { return nil }
            result = next
            if result.isOne { break }
        }
        return result
    }

    private static func pseudoRemainder(_ a: Poly, _ b: Poly, _ atom: Int) -> Poly? {
        let divisor = b.coefficients(in: atom), lead = divisor[divisor.count - 1]
        var rest = a
        while !rest.isZero, rest.degree(in: atom) >= divisor.count - 1 {
            guard !Deadline.isOver else { return nil }
            let degree = rest.degree(in: atom), top = rest.coefficients(in: atom)[degree]
            guard let scaled = try? times(rest, lead), let step = try? times(b, top) else { return nil }
            rest = scaled - step.multiplied(by: Monomial(atom: atom, power: degree - divisor.count + 1))
            guard rest.terms.count <= largest else { return nil }
        }
        return rest
    }
}

/// A quotient of polynomials in lowest terms. The denominator has whole coefficients and a positive leading one.
struct Fraction: Hashable {
    private(set) var top: Poly
    private(set) var bottom: Poly

    static let zero = Fraction(Rational.zero)
    static let one = Fraction(Rational.one)

    init(_ value: Rational) { (top, bottom) = (Poly(value), .one) }
    init(_ top: Poly) { (self.top, bottom) = (top, .one) }

    init(_ top: Poly, _ bottom: Poly) throws {
        guard !bottom.isZero else { throw AlgebraFailure.undefined }
        if let c = bottom.constant {
            (self.top, self.bottom) = (top.scaled(by: c.inverse!), .one)
            return
        }
        if top.isZero {
            (self.top, self.bottom) = (.zero, .one)
            return
        }
        let shared = Poly.gcd(top, bottom)
        let (t, b) = shared.isOne ? (top, bottom) : (top.divided(by: shared) ?? top, bottom.divided(by: shared) ?? bottom)
        let content = b.content
        (self.top, self.bottom) = (t.scaled(by: content.inverse!), b.scaled(by: content.inverse!))
    }

    var isZero: Bool { top.isZero }
    var isPolynomial: Bool { bottom.isOne }
    var constant: Rational? { bottom.isOne ? top.constant : nil }
    var atoms: Set<Int> { top.atoms.union(bottom.atoms) }

    static prefix func - (a: Fraction) -> Fraction {
        var result = a
        result.top = -a.top
        return result
    }
}
