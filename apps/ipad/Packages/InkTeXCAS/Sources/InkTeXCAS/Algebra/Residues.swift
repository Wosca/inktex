import Foundation

/// Some of the numbers `0, 1, ..., m-1`, each of which stands for all whole numbers with that remainder.
struct Residues: Equatable {
    var modulus: Int
    var values: Set<Int>

    static let limit = 3000

    var isAll: Bool { values.count == modulus }

    /// The same numbers modulo a multiple of the modulus: 2 modulo 3 is 2 or 5 modulo 6.
    func spread(to wide: Int) -> Residues {
        wide == modulus ? self : Residues(modulus: wide, values: Set(values.flatMap { stride(from: $0, to: wide, by: modulus) }))
    }

    /// What they are modulo a divisor of the modulus: 2 or 5 modulo 6 is 2 modulo 3.
    func reduced(to small: Int) -> Residues { Residues(modulus: small, values: Set(values.map { $0 % small })) }

    /// Together with the conditions that are still to come.
    func joined(to parts: [Residues]) -> Residues {
        parts.reduce(self) { all, part in
            guard all.modulus % part.modulus != 0, let both = all.common(with: part), !both.values.isEmpty else { return all }
            return both
        }
    }

    func common(with other: Residues) -> Residues? {
        Self.shared(modulus, other.modulus).map { Residues(modulus: $0, values: spread(to: $0).values.intersection(other.spread(to: $0).values)) }
    }

    /// The least common multiple, or `nil` if listing its remainders would take too long.
    static func shared(_ a: Int, _ b: Int) -> Int? {
        let all = a / gcd(a, b) * b
        return all <= limit ? all : nil
    }

    static func gcd(_ a: Int, _ b: Int) -> Int { b == 0 ? abs(a) : gcd(b, a % b) }
}

/// Calculations with remainders. Powers may be huge, and `5^{-1}` or `\frac{1}{5}` is the number that gives 1 together with 5.
struct ResidueArithmetic {
    let modulus: Int
    let algebra: Algebra

    enum Failure: Error { case unsupported }

    /// An expression with everything worked out that does not depend on a letter.
    private indirect enum Term {
        case number(Int?), letter(Int), sum([Term]), product([Term]), power(Term, Int), inverse(Term)
    }

    func reduced(_ value: BigInt) -> Int {
        let m = BigInt(modulus)
        return ((value % m + m) % m).int ?? 0
    }

    func inverse(_ a: Int) -> Int? {
        var (r, s, x, y) = (modulus, a, 0, 1)
        while s != 0 { (r, s, x, y) = (s, r % s, y, x - r / s * y) }
        return r == 1 ? (x % modulus + modulus) % modulus : nil
    }

    private func power(_ a: Int, _ n: BigInt) -> Int {
        var result = 1 % modulus, base = a, n = n
        while !n.isZero {
            if !n.isEven { result = result * base % modulus }
            base = base * base % modulus
            n = n / 2
        }
        return result
    }

    private func whole(_ e: Expr) -> BigInt? { algebra.form(e)?.constant.flatMap { $0.isInteger ? $0.top : nil } }

    enum Remainder: Equatable {
        case number(Int)
        /// As for `2^{-1}` modulo 6
        case undefined
        case unknown

        var int: Int? { if case .number(let value) = self { return value } else { return nil } }
    }

    /// The remainder of something without letters.
    func remainder(_ e: Expr) -> Remainder {
        guard let term = try? term(e, []) else { return .unknown }
        return evaluate(term, []).map(Remainder.number) ?? .undefined
    }

    private func term(_ e: Expr, _ names: [String]) throws -> Term {
        let isPlain = e.variables.isEmpty
        func constant() throws -> Term {
            guard let value = algebra.form(e)?.constant else { throw Failure.unsupported }
            return .number(value.isInteger ? reduced(value.top) : inverse(reduced(value.bottom)).map { reduced(value.top) * $0 % modulus })
        }
        func folded(_ term: Term) -> Term { isPlain ? .number(evaluate(term, [])) : term }
        switch e {
        case .variable(let name):
            guard let i = names.firstIndex(of: name) else { throw Failure.unsupported }
            return .letter(i)
        case .number: return try constant()
        case .negative(let a): return folded(.product([.number(modulus - 1), try term(a, names)]))
        case .sum(let all): return folded(.sum(try all.map { try term($0, names) }))
        case .product(let all): return folded(.product(try all.map { try term($0, names) }))
        case .quotient(let a, let b):
            if isPlain { return try constant() }
            let divisor = try term(b, names)
            // n(n+1)/2 depends on more than the remainder of n.
            if case .number(let value) = divisor, value.flatMap(inverse) == nil { throw Failure.unsupported }
            return .product([try term(a, names), .inverse(divisor)])
        case .power(let a, let n):
            guard let n = whole(n) else { throw Failure.unsupported }
            let base = try term(a, names)
            if case .number(let value) = base {
                guard let value, let start = n.isNegative ? inverse(value) : value else { return .number(nil) }
                return .number(power(start, n.magnitude))
            }
            guard let n = n.int, abs(n) < 1000 else { throw Failure.unsupported }
            return n < 0 ? .power(.inverse(base), -n) : .power(base, n)
        default:
            guard isPlain else { throw Failure.unsupported }
            return try constant()
        }
    }

    private func evaluate(_ term: Term, _ values: [Int]) -> Int? {
        switch term {
        case .number(let value): return value
        case .letter(let i): return values[i]
        case .sum(let all):
            var result = 0
            for part in all {
                guard let value = evaluate(part, values) else { return nil }
                result = (result + value) % modulus
            }
            return result
        case .product(let all):
            var result = 1 % modulus
            for part in all {
                guard let value = evaluate(part, values) else { return nil }
                result = result * value % modulus
            }
            return result
        case .power(let a, let n): return evaluate(a, values).map { power($0, BigInt(n)) }
        case .inverse(let a): return evaluate(a, values).flatMap(inverse)
        }
    }

    /// The remainders for which all sides are equal. `nil` if that depends on more than the remainder.
    func solutions(_ sides: [Expr], _ x: String) -> Residues? {
        guard modulus <= Residues.limit, let terms = try? sides.map({ try term($0, [x]) }) else { return nil }
        let values = (0..<modulus).filter { start in
            guard let first = evaluate(terms[0], [start]) else { return false }
            return terms.dropFirst().allSatisfy { evaluate($0, [start]) == first }
        }
        return Residues(modulus: modulus, values: Set(values))
    }

    /// Whether all sides are equal for every choice, and whether for any.
    /// - Parameter known: Letters with a single remainder.
    func holds(_ sides: [Expr], _ names: [String], known: [String: Int]) -> (always: Bool, ever: Bool)? {
        let count = names.reduce(1) { known[$1] == nil ? min($0 * modulus, 10_000) : $0 }
        guard count < 5000, let terms = try? sides.map({ try term($0, names) }) else { return nil }
        var always = true, ever = false
        func walk(_ values: [Int]) {
            guard values.count < names.count else {
                let all = terms.map { evaluate($0, values) }, isEqual = all[0] != nil && all.allSatisfy { $0 == all[0] }
                (always, ever) = (always && isEqual, ever || isEqual)
                return
            }
            if let value = known[names[values.count]] { walk(values + [value]) } else { for value in 0..<modulus where always || !ever { walk(values + [value]) } }
        }
        walk([])
        return (always, ever)
    }
}
