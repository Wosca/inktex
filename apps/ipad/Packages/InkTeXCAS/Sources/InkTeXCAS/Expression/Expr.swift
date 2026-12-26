import Foundation

public enum MathConstant: String, Hashable, Sendable {
    case pi = "\\pi", e = "e", i = "i", infinity = "\\infty"
}

public enum MathFunction: String, Hashable, Sendable, CaseIterable {
    case sin, cos, tan, sec, csc, cot
    case arcsin, arccos, arctan, arcsec, arccsc, arccot
    case sinh, cosh, tanh, sech, csch, coth
    case arsinh, arcosh, artanh
    /// `\log` without a base is `.log`: base ten, or natural where that is the only way to make sense of a line.
    case exp, ln, log
    case abs, floor, ceil, factorial
    case re = "Re", im = "Im", conjugate, arg

    var isTrigonometric: Bool { [.sin, .cos, .tan, .sec, .csc, .cot].contains(self) }
    var isInverseTrigonometric: Bool { [.arcsin, .arccos, .arctan, .arcsec, .arccsc, .arccot].contains(self) }
}

/// Functions of several arguments that are only ever evaluated.
public enum ListFunction: String, Hashable, Sendable { case max, min, gcd, lcm, mod }

/// Maths as a tree, in the form in which it was written: nothing is simplified, so a slip can be found where it was made.
public indirect enum Expr: Hashable, Sendable {
    case number(Rational)
    /// A number written with a point. It may stand for a rounded value.
    case decimal(Rational, places: Int)
    case constant(MathConstant)
    case variable(String)
    /// The sign of `\pm`: 1 or -1, the same everywhere in a statement.
    case plusMinus
    case sum([Expr])
    case product([Expr])
    case quotient(Expr, Expr)
    case power(Expr, Expr)
    case root(Expr, index: Expr)
    case negative(Expr)
    case function(MathFunction, Expr)
    case log(base: Expr, Expr)
    case list(ListFunction, [Expr])
    case degrees(Expr)
    /// `f(x)`, `f'(x)`, `\frac{dy}{dx}`: a function by name, with the number of derivatives.
    case apply(String, primes: Int, [Expr])
    case derivative(Expr, by: String, order: Int)
    case integral(Expr, by: String, from: Expr?, to: Expr?)
    /// `side` is 1 for a limit from above, -1 from below, 0 for both.
    case limit(Expr, by: String, to: Expr, side: Int)
    case series(Expr, by: String, from: Expr, to: Expr, isProduct: Bool)
    case binomial(Expr, Expr)
    /// `[F]_a^b`; without `from` the value at one point.
    case evaluated(Expr, by: String, from: Expr?, to: Expr)
    /// Rows. A vector is a matrix with one column.
    case matrix([[Expr]])
    case transpose(Expr)
    case determinant(Expr)
    case cross(Expr, Expr)
    case piecewise([Piece])

    public struct Piece: Hashable, Sendable {
        let value: Expr
        /// Sides and relations of the condition; empty for "otherwise".
        let sides: [Expr]
        let relations: [Relation]
    }
}

public enum Relation: String, Hashable, Sendable {
    case equal = "=", less = "<", greater = ">", lessOrEqual = "\\leq", greaterOrEqual = "\\geq"
    case unequal = "\\neq", approximately = "\\approx", equivalent = "\\equiv", similar = "\\sim"

    var isInequality: Bool { [.less, .greater, .lessOrEqual, .greaterOrEqual].contains(self) }
    var isStrict: Bool { self == .less || self == .greater }
    var claimsEquality: Bool { self == .equal || self == .approximately || self == .equivalent }

    var flipped: Relation {
        switch self {
        case .less: return .greater
        case .greater: return .less
        case .lessOrEqual: return .greaterOrEqual
        case .greaterOrEqual: return .lessOrEqual
        default: return self
        }
    }

    /// `<` for `≤` and the other way round.
    var otherStrictness: Relation {
        switch self {
        case .less: return .lessOrEqual
        case .lessOrEqual: return .less
        case .greater: return .greaterOrEqual
        case .greaterOrEqual: return .greater
        default: return self
        }
    }
}

// MARK: - Building

extension Expr {
    static let zero = Expr.number(.zero)
    static let one = Expr.number(.one)
    static let two = Expr.number(2)
    static let minusOne = Expr.negative(.one)
    static let i = Expr.constant(.i)
    static let pi = Expr.constant(.pi)
    static let e = Expr.constant(.e)
    static let infinity = Expr.constant(.infinity)

    init(_ value: Int) { self = value < 0 ? .negative(.number(Rational(-value))) : .number(Rational(value)) }

    init(_ value: Rational) {
        let size = value.magnitude
        let plain: Expr = size.isInteger ? .number(size) : .quotient(.number(Rational(size.top)), .number(Rational(size.bottom)))
        self = value.isNegative ? .negative(plain) : plain
    }

    static func + (a: Expr, b: Expr) -> Expr { .sum(a.terms + b.terms) }
    static func - (a: Expr, b: Expr) -> Expr { .sum(a.terms + [.negative(b)]) }
    static func * (a: Expr, b: Expr) -> Expr { .product(a.factors + b.factors) }
    static func / (a: Expr, b: Expr) -> Expr { .quotient(a, b) }
    static func ^ (a: Expr, n: Int) -> Expr { .power(a, Expr(n)) }
    static func ^ (a: Expr, n: Expr) -> Expr { .power(a, n) }
    static func sqrt(_ a: Expr) -> Expr { .root(a, index: .two) }

    /// The parts of a sum, or the expression itself.
    var terms: [Expr] { if case .sum(let all) = self { return all } else { return [self] } }
    var factors: [Expr] { if case .product(let all) = self { return all } else { return [self] } }

    static func total(_ terms: [Expr]) -> Expr { terms.isEmpty ? .zero : terms.count == 1 ? terms[0] : .sum(terms) }
    static func times(_ factors: [Expr]) -> Expr { factors.isEmpty ? .one : factors.count == 1 ? factors[0] : .product(factors) }
}

// MARK: - Structure

extension Expr {
    var children: [Expr] {
        switch self {
        case .number, .decimal, .constant, .variable, .plusMinus: return []
        case .sum(let all), .product(let all), .list(_, let all), .apply(_, _, let all): return all
        case .quotient(let a, let b), .power(let a, let b), .root(let a, let b), .log(let a, let b), .binomial(let a, let b), .cross(let a, let b):
            return [a, b]
        case .negative(let a), .function(_, let a), .degrees(let a), .derivative(let a, _, _), .transpose(let a), .determinant(let a): return [a]
        case .integral(let a, _, let from, let to): return [a] + [from, to].compactMap { $0 }
        case .limit(let a, _, let to, _): return [a, to]
        case .series(let a, _, let from, let to, _): return [a, from, to]
        case .evaluated(let a, _, let from, let to): return [a] + [from].compactMap { $0 } + [to]
        case .matrix(let rows): return rows.flatMap { $0 }
        case .piecewise(let pieces): return pieces.flatMap { [$0.value] + $0.sides }
        }
    }

    /// The same node with other children, in the order of `children`.
    func with(_ new: [Expr]) -> Expr {
        switch self {
        case .number, .decimal, .constant, .variable, .plusMinus: return self
        case .sum: return .sum(new)
        case .product: return .product(new)
        case .list(let name, _): return .list(name, new)
        case .apply(let name, let primes, _): return .apply(name, primes: primes, new)
        case .quotient: return .quotient(new[0], new[1])
        case .power: return .power(new[0], new[1])
        case .root: return .root(new[0], index: new[1])
        case .log: return .log(base: new[0], new[1])
        case .binomial: return .binomial(new[0], new[1])
        case .cross: return .cross(new[0], new[1])
        case .negative: return .negative(new[0])
        case .function(let name, _): return .function(name, new[0])
        case .degrees: return .degrees(new[0])
        case .derivative(_, let name, let order): return .derivative(new[0], by: name, order: order)
        case .transpose: return .transpose(new[0])
        case .determinant: return .determinant(new[0])
        case .integral(_, let name, let from, let to):
            return .integral(new[0], by: name, from: from == nil ? nil : new[1], to: to == nil ? nil : new[new.count - 1])
        case .limit(_, let name, _, let side): return .limit(new[0], by: name, to: new[1], side: side)
        case .series(_, let name, _, _, let isProduct): return .series(new[0], by: name, from: new[1], to: new[2], isProduct: isProduct)
        case .evaluated(_, let name, let from, _): return .evaluated(new[0], by: name, from: from == nil ? nil : new[1], to: new[new.count - 1])
        case .matrix(let rows):
            var rest = new[...]
            return .matrix(rows.map { row in
                defer { rest = rest.dropFirst(row.count) }
                return Array(rest.prefix(row.count))
            })
        case .piecewise(let pieces):
            var rest = new[...]
            return .piecewise(pieces.map { piece in
                let value = rest.removeFirst(), sides = Array(rest.prefix(piece.sides.count))
                rest = rest.dropFirst(piece.sides.count)
                return Piece(value: value, sides: sides, relations: piece.relations)
            })
        }
    }

    /// Rebuilds the tree from the leaves up.
    func map(_ transform: (Expr) -> Expr) -> Expr {
        let children = children
        return transform(children.isEmpty ? self : with(children.map { $0.map(transform) }))
    }

    func contains(where matches: (Expr) -> Bool) -> Bool {
        matches(self) || children.contains { $0.contains(where: matches) }
    }

    /// Nodes, counted up to `limit`.
    func size(limit: Int = .max) -> Int {
        var count = 1
        for child in children {
            if count >= limit { return count }
            count += child.size(limit: limit - count)
        }
        return count
    }

    var depth: Int { 1 + (children.map(\.depth).max() ?? 0) }

    /// The name that this node gives a meaning to inside itself, such as the index of a sum.
    private var boundName: String? {
        switch self {
        case .integral(_, let name, _, _?), .limit(_, let name, _, _), .series(_, let name, _, _, _), .evaluated(_, let name, _, _): return name
        default: return nil
        }
    }

    /// Unknowns whose value matters. The index of a sum or the variable of a definite integral does not.
    var variables: Set<String> {
        var result = Set<String>()
        collectVariables(into: &result)
        return result
    }

    private func collectVariables(into result: inout Set<String>) {
        if case .variable(let name) = self { result.insert(name) }
        guard let bound = boundName else {
            for child in children { child.collectVariables(into: &result) }
            return
        }
        let children = children
        var inner = children[0].variables
        inner.remove(bound)
        result.formUnion(inner)
        for child in children.dropFirst() { child.collectVariables(into: &result) }
    }

    func depends(on name: String) -> Bool {
        switch self {
        case .variable(let own): return own == name
        case .number, .decimal, .constant, .plusMinus: return false
        default:
            guard let bound = boundName, bound == name else { return children.contains { $0.depends(on: name) } }
            return children.dropFirst().contains { $0.depends(on: name) }
        }
    }

    /// Replaces a variable, except where it is the index of a sum and the like.
    func replacing(_ name: String, with value: Expr) -> Expr {
        replacing([name: value])
    }

    func replacing(_ values: [String: Expr]) -> Expr {
        if values.isEmpty { return self }
        if case .variable(let name) = self { return values[name] ?? self }
        var children = children
        guard !children.isEmpty else { return self }
        if let bound = boundName, values[bound] != nil {
            var inner = values
            inner[bound] = nil
            children[0] = children[0].replacing(inner)
            for i in children.indices.dropFirst() { children[i] = children[i].replacing(values) }
            return with(children)
        }
        for i in children.indices { children[i] = children[i].replacing(values) }
        return with(children)
    }

    /// The value at a point: derivatives come first, then the point is put in.
    func evaluated(_ name: String, at point: Expr) -> Expr {
        let open = usesCalculus ? map { node -> Expr in
            guard case .derivative(let a, name, let order) = node else { return node }
            return (0..<order).reduce(a) { result, _ in result.differentiated(by: name) }
        } : self
        return open.replacing(name, with: point)
    }

    /// Without parts that vanish at infinity: `A+B/\infty` is `A`.
    var settled: Expr {
        guard contains(where: { $0 == .infinity }) else { return self }
        func isGrowing(_ e: Expr) -> Bool {
            switch e {
            case .constant(.infinity): return true
            case .product(let all): return all.contains(where: isGrowing) && !all.contains { $0.isZero }
            case .quotient(let a, let b): return isGrowing(a) && !b.contains { $0 == .infinity }
            case .power(let a, let n): return isGrowing(a) && n.rational.map { !$0.isNegative && !$0.isZero } == true || (a == .e || a.rational.map { $0 > .one } == true) && isGrowing(n)
            case .function(.exp, let a): return isGrowing(a)
            default: return false
            }
        }
        return map { node in
            switch node {
            case .quotient(let a, let b) where isGrowing(b) && !a.contains(where: { $0 == .infinity }): return .zero
            case .power(let a, let n) where a == .e && n.unsigned.isNegative && isGrowing(n.unsigned.1): return .zero
            case .function(.exp, let n) where n.unsigned.isNegative && isGrowing(n.unsigned.1): return .zero
            case .product(let all) where all.contains(where: \.isZero) && !all.contains(where: isGrowing): return .zero
            default: return node
            }
        }
    }

    /// Unknown functions such as `y'` as if they were letters.
    var lettered: Expr { hasOpenPart ? map { $0.isOpen ? .variable(Printer.text($0)) : $0 } : self }

    /// Letters that stand for matrices, or vectors that are multiplied with each other. Their order matters and they cannot be cancelled.
    var hasMatrixLetters: Bool {
        contains {
            switch $0 {
            case .transpose(let a): return !a.hasMatrix
            case .cross: return true
            case .product(let all): return all.filter { $0.name.map { $0.hasPrefix("\\vec{") || $0.hasPrefix("\\mathbf{") || $0.hasPrefix("\\hat{") || $0.hasSuffix("_{+}") || $0.hasSuffix("_{-}") } == true }.count > 1
            default: return false
            }
        }
    }

    /// Replaces every copy of a part.
    func replacing(part: Expr, with new: Expr) -> Expr { map { $0 == part ? new : $0 } }

    var hasPlusMinus: Bool { contains { $0 == .plusMinus } }
    var hasDecimals: Bool { contains { if case .decimal(_, let places) = $0 { return places > 0 } else { return false } } }
    var hasMatrix: Bool { contains { if case .matrix = $0 { return true } else { return false } } }
    var isComplex: Bool {
        contains {
            switch $0 {
            case .constant(.i), .function(.re, _), .function(.im, _), .function(.conjugate, _), .function(.arg, _): return true
            default: return false
            }
        }
    }

    /// With `u(t)` and `u[n]`, which are one from zero on, left out.
    var withoutSteps: Expr { map { if case .apply(let name, 0, let all) = $0, name == "u" || name == "u[", all.count == 1, all[0].name != nil { return .one } else { return $0 } } }

    /// An arrow, a unit vector or a bold letter
    var hasVectorLetters: Bool { variables.contains { name in ["\\vec{", "\\hat{", "\\mathbf{"].contains(where: name.hasPrefix) } }

    /// `\sin k_{n}x`: the values of k_{n} are chosen so that something fits.
    var hasIndexInWave: Bool { contains { if case .function(let name, let u) = $0 { return name.isTrigonometric && u.variables.contains { v in ["_{n}", "_{m}", "_{k}", "_{l}", "_{j}"].contains(where: v.hasSuffix) } } else { return false } } }

    /// How many operations it takes.
    var steps: Int { children.reduce(children.isEmpty ? 0 : 1) { $0 + $1.steps } }

    /// `f(x)` where nothing says what f is.
    var hasUnknownFunction: Bool { contains { if case .apply = $0 { return true } else { return false } } }

    /// A function without a formula, or a derivative or integral of a letter that does not say how it depends on the variable: `\int f\,d\mu`.
    var isOpen: Bool {
        switch self {
        case .apply: return true
        case .derivative(let a, let x, _), .integral(let a, let x, nil, nil): return !a.depends(on: x) && !a.variables.isEmpty
        // \int_{0}^{L}|\psi_{n}|^{2}dx and \int_{0}^{L}u_{xx}dx: the letters depend on x without saying so.
        case .integral(let a, let x, let from, let to):
            // The bounds of a convolution are often in the wrong order outside of some range.
            if [from, to].contains(where: { $0?.contains { if case .list = $0 { return true } else { return false } } == true }) { return true }
            return a.variables.contains { v in v != x && (["\\psi", "\\Psi", "\\phi_"].contains(where: v.hasPrefix) || v.contains("_{\(x)")) }
        default: return false
        }
    }
    var hasOpenPart: Bool { contains(where: \.isOpen) }

    var usesCalculus: Bool {
        contains {
            switch $0 {
            case .derivative, .integral, .limit, .evaluated: return true
            case .apply(_, let primes, _): return primes > 0
            default: return false
            }
        }
    }

    var isIndefiniteIntegral: Bool { if case .integral(_, _, nil, nil) = self { return true } else { return false } }
    var hasIndefiniteIntegral: Bool { contains(where: \.isIndefiniteIntegral) }

    /// The exact value of a plain number, fraction or negative of one.
    var rational: Rational? {
        switch self {
        case .number(let value), .decimal(let value, _): return value
        case .negative(let a): return a.rational.map { -$0 }
        case .quotient(let a, let b):
            guard let a = a.rational, let b = b.rational else { return nil }
            return a.divided(by: b)
        default: return nil
        }
    }

    var int: Int? { rational?.int }
    var isZero: Bool { rational?.isZero == true }
    var isOne: Bool { rational?.isOne == true }

    /// The variable if this is one.
    var name: String? { if case .variable(let name) = self { return name } else { return nil } }

    /// Without an outer minus sign, and whether there was one.
    var unsigned: (isNegative: Bool, Expr) {
        switch self {
        case .negative(let a):
            let inner = a.unsigned
            return (!inner.isNegative, inner.1)
        case .number(let value) where value.isNegative: return (true, .number(-value))
        case .product(let all):
            guard let first = all.first else { return (false, self) }
            let inner = first.unsigned
            return inner.isNegative ? (true, .product([inner.1] + all.dropFirst())) : (false, self)
        default: return (false, self)
        }
    }

    var negated: Expr {
        if case .negative(let a) = self { return a }
        return .negative(self)
    }
}

extension Sequence where Element == Expr {
    var variables: Set<String> { reduce(into: []) { $0.formUnion($1.variables) } }
}
