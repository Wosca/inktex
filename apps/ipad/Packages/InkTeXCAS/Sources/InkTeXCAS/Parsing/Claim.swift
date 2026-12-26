import Foundation

/// One side of a relation, with the LaTeX it was written in.
struct Side: Equatable, Sendable {
    var expr: Expr
    var latex: String

    init(_ expr: Expr, latex: String? = nil) { (self.expr, self.latex) = (expr, latex ?? expr.latex) }
}

/// Sides joined by relations: `a = b = c`, `0 < 2x < 6`.
struct Chain: Equatable, Sendable {
    /// The first side is `nil` in a line that starts with `=`.
    var sides: [Side?]
    var relations: [Relation]
    /// The `m` of `\pmod{m}`.
    var modulus: Expr?

    init(_ sides: [Side?], _ relations: [Relation], modulus: Expr? = nil) { (self.sides, self.relations, self.modulus) = (sides, relations, modulus) }
    init(_ left: Expr, _ relation: Relation = .equal, _ right: Expr) { self.init([Side(left), Side(right)], [relation]) }

    var left: Side? { sides.first ?? nil }
    var right: Side? { sides.count > 1 ? sides[sides.count - 1] : nil }
    var exprs: [Expr] { sides.compactMap { $0?.expr } }
    var variables: Set<String> { exprs.variables }
    var isEquation: Bool { sides.count == 2 && relations[0] == .equal && sides[0] != nil && modulus == nil }
    /// `x = 3`, with everything that belongs to one variable on the right.
    var solvedName: String? {
        guard sides.count == 2, relations[0].claimsEquality, modulus == nil, let name = left?.expr.name, let right, !right.expr.depends(on: name) else { return nil }
        return name
    }

    var latex: String {
        var text = sides[0]?.latex ?? ""
        for (relation, side) in zip(relations, sides.dropFirst()) { text = Printer.join(text + relation.rawValue, side?.latex ?? "") }
        return text + (modulus.map { "\\pmod{\($0.latex)}" } ?? "")
    }
}

/// A set of numbers.
indirect enum SetExpr: Equatable, Sendable {
    case finite([Expr])
    case interval(Expr, Expr, isLeftClosed: Bool, isRightClosed: Bool)
    case union([SetExpr])
    case intersection([SetExpr])
    case without(SetExpr, SetExpr)
    case reals, integers, naturals, rationals, complexes, empty

    var exprs: [Expr] {
        switch self {
        case .finite(let all): return all
        case .interval(let a, let b, _, _): return [a, b]
        case .union(let all), .intersection(let all): return all.flatMap(\.exprs)
        case .without(let a, let b): return a.exprs + b.exprs
        default: return []
        }
    }

    func map(_ transform: (Expr) -> Expr) -> SetExpr {
        switch self {
        case .finite(let all): return .finite(all.map(transform))
        case .interval(let a, let b, let left, let right): return .interval(transform(a), transform(b), isLeftClosed: left, isRightClosed: right)
        case .union(let all): return .union(all.map { $0.map(transform) })
        case .intersection(let all): return .intersection(all.map { $0.map(transform) })
        case .without(let a, let b): return .without(a.map(transform), b.map(transform))
        default: return self
        }
    }
}

/// What a line says.
indirect enum Claim: Equatable, Sendable {
    /// Also a lone expression, as a chain with one side.
    case chain(Chain)
    /// `x \in (0, 3]`
    case member(Side, SetExpr, isNot: Bool)
    /// A set without a variable, such as `S = \{1, 2\}`.
    case solutionSet(SetExpr)
    /// One of them holds: `x = 1 \text{ or } x = 2`.
    case any([Claim])
    /// All hold: a system, or `x = 1, y = 2`.
    case all([Claim])
    case noSolution
    case allReals
    /// "undefined", "does not exist"
    case undefined

    var chains: [Chain] {
        switch self {
        case .chain(let chain): return [chain]
        case .any(let all), .all(let all): return all.flatMap(\.chains)
        default: return []
        }
    }

    var exprs: [Expr] {
        switch self {
        case .chain(let chain): return chain.exprs + (chain.modulus.map { [$0] } ?? [])
        case .member(let side, let set, _): return [side.expr] + set.exprs
        case .solutionSet(let set): return set.exprs
        case .any(let all), .all(let all): return all.flatMap(\.exprs)
        case .noSolution, .allReals, .undefined: return []
        }
    }

    var variables: Set<String> { exprs.reduce(into: []) { $0.formUnion($1.variables) } }
    var chain: Chain? { if case .chain(let chain) = self { return chain } else { return nil } }

    func contains(where matches: (Expr) -> Bool) -> Bool { exprs.contains { $0.contains(where: matches) } }
    func contains(where matches: (Relation) -> Bool) -> Bool { chains.contains { $0.relations.contains(where: matches) } }

    /// Changes every expression and keeps what was written.
    func map(_ transform: (Expr) -> Expr) -> Claim {
        func side(_ s: Side) -> Side { Side(transform(s.expr), latex: s.latex) }
        switch self {
        case .chain(let chain): return .chain(Chain(chain.sides.map { $0.map(side) }, chain.relations, modulus: chain.modulus.map(transform)))
        case .member(let s, let set, let isNot): return .member(side(s), set.map(transform), isNot: isNot)
        case .solutionSet(let set): return .solutionSet(set.map(transform))
        case .any(let all): return .any(all.map { $0.map(transform) })
        case .all(let all): return .all(all.map { $0.map(transform) })
        case .noSolution, .allReals, .undefined: return self
        }
    }
}

/// One claim of a line, with what stands around it.
struct Step: Equatable, Sendable {
    var claim: Claim
    /// `x \neq 2`, `x > 0` or `n \in \mathbb{Z}` written behind it.
    var conditions: [Claim] = []
    /// Introduced by an arrow or a "so": it is meant to follow from what is above.
    var isDerived = false
    /// Behind a plain arrow, which may also mean "goes to" or "becomes".
    var isLoose = false
    /// Introduced by "let", "solve" and the like: it starts something new.
    var isGiven = false
    /// The LaTeX of this step.
    var latex = ""
}

struct Line: Equatable, Sendable {
    var steps: [Step]
    /// Choices of reading that came up while parsing.
    var ambiguities: Reading = []
}
