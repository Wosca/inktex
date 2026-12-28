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
    var isEquation: Bool { sides.count == 2 && relations[0] == .equal && sides[0] != nil && sides[1] != nil && modulus == nil }
    /// `x = 3`, with everything that belongs to one variable on the right.
    var solvedName: String? {
        guard sides.count == 2, relations[0].claimsEquality, modulus == nil, let name = left?.expr.name, let right, !right.expr.depends(on: name) else { return nil }
        return name
    }

    /// `x = 3` for `3 = x`, but `T(0) = T_{0}` as it is
    var turned: Chain {
        guard sides.count == 2, relations[0].claimsEquality, modulus == nil, let left, let right, right.expr.name != nil, left.expr.variables.isEmpty, !left.expr.hasUnknownFunction else { return self }
        return Chain([right, left], relations)
    }

    /// `x > \frac{6}{2}` for `x > \frac{6}{2} = 3`: what stands behind the equals sign only works out the bound.
    var withoutCalculations: Chain {
        var result = Chain([sides[0]], [])
        for (relation, side) in zip(relations, sides.dropFirst()) {
            if relation.claimsEquality, let last = result.sides.last ?? nil, let side, last.expr.variables.isEmpty, side.expr.variables.isEmpty { continue }
            result.sides.append(side)
            result.relations.append(relation)
        }
        return result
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
    /// `\{x \mid x > 2\}`: the values of a letter for which something holds.
    case builder(String, Claim)
    case reals, integers, naturals, rationals, complexes, empty

    var exprs: [Expr] {
        switch self {
        case .finite(let all): return all
        case .interval(let a, let b, _, _): return [a, b]
        case .union(let all), .intersection(let all): return all.flatMap(\.exprs)
        case .without(let a, let b): return a.exprs + b.exprs
        case .builder(_, let claim): return claim.exprs
        default: return []
        }
    }

    /// Without the letter that a set is built with.
    var variables: Set<String> {
        switch self {
        case .union(let all), .intersection(let all): return all.reduce(into: []) { $0.formUnion($1.variables) }
        case .without(let a, let b): return a.variables.union(b.variables)
        case .builder(let name, let claim): return claim.variables.subtracting([name])
        default: return exprs.variables
        }
    }

    func map(_ transform: (Expr) -> Expr) -> SetExpr {
        switch self {
        case .finite(let all): return .finite(all.map(transform))
        case .interval(let a, let b, let left, let right): return .interval(transform(a), transform(b), isLeftClosed: left, isRightClosed: right)
        case .union(let all): return .union(all.map { $0.map(transform) })
        case .intersection(let all): return .intersection(all.map { $0.map(transform) })
        case .without(let a, let b): return .without(a.map(transform), b.map(transform))
        case .builder(let name, let claim): return .builder(name, claim.map(transform))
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

    /// The chains that hold in any case: `x = 2 \text{ or } x = 3` has none, but `F = -kx, F = ma` are two formulas.
    var facts: [Chain] {
        switch self {
        case .chain(let chain): return [chain]
        case .all(let all): return all.flatMap(\.facts)
        case .any(let all):
            let isFormulas = chains.count == all.count && Set(chains.map(\.solvedName)).count == 1 && chains.allSatisfy { $0.solvedName != nil && $0.right?.expr.variables.isEmpty == false }
            return isFormulas || all.count == 1 ? all.flatMap(\.facts) : []
        default: return []
        }
    }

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

    var variables: Set<String> {
        switch self {
        case .member(let side, let set, _): return side.expr.variables.union(set.variables)
        case .solutionSet(let set): return set.variables
        case .any(let all), .all(let all): return all.reduce(into: []) { $0.formUnion($1.variables) }
        default: return exprs.variables
        }
    }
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
    /// Behind a comma after an equation: `x = 3` in `2x = 6, x = 3`, but also in `2x = 1, x = 3`.
    var isListed = false
    /// Behind a plain arrow, which may also mean "goes to" or "becomes".
    var isLoose = false
    /// Behind `\Leftrightarrow`: the step above has to follow from this one as well.
    var isEquivalent = false
    /// Introduced by "let", "solve" and the like: it starts something new.
    var isGiven = false
    /// Introduced by "domain" or `D:`: it says where something is allowed.
    var isDomain = false
    /// Statements that are thrown out in this step: `x = -2 \text{ is not a solution}`.
    var refused: [Claim] = []
    /// `claim` itself is thrown out, nothing else is said.
    var isRefusal = false
    /// "A length is positive" stands next to it.
    var isPositive = false
    /// "The larger root" stands next to it, so it is one of several and wanted alone.
    var isPicked = false
    /// "Two real roots" stands next to it, or on its own if `isCountOnly`.
    var count: RootCount?
    var isCountOnly = false
    /// Only the words "converges", "divergent" and the like
    var verdict: SeriesVerdict?
    /// Introduced by "case", "if" or "for": a part of the numbers is looked at.
    var isCase = false
    /// Introduced by "case" itself, with or without a number.
    var isNamedCase = false
    /// What the equation is called: `II` in `II:\ x-y = 1`, `g` in `g:\ y = 2x+1`.
    var name: String?
    /// Behind a label such as `b)`.
    var isLabelled = false
    /// There are words around it that may say anything: it can only be right, not wrong.
    var isNoted = false
    /// "Try" or "guess" stands in front: the value may be no solution.
    var isTried = false
    /// `x_{1}` for `x_{1}:\ \sqrt{4} = 2`, where its value is tried
    var tested: String?
    /// The words say what the expression stands for: `\text{Mia: }x+4`
    var isNamed = false
    /// "Differentiate" or "integrate" stands in front.
    var asked: Words.Calculus?
    /// Ends with an equals sign, so the next line goes on from it.
    var isOpen = false
    /// `L_{1}\cup L_{2}` in front of what comes out: `L = L_{1}\cup L_{2} = \{1, 3\}`.
    var joined: SetNames.Joined?
    /// The next operation is noted behind it, as in `6x = 4 \quad |:2`.
    var hasOperation = false
    /// 2 for `|\cdot 2`, and \frac{1}{2} for `|:2`
    var factor: Rational?
    /// The LaTeX of this step.
    var latex = ""
}

struct Line: Equatable, Sendable {
    var steps: [Step]
    /// Choices of reading that came up while parsing.
    var ambiguities: Reading = []
    /// The number of the equation, as in `(2)\ x-y = 1`.
    var number: Int?
    /// The matrices, if there is nothing else on the line.
    var tables: [Table] = []
    /// It has a number such as `2,5`.
    var hasDecimalComma = false
    /// There is a star, which may stand for a convolution between two functions.
    var hasStar = false
    /// `\frac{dy}{dx}` stands in front of a formula and was read as `\frac{d}{dx}`: how to write it.
    var rateNote: String?
    /// `nil` if the line has no units.
    var units: UnitUse?

    /// Whether another reading comes to the same.
    /// The same formulas, however they were written: `\frac12` and `\frac{1}{2}`.
    func repeats(_ other: Line) -> Bool {
        guard steps.count == other.steps.count else { return false }
        return zip(steps, other.steps).allSatisfy { a, b in
            let (p, q) = (a.claim.chains, b.claim.chains)
            return p.isEmpty ? a.claim == b.claim : p.count == q.count && zip(p, q).allSatisfy { $0.exprs == $1.exprs && $0.relations == $1.relations }
        }
    }

    func saysTheSame(as other: Line) -> Bool {
        var other = other
        other.ambiguities = ambiguities
        return self == other
    }
}
