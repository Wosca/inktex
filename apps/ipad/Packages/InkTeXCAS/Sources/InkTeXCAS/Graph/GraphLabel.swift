import Foundation
#if canImport(CoreGraphics)
import CoreGraphics
#endif

/// What a piece of writing next to a graph says about it.
enum GraphLabel {
    case function(GraphFunction)
    /// A circle by its centre and radius; `isSquareForm` if it was written as `(x-a)^2+(y-b)^2=r^2`.
    case circle(x: Double, y: Double, radius: Double)
    /// `(2, 3)` or `A(2, 3)`
    case point(Expr, Expr)
    case number(Double)
    /// `x = 2` and `y = 1`
    case upright(Expr), level(Expr)
    /// `m = 2`
    case slope(Expr)
    /// The name of an axis.
    case name(String)

    init?(_ latex: String) {
        guard let tokens = Lexer.tokens(latex), tokens.count < 80 else { return nil }
        if tokens.count == 1, ExpressionParser.isName(tokens[0]) {
            self = .name(tokens[0])
            return
        }
        if let (x, y) = Self.point(tokens) {
            self = .point(x, y)
            return
        }
        guard let line = try? LineParser.parse(tokens, context: .init(), reading: []), line.steps.count == 1, let step = line.steps.first,
              let chain = step.claim.chain, !step.isDerived, !step.isLoose, chain.modulus == nil, let left = chain.left else { return nil }
        guard chain.sides.count == 2, let right = chain.right else {
            guard chain.sides.count == 1, let value = left.expr.plainValue else { return nil }
            self = .number(value)
            return
        }
        let relation = chain.relations[0]
        guard relation == .equal || relation.isInequality else { return nil }
        if relation == .equal, right.expr.plainValue != nil {
            switch left.expr {
            case .variable("x"): self = .upright(right.expr); return
            case .variable("y"): self = .level(right.expr); return
            case .variable("m"): self = .slope(right.expr); return
            default: break
            }
        }
        let names = right.expr.variables
        guard names.count <= 1, !right.expr.contains(where: { if case .apply = $0 { return true } else { return $0 == .plusMinus } }) else {
            guard names.union(left.expr.variables) == ["x", "y"], let known = Self.implicit(left.expr - right.expr) else { return nil }
            self = known
            return
        }
        switch left.expr {
        case .variable(let name) where names != [name]:
            guard let variable = names.first ?? (name == "y" ? "x" : nil), variable == "x" && name == "y" || variable == "t" else { return nil }
            self = .function(GraphFunction(right.expr, variable: variable, left: left.latex + relation.rawValue))
        case .apply(_, 0, let arguments):
            guard arguments.count == 1, case .variable(let variable) = arguments[0], names.isSubset(of: [variable]) else { return nil }
            self = .function(GraphFunction(right.expr, variable: variable, left: left.latex + relation.rawValue))
        default:
            guard left.expr.variables.union(names) == ["x", "y"], let known = Self.implicit(left.expr - right.expr) else { return nil }
            self = known
        }
    }

    /// `2x + 3y = 6` solved for y, or a circle.
    private static func implicit(_ residual: Expr) -> GraphLabel? {
        let algebra = Algebra()
        guard let form = algebra.form(residual) else { return nil }
        let parts = form.top.coefficients(in: algebra.atom(.variable("y")))
        if parts.count == 2, let quotient = try? Fraction(-parts[0], parts[1]) { return .function(GraphFunction(algebra.expr(quotient))) }
        guard parts.count == 3, let square = parts[2].constant, let linear = parts[1].constant, let scale = square.inverse else { return nil }
        let rest = parts[0].coefficients(in: algebra.atom(.variable("x"))).map(\.constant)
        guard rest.count == 3, let c = rest[0], let b = rest[1], rest[2] == square else { return nil }
        let half = scale * Rational(1, 2)!
        let x = (-b * half).double, y = (-linear * half).double, size = x * x + y * y - (c * scale).double
        return size > 0 ? .circle(x: x, y: y, radius: size.squareRoot()) : nil
    }

    private static func point(_ tokens: [String]) -> (Expr, Expr)? {
        guard tokens.last == ")", let open = tokens.firstIndex(of: "("), open <= 2, open == 0 || ExpressionParser.isName(tokens[0]), open < 2 || tokens[1] == "=" else { return nil }
        let inside = Array(tokens[(open + 1)..<(tokens.count - 1)])
        let parts = LineParser.split(inside, at: [",", ";", "|"]).map(\.tokens)
        guard parts.count == 2 else { return nil }
        let values = parts.compactMap { tokens -> Expr? in
            var seen: Reading = []
            guard let value = try? ExpressionParser.parse(tokens, seen: &seen), value.plainValue != nil else { return nil }
            return value
        }
        return values.count == 2 ? (values[0], values[1]) : nil
    }
}

extension Expr {
    /// The value of an expression without letters.
    var plainValue: Double? {
        guard variables.isEmpty, !contains(where: { $0 == .plusMinus || $0 == .infinity }) else { return nil }
        var env = Env()
        let value = lanes(&env).v[0]
        return value.isFinite ? value : nil
    }
}
