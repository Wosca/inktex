import Foundation

/// What names stand for on this page.
struct Scope: Equatable {
    struct Function: Equatable {
        var parameters: [String]
        var body: Expr
        var parameter: String { parameters[0] }
    }

    /// `f(x) = x^{2}`
    var functions: [String: Function] = [:]
    /// `y = x^{2}`, `u = 2x`, `A = \begin{pmatrix}...`
    var values: [String: Expr] = [:]
    /// Letters written as functions without a formula, such as `y` in `y' = 2y`.
    var unknownFunctions: Set<String> = []

    var context: NameContext { NameContext(functions: functions.mapValues(\.parameter)) }

    /// Puts in what is known: values of functions, derivatives, matrices.
    func resolve(_ e: Expr) -> Expr {
        guard !functions.isEmpty || !values.isEmpty else { return e }
        return resolve(e, 0)
    }

    private func resolve(_ e: Expr, _ depth: Int) -> Expr {
        guard depth < 8 else { return e }
        return e.map { node in
            switch node {
            case .apply(let name, 0, let arguments) where arguments.count > 1:
                if let f = functions[name], f.parameters.count == arguments.count { return resolve(f.body, depth + 1).replacing(Dictionary(zip(f.parameters, arguments), uniquingKeysWith: { a, _ in a })).settled }
                return partial(name).map { f in f.0.replacing(Dictionary(zip(f.1, arguments), uniquingKeysWith: { a, _ in a })) } ?? node
            case .apply(let name, let primes, let arguments) where arguments.count == 1:
                if let f = functions[name], f.parameters.count > 1 {
                    // \frac{\partial f}{\partial x}
                    guard primes > 0, let x = arguments[0].name, f.parameters.contains(x) else { return node }
                    return Self.derivative(resolve(f.body, depth + 1), x, primes, at: arguments[0]) ?? node
                }
                if let f = functions[name] {
                    // H(f) with s = j2\pi f is another function than H(s).
                    if primes == 0, let y = arguments[0].name, y != f.parameter, values[f.parameter]?.depends(on: y) == true { return node }
                    let body = resolve(f.body, depth + 1), x = f.parameter
                    if primes == 0 { return body.replacing(x, with: arguments[0]).settled }
                    return Self.derivative(body, x, primes, at: arguments[0]) ?? node
                }
                // y(0) for y = Ae^{2x}
                if primes == 0, let value = values[name], !value.depends(on: name), arguments[0].name != name, let x = Self.parameter(of: value) { return value.replacing(x, with: arguments[0]).settled }
                if primes > 0, let value = values[name], case .variable(let x) = arguments[0], value.depends(on: x), !value.depends(on: name) { return Self.derivative(value, x, primes, at: arguments[0]) ?? node }
                return node
            case .derivative(let a, let x, let order):
                // \frac{d}{dx}(y)
                if case .variable(let name) = a, let f = functions[name], f.parameters.contains(x) { return .derivative(resolve(f.body, depth + 1), by: x, order: order) }
                let known = a.variables.filter { $0 != x && values[$0]?.depends(on: x) == true }
                return known.isEmpty ? node : .derivative(a.replacing(values.filter { known.contains($0.key) }), by: x, order: order)
            case .variable(let name):
                if let value = values[name], value.hasMatrix { return value }
                // y = 3 after y(x) = 2x+1
                if values[name] == nil, let f = functions[name], f.parameters.count == 1, !f.body.hasMatrix, !f.body.contains(where: { $0 == .variable(name) }) { return resolve(f.body, depth + 1) }
                return partial(name)?.0 ?? node
            default: return node
            }
        }
    }

    /// `f_{x}` and `f_{xy}` for a known function of several variables.
    private func partial(_ name: String) -> (Expr, [String])? {
        guard let at = name.range(of: "_{"), name.hasSuffix("}"), let f = functions[String(name[..<at.lowerBound])], f.parameters.count > 1 else { return nil }
        let letters = name[at.upperBound...].dropLast().map(String.init)
        guard !letters.isEmpty, letters.count < 5, letters.allSatisfy(f.parameters.contains) else { return nil }
        let last = letters.last!, inner = letters.dropLast().reduce(resolve(f.body)) { $0.differentiated(by: $1) }
        return inner.isUndefined ? nil : (.derivative(inner, by: last, order: 1), f.parameters)
    }

    /// The letter that a value depends on, if that is plain.
    private static func parameter(of value: Expr) -> String? {
        let names = value.variables
        return names.count == 1 ? names.first : ["x", "t", "\\theta"].first(where: names.contains)
    }

    /// Kept as a derivative, so that slips in working it out can still be named.
    private static func derivative(_ body: Expr, _ x: String, _ order: Int, at place: Expr) -> Expr? {
        let plain = (0..<order).reduce(body) { result, _ in result.differentiated(by: x) }
        guard !plain.isUndefined, plain.size(limit: 400) < 400 else { return nil }
        let result = Expr.derivative(body, by: x, order: order)
        return place == .variable(x) ? result : .evaluated(result, by: x, from: nil, to: place)
    }

    func resolve(_ claim: Claim) -> Claim { functions.isEmpty && values.isEmpty ? claim : claim.map(resolve) }
}
