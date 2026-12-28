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
    /// `a_{n} = 3n+2` by its letter
    var sequences: [String: NumberSequence] = [:]
    /// The number of the last equation that has one.
    var number = 0
    /// What the equations of the page are called.
    var equations: Set<String> = []
    /// Functions whose formula could not be read, such as `p(t) = \text{sinc}(t/T)`, with the letter of their variable.
    var unknownFunctions: [String: String] = [:]
    /// Letters that are numbers on this page although they often mean something else: `h` in `h^{2}+2hx`, `e` in `3e = 12`.
    var letters: Set<String> = []
    /// `y`, and `u` with `u = \frac{y}{x}`, in a differential equation: they change with x, whatever stands for them.
    var moving: Set<String> = []
    /// `e^{x}` or a logarithm stands on the page.
    var hasEuler = false
    /// `x+iy` stands on the page.
    var hasImaginary = false
    /// `C`, or `C_{1}` with an index, is a letter of the page.
    var hasConstants = false

    var context: NameContext {
        var several = functions.filter { $0.value.parameters.count > 1 }.mapValues(\.parameters)
        for (name, value) in values where several[name] == nil && !value.hasMatrix {
            let letters = value.variables
            if letters.count > 1, letters.isSubset(of: Self.places) { several[name] = letters.sorted() }
        }
        var context = NameContext(functions: unknownFunctions.merging(functions.mapValues(\.parameter)) { $1 }, variables: letters, several: several, hasEuler: hasEuler, number: number)
        context.equations = equations
        context.hasConstants = hasConstants
        context.hasImaginary = hasImaginary || values.contains { ($0.key.first == "z" || $0.key.first == "w") && $0.value.isComplex }
        context.matrices = Set(values.filter(\.value.hasMatrix).keys)
        context.columns = Set(values.filter { if case .matrix(let rows) = $0.value { return rows.count == 3 && rows[0].count == 1 } else { return false } }.keys)
        return context
    }
    /// Whether a letter stands for a matrix or vector with entries.
    var hasMatrices: Bool { values.values.contains(where: \.hasMatrix) }

    /// The letters of points in space, for which `z = x^{2}y` is a function.
    static let places: Set<String> = ["x", "y", "z", "t", "u", "v", "w", "r", "s"]

    /// Notes what the letters of a line are used for.
    mutating func note(_ line: Line, _ latex: String) {
        if !hasEuler, latex.contains("e^") && !line.steps.flatMap(\.claim.exprs).variables.contains("e") || latex.contains("\\ln") || latex.contains("\\exp") || latex.contains("\\lim") { hasEuler = true }
        if !hasImaginary, latex.contains("i"), let tokens = Lexer.tokens(latex), ExpressionParser.hasPairWithImaginary(tokens) { hasImaginary = true }
        let exprs = line.steps.flatMap(\.claim.exprs), names = exprs.variables
        if !hasConstants, names.contains(where: { $0 == "C" || $0.hasPrefix("C_") }) { hasConstants = true }
        // L\frac{di}{dt}+Ri = 0 is about a current.
        if latex.contains("i"), names.contains("di") || exprs.contains(where: { $0.contains { if case .apply("i", _, _) = $0 { return true } else { return false } } }) { letters.insert("i") }
        for name in names where name == "e" || name == "i" && (names.count == 1 || latex.contains("1+i")) || ExpressionParser.defaultFunctions.contains(name) { letters.insert(name) }
    }

    /// Notes the function that a line defines although nobody can read its formula.
    mutating func note(unread latex: String) {
        guard let tokens = Lexer.tokens(latex), tokens.count > 5, tokens[1] == "(", tokens[3] == ")", tokens[4] == "=", ExpressionParser.isName(tokens[0]), ExpressionParser.isName(tokens[2]), tokens[0] != tokens[2] else { return }
        unknownFunctions[tokens[0]] = tokens[2]
    }

    /// Puts in what is known: values of functions, derivatives, matrices.
    func resolve(_ e: Expr) -> Expr {
        guard !functions.isEmpty || !values.isEmpty || !sequences.isEmpty else { return e }
        return resolve(e, [])
    }

    /// - Parameter path: The functions whose formulas are being put in. With `F = u_{tt}-u_{xx}` and `u = \int F(s,t)ds` that would never end.
    private func resolve(_ e: Expr, _ path: [String]) -> Expr {
        guard path.count < 8 else { return e }
        func function(_ name: String) -> Function? { path.contains(name) ? nil : functions[name] }
        return e.map { node in
            switch node {
            case .apply(let name, 0, let arguments) where arguments.count > 1:
                if let f = function(name), f.parameters.count == arguments.count { return resolve(f.body, path + [name]).replacing(Dictionary(zip(f.parameters, arguments), uniquingKeysWith: { a, _ in a })).settled }
                guard let (slope, letters) = partial(name, path), letters.count == arguments.count else { return node }
                // f_{x}(1,2): first the derivative, then the point.
                guard letters.map(Expr.variable) != arguments, case .derivative(let inner, let x, _) = slope else { return slope }
                return inner.differentiated(by: x).replacing(Dictionary(zip(letters, arguments), uniquingKeysWith: { a, _ in a }))
            case .apply(let name, 0, let arguments) where !sequences.isEmpty && name.hasSuffix("_") && arguments.count == 1:
                return formula(of: "\(name){\(arguments[0].latex)}") ?? node
            case .apply(let name, let primes, let arguments) where arguments.count == 1:
                if let f = function(name), f.parameters.count > 1 {
                    // \frac{\partial f}{\partial x}
                    guard primes > 0, let x = arguments[0].name, f.parameters.contains(x) else { return node }
                    return Self.derivative(resolve(f.body, path + [name]), x, primes, at: arguments[0]) ?? node
                }
                if let f = function(name) {
                    // H(f) with s = j2\pi f is another function than H(s).
                    if primes == 0, let y = arguments[0].name, y != f.parameter, values[f.parameter]?.depends(on: y) == true { return node }
                    let body = resolve(f.body, path + [name]), x = f.parameter
                    if primes == 0 { return body.replacing(x, with: arguments[0]).settled }
                    return Self.derivative(body, x, primes, at: arguments[0]) ?? node
                }
                // y(0) for y = Ae^{2x}, but O(1-p) for O = \frac{p}{1-p} is a product
                if primes == 0, let value = values[name], !value.depends(on: name), arguments[0].name != name, let x = Self.parameter(of: value), name == "y" || arguments[0] == .variable(x) || !arguments[0].depends(on: x) { return value.replacing(x, with: arguments[0]).settled }
                if primes > 0, let value = values[name], case .variable(let x) = arguments[0], value.depends(on: x), !value.depends(on: name), value.variables.isDisjoint(with: moving) { return Self.derivative(value, x, primes, at: arguments[0]) ?? node }
                return node
            case .derivative(let a, let x, let order):
                // \frac{d}{dx}(y)
                if case .variable(let name) = a, let f = function(name), f.parameters.contains(x) { return .derivative(resolve(f.body, path + [name]), by: x, order: order) }
                let known = a.variables.filter { $0 != x && values[$0]?.depends(on: x) == true }
                return known.isEmpty ? node : .derivative(a.replacing(values.filter { known.contains($0.key) }), by: x, order: order)
            case .limit(let a, let x, let to, let side):
                // \lim_{n\to\infty}a_{n} after a_{n} = \frac{n+1}{n}
                let known = a.variables.filter { $0 != x && values[$0]?.depends(on: x) == true }
                return known.isEmpty ? node : .limit(a.replacing(values.filter { known.contains($0.key) }), by: x, to: to, side: side)
            case .variable(let name):
                if let value = formula(of: name) { return value }
                if let value = values[name], value.hasMatrix { return value }
                // y = 3 after y(x) = 2x+1
                if values[name] == nil, let f = function(name), f.parameters.count == 1, !f.body.hasMatrix, !f.body.contains(where: { $0 == .variable(name) }) { return resolve(f.body, path + [name]) }
                if values[name] == nil, name.hasPrefix("\\"), let arrow = arrow(name) { return arrow }
                return partial(name, path)?.0 ?? node
            default: return node
            }
        }
    }

    /// `f_{x}` and `f_{xy}` for a known function of several variables.
    private func partial(_ name: String, _ path: [String]) -> (Expr, [String])? {
        guard let at = name.range(of: "_{"), name.hasSuffix("}"), !path.contains(String(name[..<at.lowerBound])), let f = functions[String(name[..<at.lowerBound])], f.parameters.count > 1 else { return nil }
        let letters = name[at.upperBound...].dropLast().map(String.init)
        guard !letters.isEmpty, letters.count < 5, letters.allSatisfy(f.parameters.contains) else { return nil }
        let last = letters.last!, inner = letters.dropLast().reduce(resolve(f.body, path + [String(name[..<at.lowerBound])])) { $0.differentiated(by: $1) }
        return inner.isUndefined || inner.differentiated(by: last).isUndefined ? nil : (.derivative(inner, by: last, order: 1), f.parameters)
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
