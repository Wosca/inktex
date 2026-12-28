import Foundation

/// What an expression is worth: `\binom{4}{1}` is a number, or a column in schools where vectors are written like that.
enum ExpressionShape {
    case number, column
    case unknown
    /// A number added to a column, or the factorial of one.
    case senseless
}

extension Expr {
    /// - Parameter letters: What the letters stand for that nothing is known about.
    func shape(_ letters: [String: ExpressionShape] = [:]) -> ExpressionShape {
        func shapes(_ all: [Expr]) -> [ExpressionShape] { all.map { $0.shape(letters) } }
        switch self {
        case .number, .decimal, .constant, .plusMinus, .degrees, .log: return .number
        case .binomial(_, let k): return k.isCount ? .number : .senseless
        case .matrix(let rows): return rows.allSatisfy { $0.count == 1 } ? .column : .unknown
        case .variable(let name): return isVector ? .column : letters[name] ?? .unknown
        case .negative(let a): return a.shape(letters)
        case .sum(let all):
            let shapes = shapes(all)
            if shapes.contains(.senseless) || shapes.contains(.number) && shapes.contains(.column) { return .senseless }
            return shapes.contains(.column) ? .column : shapes.contains(.number) ? .number : .unknown
        case .product(let all):
            let shapes = shapes(all), columns = shapes.filter { $0 == .column }.count
            if shapes.contains(.senseless) { return .senseless }
            return shapes.contains(.unknown) || columns > 2 ? .unknown : columns == 1 ? .column : .number
        case .quotient(let a, let b):
            let below = b.shape(letters)
            return below == .column || below == .senseless ? .senseless : a.shape(letters)
        case .power(let a, _):
            let base = a.shape(letters)
            return base == .column ? .number : base
        case .function(.abs, _): return .number
        case .function(_, let a), .root(let a, _):
            let inner = a.shape(letters)
            return inner == .column || inner == .senseless ? .senseless : .number
        default: return .unknown
        }
    }

    /// Whether it can stand for $k$ in `\binom{n}{k}`. Above there may be any number: $\binom{-1/2}{k}$ belongs to a power series.
    private var isCount: Bool {
        switch self {
        case .negative, .decimal: return false
        case .quotient(let a, let b): return !(a.variables.isEmpty && b.variables.isEmpty)
        default: return true
        }
    }
}

extension Line {
    /// Whether a number is set equal to a column, here, with the expression above or with the value that a letter had above, whatever the letters stand for.
    func mixesShapes(after above: Expr?, _ values: [String: Expr]) -> Bool {
        steps.contains { $0.claim.chains.contains { chain in
            var exprs = chain.exprs
            if let above, chain.sides[0] == nil || chain.sides.count == 1 && above.variables == chain.variables { exprs.append(above) }
            // P = \binom{10}{3}\cdot 0.5^{10}, P = 0.117
            if let name = chain.solvedName, let value = values[name] { exprs.append(value) }
            let names = exprs.variables.sorted()
            guard names.count < 4 else { return false }
            return (0..<1 << names.count).allSatisfy { choice in
                let letters = Dictionary(uniqueKeysWithValues: names.enumerated().map { ($1, choice >> $0 & 1 == 1 ? ExpressionShape.column : .number) })
                let shapes = exprs.map { $0.shape(letters) }
                return shapes.contains(.senseless) || shapes.contains(.number) && shapes.contains(.column)
            }
        } }
    }

    var hasColumn: Bool { steps.contains { $0.claim.exprs.contains { $0.shape() == .column } } }
}

extension Notation {
    /// Whether `\binom` stands for columns on this line: there are vectors, or entries that "n choose k" does not have.
    static func hasColumns(_ tokens: [String]) -> Bool {
        guard tokens.contains("\\binom") else { return false }
        if hasArrow(tokens) { return true }
        return entries(tokens).contains { entries in
            if entries.allSatisfy({ $0.count == 1 && ["x", "y", "z"].contains($0.first!) }) { return true }
            // \binom{-1/2}{n} is a generalised one.
            guard !entries.contains(where: { $0.contains(where: ExpressionParser.isName) }) else { return false }
            if let below = entries[1].first, below == "-" || below == "\\frac" || below.contains(".") { return true }
            return isZero(entries)
        }
    }

    /// `\binom{1}{2}+\binom{3}{4} = \binom{4}{6}` would say that $0+0=0$.
    static func hasOnlyColumns(_ tokens: [String]) -> Bool {
        let all = entries(tokens)
        if hasArrow(tokens), !all.isEmpty, !all.joined().joined().contains(where: ExpressionParser.isName) { return true }
        return all.count > 1 && all.allSatisfy(isZero)
    }

    private static func hasArrow(_ tokens: [String]) -> Bool { tokens.contains { $0.hasPrefix("\\vec{") || $0.hasPrefix("\\overrightarrow{") || $0.hasPrefix("\\begin{pmatrix}") } }

    /// `\binom{1}{2}`: nobody chooses two out of one.
    private static func isZero(_ entries: [ArraySlice<String>]) -> Bool {
        guard let n = value(entries[0]), let k = value(entries[1]) else { return false }
        return n < k
    }

    /// 3 for `3` and `5-2`
    private static func value(_ tokens: ArraySlice<String>) -> Int? {
        var sum = 0, sign = 1, isNumber = false
        for token in tokens {
            if let n = Int(small: token), !isNumber { (sum, isNumber) = (sum + sign * n, true) } else if token == "+" || token == "-" { (sign, isNumber) = (token == "+" ? 1 : -1, false) } else { return nil }
        }
        return isNumber ? sum : nil
    }

    /// What stands above and below in every `\binom`
    private static func entries(_ tokens: [String]) -> [[ArraySlice<String>]] {
        tokens.indices.compactMap { i in
            guard tokens[i] == "\\binom" else { return nil }
            var at = i + 1, entries: [ArraySlice<String>] = []
            while entries.count < 2, at < tokens.count {
                guard tokens[at] == "{" else { entries.append(tokens[at...at]); at += 1; continue }
                guard let end = tokens[at...].firstIndex(of: "}"), end > at + 1 else { return nil }
                entries.append(tokens[(at + 1)..<end])
                at = end + 1
            }
            return entries.count == 2 ? entries : nil
        }
    }
}
