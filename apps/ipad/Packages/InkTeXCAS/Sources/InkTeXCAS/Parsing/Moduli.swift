import Foundation

/// The `\pmod{7}` behind a congruence, also as `(mod 7)` or `\bmod 7`.
enum Moduli {
    /// `m`, `o`, `d` as letters or as a word. Nobody multiplies these three.
    static func joined(_ tokens: [String]) -> [String] {
        guard tokens.contains("m") || tokens.contains(where: { $0.first == "\"" }) else { return tokens }
        var result: [String] = [], i = 0
        while i < tokens.count {
            let isSpelled = tokens[i...].starts(with: ["m", "o", "d"]) && i + 3 < tokens.count && tokens[i + 3] != "e" && !["_", "{"].contains(result.last)
            if isSpelled || tokens[i] == "\"mod" || tokens[i] == "\"modulo" { result.append("\\bmod") } else { result.append(tokens[i]) }
            i += isSpelled ? 3 : 1
        }
        return result
    }

    /// Takes the modulus out of a line of congruences. `17\bmod 5` in a calculation stays where it is.
    static func taken(from tokens: [String]) throws -> (tokens: [String], modulus: [String]?) {
        var tokens = tokens, modulus: [String]?
        let isCongruence = tokens.contains("\\equiv")
        while let at = tokens.lastIndex(where: { $0 == "\\pmod" || $0 == "\\bmod" }) {
            let isBracketed = at > 0 && tokens[at - 1] == "("
            guard tokens[at] == "\\pmod" || isBracketed || isCongruence, at + 1 < tokens.count else { break }
            let start = isBracketed ? at - 1 : at
            var end = at + 1, inner: [String]
            if isBracketed || tokens[at + 1] == "{" || tokens[at + 1] == "(" {
                let open = isBracketed ? at - 1 : at + 1
                guard let close = close(tokens, open) else { throw ParseFailure.incomplete }
                inner = Array(tokens[(max(open, at) + 1)..<close])
                end = close + 1
            } else {
                // `\bmod 2\pi` goes on, `\pmod7` does not.
                end = tokens[at] == "\\pmod" ? at + 2 : tokens[(at + 1)...].firstIndex { Relation(rawValue: $0) != nil } ?? tokens.count
                inner = Array(tokens[(at + 1)..<end])
            }
            if inner.first == "{", inner.last == "}" { inner = Array(inner.dropFirst().dropLast()) }
            guard !inner.isEmpty, modulus == nil || modulus == inner else { throw ParseFailure.unsupported }
            modulus = inner
            tokens.removeSubrange(start..<end)
        }
        return (tokens, modulus)
    }

    /// `\bar{3}\cdot\bar{5} = \bar{1}` and `[3]^{-1} = [5]` are about remainders, whether or not a modulus is named.
    static func hasClasses(_ latex: String) -> Bool {
        for mark in ["\\bar{", "\\overline{"] {
            for part in latex.components(separatedBy: mark).enumerated().dropFirst() {
                let inner = part.element.prefix(while: \.isNumber), before = latex.components(separatedBy: mark)[part.offset - 1]
                if !inner.isEmpty, part.element.dropFirst(inner.count).first == "}", before.last.map({ $0.isNumber || $0 == "." || $0 == "," }) != true, !before.hasSuffix("{,}") { return true }
            }
        }
        // \int_{1}^{3}5\,dx = [5]_{1}^{3}
        guard latex.contains("["), !latex.contains("\\int"), let tokens = Lexer.tokens(latex) else { return false }
        return tokens.indices.dropLast(2).contains { i in
            tokens[i] == "[" && ExpressionParser.isNumber(tokens[i + 1]) && tokens[i + 2] == "]" && (i == 0 || tokens[i - 1] != "\\sqrt" && tokens[i - 1] != "}" && !ExpressionParser.isName(tokens[i - 1]) && !ExpressionParser.isNumber(tokens[i - 1]))
        }
    }

    private static func close(_ tokens: [String], _ open: Int) -> Int? {
        var depth = 0
        for i in open..<tokens.count {
            if ExpressionParser.opening.contains(tokens[i]) { depth += 1 }
            if ExpressionParser.closing.contains(tokens[i]) { depth -= 1 }
            if depth == 0 { return i }
        }
        return nil
    }
}

extension Claim {
    var moduli: [Expr] { chains.compactMap(\.modulus) }

    /// One modulus at the end counts for the whole line: `n\equiv 1 \Rightarrow n^{2}\equiv 1\pmod{3}`.
    func filled(with modulus: Expr) -> Claim {
        switch self {
        case .chain(var chain):
            guard chain.modulus == nil, chain.relations.contains(.equivalent) else { return self }
            chain.modulus = modulus
            return .chain(chain)
        case .any(let all): return .any(all.map { $0.filled(with: modulus) })
        case .all(let all): return .all(all.map { $0.filled(with: modulus) })
        default: return self
        }
    }
}
