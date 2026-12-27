import Foundation

/// Formulas in words, for VoiceOver.
public enum SpokenMath {
    /// `\frac{1}{2}+x^{2}` is "1 over 2 plus x squared".
    public static func words(_ latex: String) -> String {
        var reader = Reader(tokens: tokens(latex))
        var words: [String] = []
        while reader.i < reader.tokens.count {
            words += reader.sequence()
            // A bracket that closes nothing
            reader.i += 1
        }
        return joined(words)
    }

    /// A sentence with formulas between dollar signs.
    public static func sentence(_ text: String) -> String {
        text.replacingOccurrences(of: "$$", with: "$").components(separatedBy: "$").enumerated().map { $0.offset % 2 == 1 ? words($0.element) : $0.element }.joined()
    }

    private static func joined(_ words: [String]) -> String {
        words.filter { !$0.isEmpty }.joined(separator: " ").replacingOccurrences(of: " ,", with: ",").replacingOccurrences(of: ",,", with: ",")
    }

    /// Commands with their backslash, numbers in one piece, and single characters.
    private static func tokens(_ latex: String) -> [String] {
        let text = Array(latex.replacingOccurrences(of: "{,}", with: ","))
        var result: [String] = [], i = 0
        while i < text.count {
            var end = i + 1
            if text[i] == "\\", end < text.count {
                while end < text.count, text[end].isLetter { end += 1 }
                if end == i + 1 { end += 1 }
            } else if text[i].isNumber {
                while end < text.count, text[end].isNumber || ".,".contains(text[end]) && end + 1 < text.count && text[end + 1].isNumber { end += 1 }
            }
            let token = String(text[i..<end])
            i = end
            // The words of \text{...} stay as they are.
            if textual.contains(token), i < text.count, text[i] == "{" {
                // \mathrm{kJ\,mol^{-1}} has braces inside.
                var close = i, depth = 0
                while close < text.count { depth += text[close] == "{" ? 1 : text[close] == "}" ? -1 : 0; if depth == 0 { break } else { close += 1 } }
                let words = String(text[min(i + 1, close)..<close]).replacingOccurrences(of: "\\,", with: " ").replacingOccurrences(of: "^", with: " to the power of ")
                result.append("\"" + words.filter { !"\\${}".contains($0) }.trimmingCharacters(in: .whitespaces))
                i = close + 1
            } else if !token.allSatisfy(\.isWhitespace) {
                result.append(token)
            }
        }
        return result
    }

    private static let textual: Set<String> = ["\\text", "\\mathrm", "\\operatorname", "\\textbf", "\\mbox", "\\begin", "\\end"]
    private static let silent: Set<String> = ["\\left", "\\right", "\\,", "\\;", "\\:", "\\!", "\\ ", "\\quad", "\\qquad", "~", "\\displaystyle", "\\limits", "\\big", "\\Big", "\\mathbb", "\\mathbf", "\\mathcal"]
    private static let accents = ["\\vec": "vector", "\\overrightarrow": "vector"], accentsBehind = ["\\overline": "bar", "\\bar": "bar", "\\hat": "hat", "\\tilde": "tilde", "\\dot": "dot", "\\ddot": "double dot"]
    private static let areas = ["pmatrix": "matrix", "bmatrix": "matrix", "matrix": "matrix", "vmatrix": "determinant", "cases": "system", "aligned": "lines", "array": "table"]
    private static let names = [
        "+": "plus", "-": "minus", "=": "equals", "<": "is less than", ">": "is greater than", "/": "divided by", ":": "divided by", "*": "times", "!": "factorial", "%": "per cent", "\\%": "per cent", "\\$": "dollars",
        "(": "open bracket", ")": "close bracket", "[": "open square bracket", "]": "close square bracket", "\\{": "open brace", "\\}": "close brace", "|": "bar", "'": "prime", "&": ",", "\\\\": ", next row,",
        "\\cdot": "times", "\\times": "times", "\\div": "divided by", "\\pm": "plus or minus", "\\mp": "minus or plus", "\\ast": "star", "\\circ": "circle", "\\degree": "degrees", "\\prime": "prime",
        "\\neq": "is not equal to", "\\ne": "is not equal to", "\\approx": "is about", "\\equiv": "is equivalent to", "\\sim": "is similar to", "\\leq": "is at most", "\\le": "is at most", "\\geq": "is at least", "\\ge": "is at least",
        "\\in": "in", "\\notin": "not in", "\\cup": "union", "\\cap": "intersected with", "\\setminus": "without", "\\subset": "is a subset of", "\\subseteq": "is a subset of", "\\emptyset": "the empty set", "\\varnothing": "the empty set", "\\mid": "given",
        "\\lor": "or", "\\vee": "or", "\\land": "and", "\\wedge": "and", "\\Rightarrow": "so", "\\implies": "so", "\\Leftrightarrow": "is equivalent to", "\\iff": "is equivalent to", "\\to": "goes to", "\\rightarrow": "goes to", "\\therefore": "therefore",
        "\\infty": "infinity", "\\partial": "partial d", "\\nabla": "nabla", "\\ldots": "and so on", "\\cdots": "and so on", "\\dots": "and so on", "\\bmod": "modulo", "\\pmod": "modulo", "\\varphi": "phi", "\\varepsilon": "epsilon", "\\perp": "is perpendicular to", "\\parallel": "is parallel to",
        "\\sin": "sine", "\\cos": "cosine", "\\tan": "tangent", "\\cot": "cotangent", "\\sec": "secant", "\\csc": "cosecant", "\\arcsin": "arc sine", "\\arccos": "arc cosine", "\\arctan": "arc tangent", "\\sinh": "hyperbolic sine", "\\cosh": "hyperbolic cosine", "\\tanh": "hyperbolic tangent",
        "\\ln": "natural log of", "\\lg": "log of", "\\exp": "e to the", "\\det": "determinant of", "\\lfloor": "floor of", "\\rfloor": "end of floor", "\\lceil": "ceiling of", "\\rceil": "end of ceiling",
    ]
    private static let large = ["\\int": "integral", "\\iint": "double integral", "\\oint": "closed integral", "\\sum": "sum", "\\prod": "product"]

    private struct Reader {
        let tokens: [String]
        var i = 0
        /// Nobody listens to deeper formulas.
        var depth = 0

        private var next: String? { i < tokens.count ? tokens[i] : nil }

        private mutating func take(_ token: String) -> Bool {
            guard next == token else { return false }
            i += 1
            return true
        }

        /// Everything up to the brace that closes this part.
        mutating func sequence(until end: String = "}") -> [String] {
            var words: [String] = []
            while let token = next, token != end, token != "}" { words += item() }
            return words
        }

        /// The braces behind a command, or the one sign there.
        private mutating func argument() -> [String] {
            guard take("{") else { return next == nil || next == "}" ? [] : item() }
            guard depth < 40 else { return [] }
            depth += 1
            defer { depth -= 1 }
            let words = sequence()
            _ = take("}")
            return words
        }

        /// The parts below and above a sign, in any order.
        private mutating func bounds() -> (low: [String], high: [String]) {
            var low: [String] = [], high: [String] = []
            while next == "_" || next == "^" || next == "\\limits" {
                if take("_") { low = argument() } else if take("^") { high = argument() } else { i += 1 }
            }
            return (low, high)
        }

        private mutating func item() -> [String] {
            guard let token = next else { return [] }
            i += 1
            if token.hasPrefix("\"") { return [SpokenMath.areas[String(token.dropFirst())] ?? String(token.dropFirst())] }
            if SpokenMath.silent.contains(token) { return [] }
            if let name = SpokenMath.large[token] {
                let (low, high) = bounds()
                var words = [name]
                if !low.isEmpty { words += [high.isEmpty ? "over" : "from"] + low }
                if !high.isEmpty { words += ["to"] + high }
                return words + ["of"]
            }
            switch token {
            case "{":
                i -= 1
                return argument()
            case "\\frac", "\\dfrac", "\\tfrac":
                let top = argument(), bottom = argument()
                let words = top + ["over"] + bottom
                return top.count < 2 && bottom.count < 2 ? words : ["the fraction"] + words + [", end of fraction,"]
            case "\\sqrt":
                var name = ["square root of"]
                if take("[") {
                    let degree = sequence(until: "]")
                    _ = take("]")
                    name = degree == ["3"] ? ["cube root of"] : ["root"] + degree + ["of"]
                }
                let inner = argument()
                return name + inner + (inner.count < 2 ? [] : [", end of root,"])
            case "\\binom":
                let top = argument()
                return top + ["choose"] + argument()
            case "\\lim":
                return ["limit as"] + bounds().low + ["of"]
            case "\\log":
                let (base, exponent) = bounds()
                var words = ["log"] + power(exponent)
                if !base.isEmpty { words += ["to base"] + base }
                return words + ["of"]
            case "^": return power(argument())
            case "_":
                let index = argument()
                return index.count == 1 && index[0].allSatisfy(\.isNumber) ? index : ["sub"] + index
            case let accent where SpokenMath.accents[accent] != nil: return [SpokenMath.accents[accent]!] + argument()
            case let accent where SpokenMath.accentsBehind[accent] != nil: return argument() + [SpokenMath.accentsBehind[accent]!]
            default: return [SpokenMath.names[token] ?? (token.hasPrefix("\\") ? String(token.dropFirst()) : token)]
            }
        }

        private func power(_ words: [String]) -> [String] {
            switch words {
            case []: return []
            case ["2"]: return ["squared"]
            case ["3"]: return ["cubed"]
            case ["circle"], ["degrees"]: return ["degrees"]
            case let marks where marks.allSatisfy({ $0 == "prime" }): return marks
            default: return ["to the power of"] + words + (words.count < 3 ? [] : [", end of power,"])
            }
        }
    }
}
