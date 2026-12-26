import Foundation

/// Cuts LaTeX into tokens and leaves out everything that only changes how it looks.
///
/// A token is a number, one letter, one symbol, a command with its backslash, an environment such as `\begin{cases}`,
/// a decorated letter such as `\vec{v}`, or words, which start with a quotation mark: `"no solution`.
enum Lexer {
    private static let ignored: Set<String> = [
        "\\left", "\\right", "\\displaystyle", "\\textstyle", "\\scriptstyle", "\\scriptscriptstyle", "\\,", "\\;", "\\:", "\\!", "\\ ", "\\>",
        "\\enspace", "\\thinspace", "~", "$", "\\$", "\\limits", "\\nolimits", "\\displaylimits", "\\big", "\\Big", "\\bigg", "\\Bigg", "\\bigl", "\\bigr",
        "\\Bigl", "\\Bigr", "\\biggl", "\\biggr", "\\Biggl", "\\Biggr", "\\bigm", "\\Bigm", "\\hline", "\\checkmark", "\\surd", "\\blacksquare", "\\qed", "\\middle",
        "\\nonumber", "\\notag", "\\relax", "\\par", "\\/", "\\bullet", "\\Box", "\\allowbreak", "\\large", "\\Large", "\\small", "\\normalsize", "\\rm", "\\it", "\\bf",
    ]
    private static let renamed = [
        "\\lbrace": "\\{", "\\rbrace": "\\}", "\\vert": "|", "\\lvert": "|", "\\rvert": "|", "\\mid": "|", "\\Vert": "\\|", "\\lVert": "\\|", "\\rVert": "\\|",
        "\\ne": "\\neq", "\\not=": "\\neq", "\\le": "\\leq", "\\ge": "\\geq", "\\leqslant": "\\leq", "\\geqslant": "\\geq", "\\leqq": "\\leq", "\\geqq": "\\geq",
        "\\lt": "<", "\\gt": ">", "\\dfrac": "\\frac", "\\tfrac": "\\frac", "\\cfrac": "\\frac", "\\dbinom": "\\binom", "\\tbinom": "\\binom",
        "\\ast": "\\cdot", "\\star": "\\cdot", "*": "\\cdot", "\\cdotp": "\\cdot", "'": "\\prime", "\\simeq": "\\approx", "\\doteq": "\\approx", "\\cong": "\\approx",
        "\\lor": "\\vee", "\\land": "\\wedge", "\\bigvee": "\\vee", "\\bigwedge": "\\wedge", "\\to": "\\rightarrow", "\\longrightarrow": "\\rightarrow",
        "\\implies": "\\Rightarrow", "\\Longrightarrow": "\\Rightarrow", "\\iff": "\\Leftrightarrow", "\\Longleftrightarrow": "\\Leftrightarrow",
        "\\dots": "\\ldots", "\\cdots": "\\ldots", "\\hdots": "\\ldots", "\\dotsc": "\\ldots", "\\dotsb": "\\ldots", "\\degree": "\\degree", "\\varnothing": "\\emptyset",
        "\\epsilon": "\\epsilon", "\\varepsilon": "\\epsilon", "\\vartheta": "\\theta", "\\varphi": "\\phi", "\\varrho": "\\rho", "\\varsigma": "\\sigma", "\\varpi": "\\pi",
        "\\mod": "\\bmod", "\\triangleq": "=", "\\coloneqq": "=", "\\arcsinh": "\\arsinh", "\\arccosh": "\\arcosh", "\\arctanh": "\\artanh", "\\textdegree": "\\degree",
        "\\qquad": "\\quad", "\\lg": "\\log", "\\slash": "/", "\\colon": ":", "\\ddx": "\\ddx", "\\cup": "\\cup", "\\bigcup": "\\cup", "\\bigcap": "\\cap",
    ]
    private static let unicode: [Character: String] = [
        "−": "-", "–": "-", "—": "-", "×": "\\times ", "÷": "\\div ", "·": "\\cdot ", "⋅": "\\cdot ", "∙": "\\cdot ", "±": "\\pm ", "∓": "\\mp ", "≤": "\\leq ", "≥": "\\geq ",
        "≠": "\\neq ", "≈": "\\approx ", "≡": "\\equiv ", "→": "\\rightarrow ", "⇒": "\\Rightarrow ", "⇔": "\\Leftrightarrow ", "∞": "\\infty ", "π": "\\pi ", "θ": "\\theta ",
        "α": "\\alpha ", "β": "\\beta ", "γ": "\\gamma ", "δ": "\\delta ", "Δ": "\\Delta ", "λ": "\\lambda ", "μ": "\\mu ", "σ": "\\sigma ", "φ": "\\phi ", "ω": "\\omega ",
        "√": "\\sqrt", "∫": "\\int ", "∑": "\\sum ", "∏": "\\prod ", "∂": "\\partial ", "∈": "\\in ", "∉": "\\notin ", "∅": "\\emptyset ", "∪": "\\cup ", "∩": "\\cap ",
        "°": "\\degree ", "′": "'", "″": "''", "²": "^{2}", "³": "^{3}", "½": "\\frac{1}{2}", "∴": "\\therefore ", "∵": "\\because ", "…": "\\ldots ", "∨": "\\vee ", "∧": "\\wedge ",
        "’": "'", "ℝ": "\\mathbb{R}", "ℤ": "\\mathbb{Z}", "ℕ": "\\mathbb{N}",
    ]
    /// Wrappers whose content is read as if they were not there.
    private static let transparent: Set<String> = ["\\boxed", "\\underline", "\\fbox", "\\cancel", "\\bcancel", "\\xcancel", "\\mathstrut", "\\mathop", "\\mathbin", "\\mathrel", "\\ensuremath", "\\mathnormal", "\\mathring"]
    private static let words: Set<String> = ["\\mathrm", "\\operatorname", "\\text", "\\mbox", "\\mathit", "\\textrm", "\\textit", "\\textbf", "\\hbox", "\\textnormal", "\\mathtt", "\\texttt", "\\emph", "\\textsf"]
    private static let dropped: Set<String> = ["\\tag", "\\label", "\\color", "\\hspace", "\\vspace", "\\phantom", "\\hphantom", "\\vphantom", "\\textcolor", "\\hskip"]
    private static let accents: Set<String> = [
        "\\vec", "\\mathbf", "\\boldsymbol", "\\bm", "\\hat", "\\widehat", "\\bar", "\\tilde", "\\widetilde", "\\mathcal", "\\mathbb", "\\mathfrak", "\\mathscr", "\\mathsf", "\\overrightarrow",
    ]
    static let functionNames: Set<String> = {
        var names = Set(MathFunction.allCases.map(\.rawValue)).subtracting(["abs", "factorial", "Re", "Im", "conjugate", "arg"])
        names.formUnion(["max", "min", "gcd", "lcm", "det", "lim", "asin", "acos", "atan", "sgn"])
        return names
    }()

    /// `nil` if a group or word is not closed.
    static func tokens(_ latex: String) -> [String]? {
        var source = latex
        if !latex.utf8.allSatisfy({ $0 < 128 }) { source = latex.reduce(into: "") { $0 += unicode[$1] ?? String($1) } }
        var text = Array(source.utf8)[...]
        // Real lines are far shorter. A cap keeps nonsense from taking long.
        guard text.count <= 6000 else { return nil }
        var tokens: [String] = []
        guard read(&text, into: &tokens, depth: 0) else { return nil }
        return tidy(tokens)
    }

    private static func isLetter(_ c: UInt8) -> Bool { c >= 65 && c <= 90 || c >= 97 && c <= 122 }
    private static func isDigit(_ c: UInt8) -> Bool { c >= 48 && c <= 57 }
    private static func isSpace(_ c: UInt8) -> Bool { c == 32 || c >= 9 && c <= 13 }
    private static func string(_ bytes: ArraySlice<UInt8>) -> String { String(decoding: bytes, as: UTF8.self) }

    private static func read(_ text: inout ArraySlice<UInt8>, into tokens: inout [String], depth: Int) -> Bool {
        guard depth < 40 else { return false }
        while let c = text.first {
            if isSpace(c) {
                text.removeFirst()
            } else if isDigit(c), tokens.last == "\\frac" || tokens.last == "\\binom" || tokens.count > 1 && ["\\frac", "\\binom"].contains(tokens[tokens.count - 2]) && tokens[tokens.count - 1].utf8.count == 1 && tokens[tokens.count - 1] != "{" {
                // `\frac12` is a half.
                tokens.append(string(text.prefix(1)))
                text.removeFirst()
            } else if isDigit(c) || c == 46 && text.dropFirst().first.map(isDigit) == true && tokens.last != "." {
                tokens.append(number(&text))
            } else if c == 92 {
                guard command(&text, into: &tokens, depth: depth) else { return false }
            } else {
                text.removeFirst()
                if c == 46, text.starts(with: [46, 46]) {
                    text.removeFirst(2)
                    tokens.append("\\ldots")
                } else if c >= 128 {
                    return false
                } else {
                    let token = String(UnicodeScalar(c))
                    if !ignored.contains(token) { tokens.append(renamed[token] ?? token) }
                }
            }
        }
        return true
    }

    /// `12`, `0.5`, `.5`, `1{,}000`, `0.1\overline{6}` (as `0.1(6)`).
    private static func number(_ text: inout ArraySlice<UInt8>) -> String {
        var digits: [UInt8] = [], hasPoint = false
        while let c = text.first {
            if isDigit(c) {
                digits.append(c)
                text.removeFirst()
            } else if c == 46, !hasPoint, text.dropFirst().first.map({ isDigit($0) || $0 == 92 }) == true {
                if text.dropFirst().first == 92, repeating(text.dropFirst()) == nil { break }
                hasPoint = true
                digits.append(c)
                text.removeFirst()
            } else if !hasPoint, text.starts(with: Array("{,}".utf8)), text.dropFirst(3).prefix(3).count == 3, text.dropFirst(3).prefix(3).allSatisfy(isDigit) {
                text.removeFirst(3)
            } else {
                break
            }
        }
        if hasPoint {
            if let (period, rest) = repeating(text) {
                text = rest
                return string(digits[...]) + "(\(period))"
            }
            // `0.333...` is a decimal that goes on; the digits written are all there is to check.
            for dots in ["\\ldots", "\\dots", "\\cdots", "..."] where text.starts(with: Array(dots.utf8)) { text.removeFirst(dots.utf8.count) }
        }
        return string(digits[...])
    }

    private static func repeating(_ text: ArraySlice<UInt8>) -> (String, ArraySlice<UInt8>)? {
        for command in ["\\overline{", "\\bar{", "\\dot{"] where text.starts(with: Array(command.utf8)) {
            let inner = text.dropFirst(command.utf8.count).prefix(while: isDigit), rest = text.dropFirst(command.utf8.count + inner.count)
            guard !inner.isEmpty, inner.count < 20, rest.first == 125 else { return nil }
            return (string(inner), rest.dropFirst())
        }
        return nil
    }

    /// The content of the group that comes next, or one symbol.
    private static func group(_ text: inout ArraySlice<UInt8>) -> ArraySlice<UInt8>? {
        while let c = text.first, isSpace(c) || c == 42 { text.removeFirst() }
        guard let first = text.first else { return nil }
        if first == 92 {
            let name = text.dropFirst().prefix(while: isLetter)
            defer { text = text.dropFirst(1 + max(1, name.count)) }
            return text.prefix(1 + max(1, name.count))
        }
        guard first == 123 else {
            text.removeFirst()
            return [first]
        }
        var depth = 0, i = text.startIndex
        while i < text.endIndex {
            if text[i] == 92 { i += 2; continue }
            if text[i] == 123 { depth += 1 }
            if text[i] == 125 { depth -= 1 }
            if depth == 0 {
                let inner = text[(text.startIndex + 1)..<i]
                text = text[(i + 1)...]
                return inner
            }
            i += 1
        }
        return nil
    }

    private static func command(_ text: inout ArraySlice<UInt8>, into tokens: inout [String], depth: Int) -> Bool {
        let name = text.dropFirst().prefix(while: isLetter)
        guard text.count > 1 else { return false }
        let token = string(text.prefix(1 + max(1, name.count)))
        text = text.dropFirst(1 + max(1, name.count))
        if token == "\\not", text.first == 61 {
            text.removeFirst()
            tokens.append("\\neq")
        } else if token == "\\begin" || token == "\\end" {
            guard let inner = group(&text) else { return false }
            let environment = string(inner).filter { !$0.isWhitespace && $0 != "*" }
            if token == "\\begin", environment == "array" {
                // The column specification.
                while let c = text.first, isSpace(c) { text.removeFirst() }
                if text.first == 123, group(&text) == nil { return false }
            }
            tokens.append("\(token){\(environment)}")
        } else if dropped.contains(token) {
            guard group(&text) != nil else { return false }
        } else if token == "\\stackrel" || token == "\\overset" || token == "\\underset" {
            guard let mark = group(&text), var base = group(&text), read(&base, into: &tokens, depth: depth + 1) else { return false }
            if tokens.last == "\\lim" {
                tokens += ["_", "{"]
                var mark = mark
                guard read(&mark, into: &tokens, depth: depth + 1) else { return false }
                tokens.append("}")
            }
        } else if transparent.contains(token) {
            guard var inner = group(&text) else { return false }
            return read(&inner, into: &tokens, depth: depth + 1)
        } else if words.contains(token) {
            guard var inner = group(&text) else { return false }
            let plain = string(inner).trimmingCharacters(in: .whitespaces)
            let isWord = plain.utf8.allSatisfy { isLetter($0) || isSpace($0) || [39, 45, 46, 44, 58, 59, 33, 63].contains($0) }
            if plain.isEmpty { return true }
            if plain.utf8.count == 1 || !isWord { return read(&inner, into: &tokens, depth: depth + 1) }
            if ["LHS", "RHS"].contains(plain.uppercased()) { tokens.append("\\mathbf{\(plain.uppercased())}") }
            else if functionNames.contains(plain) { tokens.append(renamed["\\" + plain] ?? "\\" + plain) } else { tokens.append("\"" + Words.normal(plain)) }
        } else if accents.contains(token) {
            guard let inner = group(&text) else { return false }
            let plain = string(inner).filter { !$0.isWhitespace }
            // \mathbf{1} is a vector of ones, \vec{0} just zero.
            if plain == "0" { tokens.append("0"); return true }
            let isSingle = plain.utf8.count == 1 && (plain.utf8.first.map(isLetter) == true || plain == "1" && token != "\\hat" && token != "\\bar") || plain.first == "\\" && plain.utf8.dropFirst().allSatisfy(isLetter)
            if isSingle || token == "\\overrightarrow" && plain.utf8.allSatisfy(isLetter) || token == "\\vec" && plain.utf8.allSatisfy(isLetter) {
                tokens.append("\(token == "\\bm" || token == "\\boldsymbol" ? "\\mathbf" : token){\(plain)}")
            } else {
                // A decoration around more than a letter changes nothing here.
                var inner = inner
                tokens.append("{")
                guard read(&inner, into: &tokens, depth: depth + 1) else { return false }
                tokens.append("}")
            }
        } else if !ignored.contains(token) {
            if functionNames.contains(String(token.dropFirst())) || token.utf8.count > 2 || !["\\,", "\\-"].contains(token) { tokens.append(renamed[token] ?? token) }
        }
        return true
    }

    /// Arrows typed as text, a point after the formula, and delimiters that `\left.` leaves behind.
    private static func tidy(_ tokens: [String]) -> [String] {
        var result: [String] = []
        result.reserveCapacity(tokens.count)
        for token in tokens {
            switch (result.last, token) {
            case ("=", ">"): result[result.count - 1] = "\\Rightarrow"
            case ("-", ">"): result[result.count - 1] = "\\rightarrow"
            case ("<", "="): result[result.count - 1] = "\\leq"
            case (">", "="): result[result.count - 1] = "\\geq"
            case ("\\leq", ">"): result[result.count - 1] = "\\Leftrightarrow"
            case (":", "="): result[result.count - 1] = "="
            case ("=", "="): continue
            default: result.append(token)
            }
        }
        while let last = result.last, [".", ",", ";", "?"].contains(last) { result.removeLast() }
        while let first = result.first, [".", ",", ";"].contains(first) { result.removeFirst() }
        result.removeAll { $0 == "." }
        return counted(result)
    }

    /// `{}_{5}C_{2}`, `^{5}C_{2}` and `{}_{5}P_{2}` in the usual form.
    private static func counted(_ tokens: [String]) -> [String] {
        guard let first = tokens.firstIndex(where: { $0 == "_" || $0 == "^" }), tokens[first...].contains(where: { $0 == "C" || $0 == "P" }) else { return tokens }
        /// The content of a script and where it ends.
        func script(_ at: Int) -> (content: [String], end: Int)? {
            guard at + 1 < tokens.count, tokens[at] == "_" || tokens[at] == "^" else { return nil }
            guard tokens[at + 1] == "{" else { return ([tokens[at + 1]], at + 2) }
            guard let end = tokens[(at + 2)...].firstIndex(of: "}"), end > at + 2, !tokens[(at + 2)..<end].contains("{") else { return nil }
            return (Array(tokens[(at + 2)..<end]), end + 1)
        }
        var result: [String] = [], i = 0
        while i < tokens.count {
            let start = tokens[i...].starts(with: ["{", "}"]) ? i + 2 : i
            // A script with nothing before it.
            let isFree = start > i || i == 0 || ["+", "-", "=", "(", "\\cdot", "\\times", "\\div", "/", "{", ","].contains(tokens[i - 1])
            if isFree, let n = script(start), n.end < tokens.count, let k = script(n.end + 1) {
                let template: [String]? = tokens[n.end] == "C" ? ["\\binom", "{", "n", "}", "{", "k", "}"]
                    : tokens[n.end] == "P" ? ["\\frac", "{", "(", "n", ")", "!", "}", "{", "(", "n", "-", "(", "k", ")", ")", "!", "}"] : nil
                if let template {
                    result += template.flatMap { $0 == "n" ? n.content : $0 == "k" ? k.content : [$0] }
                    i = k.end
                    continue
                }
            }
            result.append(tokens[i])
            i += 1
        }
        return result
    }

    /// LaTeX again, for showing what was written.
    static func latex(_ tokens: some Sequence<String>) -> String {
        tokens.reduce("") { $0 + ($1.first == "\"" ? "\\text{ \($1.dropFirst()) }" : endsApart($0, $1)) }
    }

    private static func endsApart(_ text: String, _ token: String) -> String {
        guard let first = token.utf8.first, isLetter(first), Printer.endsInCommand(text) else { return token }
        return " " + token
    }
}

/// Words that students put between their formulas.
enum Words {
    static func normal(_ text: String) -> String {
        text.lowercased().filter { $0.isLetter || $0 == " " }.split(separator: " ").joined(separator: " ")
    }

    static let or: Set<String> = ["or", "or else"]
    static let and: Set<String> = ["and", "with", "where", "for", "if", "when", "since", "as", "because", "provided", "such that", "for all", "as long as", "and also", "given", "but"]
    static let starts: Set<String> = [
        "let", "solve", "solve for", "find", "given", "suppose", "assume", "simplify", "expand", "factor", "factorise", "factorize", "differentiate", "integrate", "evaluate", "prove", "show",
        "show that", "prove that", "calculate", "compute", "question", "example", "problem", "define", "consider", "find the derivative", "find the integral",
    ]
    static let fillers: Set<String> = [
        "so", "then", "hence", "thus", "therefore", "answer", "ans", "final answer", "check", "solution", "solutions", "proof", "using", "by", "we get", "we have", "gives", "giving", "which gives", "it follows that",
        "which means", "that is", "ie", "is", "are", "now", "also", "note", "sub", "substitute", "sub in", "subbing", "substituting", "step", "first", "next", "finally", "similarly", "qed", "true", "units", "unit", "of", "the",
        "to", "from", "at", "both sides", "again", "this", "it", "and so", "so that", "square units", "exactly", "only",
    ]

    enum Verdict { case noSolution, allReals, undefined }

    static func verdict(_ text: String) -> Verdict? {
        let words = text.filter { $0 != " " }
        switch words {
        case "nosolution", "nosolutions", "norealsolution", "norealsolutions", "norealroots", "norealroot", "noroots", "nosol", "nosoln", "nosolns", "none", "nevertrue", "noxexists", "norealx", "nosolutionexists", "hasnosolution",
             "inconsistent", "novalues", "impossible", "norealnumbers":
            return .noSolution
        case "allrealnumbers", "allreals", "allreal", "alwaystrue", "infinitelymanysolutions", "infinitesolutions", "allx", "allvalues", "anyrealnumber", "trueforall", "trueforallx", "allvaluesofx", "infinitelymany", "identity":
            return .allReals
        case "undefined", "dne", "doesnotexist", "diverges", "divergent", "notdefined", "limitdoesnotexist", "undef", "isundefined", "indeterminate", "doesntexist":
            return .undefined
        default: return nil
        }
    }

    /// Endings such as `cm`, which the checker leaves out.
    static let units: Set<String> = [
        "mm", "cm", "m", "km", "in", "ft", "yd", "mi", "mg", "g", "kg", "lb", "oz", "s", "sec", "secs", "seconds", "second", "min", "mins", "minutes", "h", "hr", "hrs", "hours", "days", "years", "ml", "l", "n", "j", "w", "kw", "v",
        "a", "pa", "kpa", "hz", "mol", "k", "c", "f", "rad", "radians", "units", "unit", "units squared", "square units", "cubic units", "cm squared", "metres", "meters", "metre", "meter", "apples", "ms", "mph", "kmh", "ohm", "ohms", "people",
        "dollars", "cents", "percent", "joules", "newtons", "watts", "volts", "amps", "litres", "liters", "inches", "feet", "miles", "degrees celsius",
    ]
}
