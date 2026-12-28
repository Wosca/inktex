import Foundation

/// Cuts LaTeX into tokens and leaves out everything that only changes how it looks.
///
/// A token is a number, one letter, one symbol, a command with its backslash, an environment such as `\begin{cases}`,
/// a decorated letter such as `\vec{v}`, or words, which start with a quotation mark: `"no solution`.
/// Points and commas in numbers can mean several things; `Notation` decides about them.
enum Lexer {
    private static let ignored: Set<String> = [
        "\\left", "\\right", "\\displaystyle", "\\textstyle", "\\scriptstyle", "\\scriptscriptstyle", "\\,", "\\;", "\\:", "\\!", "\\ ", "\\>",
        "\\enspace", "\\thinspace", "~", "$", "\\$", "\\pounds", "\\limits", "\\nolimits", "\\displaylimits", "\\big", "\\Big", "\\bigg", "\\Bigg", "\\bigl", "\\bigr",
        "\\Bigl", "\\Bigr", "\\biggl", "\\biggr", "\\Biggl", "\\Biggr", "\\bigm", "\\Bigm", "\\hline", "\\checkmark", "\\surd", "\\blacksquare", "\\qed", "\\middle",
        "\\nonumber", "\\notag", "\\relax", "\\par", "\\/", "\\bullet", "\\Box", "\\allowbreak", "\\large", "\\Large", "\\small", "\\normalsize", "\\rm", "\\it", "\\bf",
    ]
    private static let renamed = [
        "\\lbrace": "\\{", "\\rbrace": "\\}", "\\lbrack": "[", "\\&": "\\wedge", "\\rbrack": "]", "\\backslash": "\\setminus", "\\smallsetminus": "\\setminus", "\\vert": "|", "\\lvert": "|", "\\rvert": "|", "\\mid": "|", "\\Vert": "\\|", "\\lVert": "\\|", "\\rVert": "\\|",
        "\\ne": "\\neq", "\\not=": "\\neq", "\\le": "\\leq", "\\ge": "\\geq", "\\leqslant": "\\leq", "\\geqslant": "\\geq", "\\leqq": "\\leq", "\\geqq": "\\geq",
        "\\lt": "<", "\\gt": ">", "\\dfrac": "\\frac", "\\tfrac": "\\frac", "\\cfrac": "\\frac", "\\dbinom": "\\binom", "\\tbinom": "\\binom",
        "\\ast": "\\cdot", "\\star": "\\cdot", "*": "\\cdot", "\\cdotp": "\\cdot", "'": "\\prime", "\\simeq": "\\approx", "\\doteq": "\\approx", "\\cong": "\\approx",
        "\\lor": "\\vee", "\\land": "\\wedge", "\\bigvee": "\\vee", "\\bigwedge": "\\wedge", "\\to": "\\rightarrow", "\\longrightarrow": "\\rightarrow", "\\leadsto": "\\rightarrow", "\\rightsquigarrow": "\\rightarrow", "\\hookrightarrow": "\\rightarrow", "\\curvearrowright": "\\rightarrow", "\\longmapsto": "\\mapsto",
        "\\implies": "\\Rightarrow", "\\Longrightarrow": "\\Rightarrow", "\\iff": "\\Leftrightarrow", "\\Longleftrightarrow": "\\Leftrightarrow",
        "\\dots": "\\ldots", "\\cdots": "\\ldots", "\\hdots": "\\ldots", "\\dotsc": "\\ldots", "\\dotsb": "\\ldots", "\\degree": "\\degree", "\\varnothing": "\\emptyset",
        "\\epsilon": "\\epsilon", "\\varepsilon": "\\epsilon", "\\vartheta": "\\theta", "\\varphi": "\\phi", "\\varrho": "\\rho", "\\varsigma": "\\sigma", "\\varpi": "\\pi",
        "\\mod": "\\bmod", "\\triangleq": "=", "\\coloneqq": "=", "\\tg": "\\tan", "\\ctg": "\\cot", "\\cotg": "\\cot", "\\cotan": "\\cot", "\\arctg": "\\arctan", "\\sen": "\\sin", "\\arcsen": "\\arcsin", "\\arcsinh": "\\arsinh", "\\arccosh": "\\arcosh", "\\arctanh": "\\artanh", "\\textdegree": "\\degree", "\\textperthousand": "\\permil", "\\sphericalangle": "\\angle", "\\measuredangle": "\\angle", "\\perthousand": "\\permil",
        "\\qquad": "\\quad", "\\lg": "\\log", "\\slash": "/", "\\colon": ":", "\\ddx": "\\ddx", "\\cup": "\\cup", "\\bigcup": "\\cup", "\\bigcap": "\\cap",
    ]
    private static let unicode: [Character: String] = [
        "−": "-", "–": "-", "—": "-", "×": "\\times ", "÷": "\\div ", "·": "\\cdot ", "⋅": "\\cdot ", "∙": "\\cdot ", "±": "\\pm ", "∓": "\\mp ", "≤": "\\leq ", "≥": "\\geq ",
        "≠": "\\neq ", "≈": "\\approx ", "≡": "\\equiv ", "→": "\\rightarrow ", "⇒": "\\Rightarrow ", "⇔": "\\Leftrightarrow ", "∞": "\\infty ", "π": "\\pi ", "θ": "\\theta ",
        "α": "\\alpha ", "β": "\\beta ", "γ": "\\gamma ", "δ": "\\delta ", "Δ": "\\Delta ", "λ": "\\lambda ", "μ": "\\mu ", "µ": "\\mu ", "σ": "\\sigma ", "φ": "\\phi ", "ω": "\\omega ",
        "√": "\\sqrt", "∫": "\\int ", "∑": "\\sum ", "∏": "\\prod ", "∂": "\\partial ", "∈": "\\in ", "∉": "\\notin ", "∅": "\\emptyset ", "∪": "\\cup ", "∩": "\\cap ",
        "°": "\\degree ", "′": "'", "″": "''", "½": "\\frac{1}{2}", "⅓": "\\frac{1}{3}", "⅔": "\\frac{2}{3}", "¼": "\\frac{1}{4}", "¾": "\\frac{3}{4}", "⅕": "\\frac{1}{5}", "⅖": "\\frac{2}{5}", "⅗": "\\frac{3}{5}", "⅘": "\\frac{4}{5}", "⅙": "\\frac{1}{6}", "⅚": "\\frac{5}{6}",
        "⅛": "\\frac{1}{8}", "⅜": "\\frac{3}{8}", "⅝": "\\frac{5}{8}", "⅞": "\\frac{7}{8}",
        "∴": "\\therefore ", "∵": "\\because ", "…": "\\ldots ", "∨": "\\vee ", "∧": "\\wedge ",
        "①": "(1)", "②": "(2)", "③": "(3)", "④": "(4)", "⑤": "(5)", "⑥": "(6)", "’": "'", "ℝ": "\\mathbb{R}", "ℤ": "\\mathbb{Z}", "ℕ": "\\mathbb{N}", "€": "\\text{ EUR}", "£": "", "¥": "", "‰": "\\permil ",
    ]
    /// Wrappers whose content is read as if they were not there.
    private static let transparent: Set<String> = ["\\boxed", "\\underline", "\\fbox", "\\cancel", "\\bcancel", "\\xcancel", "\\mathstrut", "\\mathop", "\\mathbin", "\\mathrel", "\\ensuremath", "\\mathnormal", "\\mathring"]
    private static let crossedOut: Set<String> = ["\\cancel", "\\bcancel", "\\xcancel"]
    private static let words: Set<String> = ["\\mathrm", "\\operatorname", "\\text", "\\mbox", "\\mathit", "\\textrm", "\\textit", "\\textbf", "\\hbox", "\\textnormal", "\\mathtt", "\\texttt", "\\emph", "\\textsf"]
    private static let dropped: Set<String> = ["\\tag", "\\label", "\\color", "\\hspace", "\\vspace", "\\phantom", "\\hphantom", "\\vphantom", "\\textcolor", "\\hskip"]
    private static let accents: Set<String> = [
        "\\vec", "\\mathbf", "\\boldsymbol", "\\bm", "\\hat", "\\widehat", "\\bar", "\\tilde", "\\widetilde", "\\mathcal", "\\mathbb", "\\mathfrak", "\\mathscr", "\\mathsf", "\\overrightarrow",
    ]
    /// The trace and the rank of a matrix, as they are written in several countries.
    static let matrixFunctions: [String: String] = {
        var names: [String: String] = [:]
        for name in ["tr", "trace", "spur", "sp"] { names[name] = "\\operatorname{tr}" }
        for name in ["rank", "rang", "rg", "rk"] { names[name] = "\\operatorname{rank}" }
        return names
    }()
    static let functionNames: Set<String> = {
        var names = Set(MathFunction.allCases.map(\.rawValue)).subtracting(["abs", "factorial", "Re", "Im", "conjugate", "arg"])
        names.formUnion(["max", "min", "gcd", "lcm", "det", "lim", "asin", "acos", "atan", "sgn", "tg", "ctg", "cotg", "cotan", "arctg", "sen", "arcsen"])
        return names
    }()

    /// The tokens in the usual reading, or `nil` if a group or word is not closed.
    static func tokens(_ latex: String) -> [String]? {
        guard let raw = raw(latex) else { return nil }
        var notation = Notation(context: .init(), reading: [])
        return notation.plain(raw)
    }

    /// The tokens with every point, and with commas inside numbers: `2.y`, `3,5`.
    static func raw(_ latex: String) -> [String]? {
        let latex = Verdicts.spelledOut(latex)
        var source = latex
        if latex.contains("euro") || !latex.utf8.allSatisfy({ $0 < 128 }) {
            let scripted = ShortForms.scripts(ShortForms.euros(latex))
            // €5 is read like \$5.
            let plain = zip(scripted, scripted.dropFirst() + " ").filter { $0 != "€" || !$1.isNumber }.map(\.0)
            source = plain.reduce(into: "") { $0 += unicode[$1] ?? narrow($1) }
        }
        var text = Array(source.utf8)[...]
        // The longest real lines have some 300 characters. A cap keeps nonsense from taking long.
        guard text.count <= 1500 else { return nil }
        var tokens: [String] = []
        guard read(&text, into: &tokens, depth: 0) else { return nil }
        // \text{I}\ x+y = 6 has a name in front, \text{I}R = U does not.
        if tokens.count > 3, tokens[0] == "I", latex.hasPrefix("\\text{I}"), tokens[1].first?.isLowercase == true, tokens[1] != "d", !tokens[1...].contains("I") { tokens[0] = "\"i" }
        return tidy(tokens)
    }

    /// Full-width digits and signs as the usual ones, and all kinds of spaces as one.
    private static func narrow(_ character: Character) -> String {
        guard character.unicodeScalars.count == 1, let scalar = character.unicodeScalars.first else { return String(character) }
        switch scalar.value {
        case 0xFF01...0xFF5E: return String(UnicodeScalar(scalar.value - 0xFEE0)!)
        case 0xA0, 0x2000...0x200A, 0x202F, 0x205F, 0x3000: return " "
        case 0x200B...0x200D, 0x2060...0x2064, 0xFEFF: return ""
        default: return String(character)
        }
    }

    /// The star of `(f*g)(t)`, which may be a product or a convolution.
    private static func isConvolution(_ tokens: [String], _ rest: ArraySlice<UInt8>) -> Bool {
        guard tokens.count > 1, tokens[tokens.count - 2] == "(", tokens[tokens.count - 1].utf8.count == 1 else { return false }
        let next = Array(rest.prefix(12).filter { !isSpace($0) }.prefix(3))
        return next.first.map(isLetter) == true && next.dropFirst().elementsEqual([41, 40])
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
            } else if isDigit(c), ["\\frac", "^", "_"].contains(tokens.last) || tokens.last == "\\binom" || tokens.count > 1 && ["\\frac", "\\binom"].contains(tokens[tokens.count - 2]) && tokens[tokens.count - 1].utf8.count == 1 && tokens[tokens.count - 1] != "{" {
                // `\frac12` is a half.
                tokens.append(string(text.prefix(1)))
                text.removeFirst()
            } else if isDigit(c) || c == 46 && text.dropFirst().first.map(isDigit) == true && tokens.last != "." {
                tokens.append(number(&text, isIndex: tokens.last == "_" || tokens.last == "^"))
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
                    if !ignored.contains(token) { tokens.append(c == 42 && isConvolution(tokens, text) ? "\\ast" : renamed[token] ?? token) }
                }
            }
        }
        return true
    }

    /// `12`, `0.5`, `.5`, `0.1\overline{6}` (as `0.1(6)`), `1\,000\,000` and `1.000.000`.
    /// Commas between digits stay: `3,5` and `1{,}000` may be read in several ways.
    /// `isIndex`: `\log_3 100` is no logarithm to the base 3100.
    private static func number(_ text: inout ArraySlice<UInt8>, isIndex: Bool = false) -> String {
        var digits = Array(text.prefix(while: isDigit))
        text = text.dropFirst(digits.count)
        let canHaveGroups = !isIndex && !digits.isEmpty && digits.count <= 3 && digits[0] != 48
        if canHaveGroups, let separator = groupSeparators.first(where: text.starts(with:)) {
            var rest = text, found: [UInt8] = []
            while rest.starts(with: separator), case let group = rest.dropFirst(separator.count).prefix(while: isDigit), group.count == 3 {
                found += group
                rest = rest.dropFirst(separator.count + 3)
            }
            // 1.000 may also be one.
            if found.count > (separator == [46] ? 3 : 0) {
                digits += found
                text = rest
            }
        }
        var hasPlaces = false
        if text.first == 46, let c = text.dropFirst().first, isDigit(c) || c == 92 && repeating(text.dropFirst()) != nil {
            hasPlaces = true
            let places = text.dropFirst().prefix(while: isDigit)
            text = text.dropFirst(1 + places.count)
            // 1.234,56
            if canHaveGroups, places.count == 3, let (comma, cents) = comma(text), (1...2).contains(cents.count) {
                text = text.dropFirst(comma.count + cents.count)
                return string((digits + places)[...]) + "{,}" + string(cents)
            }
            digits += [46] + places
        } else {
            while let (comma, group) = comma(text) {
                let rest = text.dropFirst(comma.count + group.count)
                // 1,234.56 is one number, 1,2.5 are two.
                if rest.first == 46, rest.dropFirst().first.map(isDigit) == true {
                    guard canHaveGroups, group.count == 3 else { break }
                    let places = rest.dropFirst().prefix(while: isDigit)
                    text = rest.dropFirst(1 + places.count)
                    return string((digits + group).filter(isDigit)[...]) + "." + string(places)
                }
                digits += comma + group
                text = rest
                hasPlaces = true
                if group.isEmpty { break }
            }
        }
        if hasPlaces {
            // 0.000\,001
            while digits.first == 48, let point = digits.lastIndex(where: { !isDigit($0) }), (digits.count - 1 - point) % 3 == 0, text.starts(with: Self.thinSpace), case let group = text.dropFirst(2).prefix(while: isDigit), group.count == 3 || (1...2).contains(group.count) && digits.allSatisfy({ !isDigit($0) || $0 == 48 }) {
                digits += group
                text = text.dropFirst(2 + group.count)
            }
            if let (period, rest) = repeating(text) {
                text = rest
                return string(digits[...]) + "(\(period))"
            }
            // `0.333...` is a decimal that goes on; the digits written are all there is to check. `1,2,...` is a list.
            let isList = digits.contains(44) && digits.first != 48
            for dots in ["\\ldots", "\\dots", "\\cdots", "..."] where !isList && text.starts(with: Array(dots.utf8)) {
                text.removeFirst(dots.utf8.count)
                if let point = digits.firstIndex(where: { $0 == 46 || $0 == 44 }), let length = period(digits[(point + 1)...]) { return string(digits.dropLast(length.whole)) + "(\(string(digits.suffix(length.period))))" }
            }
        }
        return string(digits[...])
    }

    private static let thinSpace = Array("\\,".utf8)
    private static let groupSeparators = ["\\,", " ", "~", "\\ ", "\\;", "'", "."].map { Array($0.utf8) }

    /// `0.1666` before three dots goes on with 6: how long the part is that repeats, once and as far as it is written.
    private static func period(_ places: ArraySlice<UInt8>) -> (period: Int, whole: Int)? {
        let digits = Array(places)
        for length in 1...6 where digits.count >= 2 * length && digits.last != 48 {
            var count = length
            while count < digits.count, digits[digits.count - 1 - count] == digits[digits.count - 1 - count + length] { count += 1 }
            // 1.4422... goes on with other digits.
            if count >= (length == 1 && digits.count > 3 ? 3 : 2 * length) { return (length, count) }
        }
        return nil
    }

    /// `4,\!5` is `4{,}5`.
    private static let commas = [("{,}", "{,}"), (",\\!", "{,}"), (",", ",")].map { (Array($0.utf8), Array($1.utf8)) }

    /// A comma and the digits right behind it, or none before a period such as `\overline{3}`.
    private static func comma(_ text: ArraySlice<UInt8>) -> ([UInt8], ArraySlice<UInt8>)? {
        for (sign, comma) in commas where text.starts(with: sign) {
            let rest = text.dropFirst(sign.count), digits = rest.prefix(while: isDigit)
            return digits.isEmpty && repeating(rest) == nil ? nil : (comma, digits)
        }
        return nil
    }

    private static func repeating(_ text: ArraySlice<UInt8>) -> (String, ArraySlice<UInt8>)? {
        for command in ["\\overline{", "\\bar{", "\\dot{"] where text.starts(with: Array(command.utf8)) {
            let inner = text.dropFirst(command.utf8.count).prefix(while: isDigit), rest = text.dropFirst(command.utf8.count + inner.count)
            guard !inner.isEmpty, inner.count < 20, rest.first == 125 else { return nil }
            // 0.\dot{1}2\dot{3}: a dot over the first and the last digit
            if command == "\\dot{", inner.count == 1, case let middle = rest.dropFirst().prefix(while: isDigit), case let next = rest.dropFirst(1 + middle.count), next.starts(with: Array(command.utf8)), middle.count < 18 {
                let last = next.dropFirst(command.utf8.count).prefix(while: isDigit), rest = next.dropFirst(command.utf8.count + last.count)
                if last.count == 1, rest.first == 125 { return (string(inner + middle + last), rest.dropFirst()) }
            }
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
        if token == "\\left" || token == "\\right" {
            // \left. is no bracket at all.
            if text.first == 46 { text.removeFirst() }
        } else if token == "\\ ", text.starts(with: [92, 32]) {
            // Several of them are a gap like \quad.
            while text.starts(with: [92, 32]) { text = text.dropFirst(2) }
            tokens.append("\\quad")
        } else if token == "\\not", text.first == 61 {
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
            // A number in a box in front of something is the number of the question.
            let isLabel = tokens.isEmpty && !text.allSatisfy(isSpace) && inner.count < 3 && inner.allSatisfy(isDigit)
            // A whole statement that is crossed out is thrown out. A factor is only cancelled.
            let isStatement = crossedOut.contains(token) && inner.contains(61)
            if isLabel { tokens.append("(") }
            guard read(&inner, into: &tokens, depth: depth + 1) else { return false }
            if isLabel { tokens.append(")") }
            if isStatement { tokens.append("\"rejected") }
        } else if words.contains(token) {
            guard var inner = group(&text) else { return false }
            let plain = string(inner).trimmingCharacters(in: .whitespaces)
            if tokens.isEmpty, isNote(plain, before: text) { return read(&inner, into: &tokens, depth: depth + 1) }
            if isAboutRounding(plain) { return true }
            // Std., Min., Fr.
            if inner.last == 46, PhysicalUnit.atoms[String(plain.dropLast())] != nil { inner.removeLast() }
            // 5\,\mu\text{m}
            if tokens.last == "\\mu", tokens.count > 1, ExpressionParser.isNumber(tokens[tokens.count - 2]), let unit = unit(Array("\\mu\\!".utf8) + inner.drop(while: isSpace), after: Array(tokens.dropLast()), depth) {
                tokens.removeLast()
                tokens += unit
                return true
            }
            // \mathrm{A} may be a matrix, \text{ A} behind a number is a current.
            if plain.utf8.count > 1 || !["\\mathrm", "\\operatorname", "\\mathit", "\\textit"].contains(token), let unit = unit(inner, after: tokens, depth) {
                tokens += unit
                return true
            }
            return words(inner, into: &tokens, depth: depth)
        } else if token == "\\textcircled" {
            guard var inner = group(&text) else { return false }
            tokens.append("(")
            guard read(&inner, into: &tokens, depth: depth + 1) else { return false }
            tokens.append(")")
        } else if arrowsWithNotes.contains(token) {
            // \xrightarrow{:2}
            while let c = text.first, isSpace(c) || c == 91 || c == 123 {
                if c == 91 { text = text.drop { $0 != 93 }.dropFirst() } else if c == 123 { guard group(&text) != nil else { return false } } else { text.removeFirst() }
            }
            tokens.append(token == "\\xrightarrow" ? "\\rightarrow" : "\\Leftrightarrow")
        } else if accents.contains(token) {
            guard let inner = group(&text) else { return false }
            var plain = string(inner).filter { !$0.isWhitespace }
            // \hat{\mathbf{r}} is \hat{r}, and not \mathbf{r}.
            for bold in ["\\mathbf{", "\\vec{", "\\boldsymbol{", "\\bm{", "\\mathrm{"] where plain.hasPrefix(bold) && plain.hasSuffix("}") && !["\\mathbf", "\\boldsymbol", "\\bm"].contains(token) {
                let core = plain.dropFirst(bold.count).dropLast()
                if core.utf8.count == 1 && core.first?.isLetter == true || core.first == "\\" && core.dropFirst().allSatisfy(\.isLetter) { plain = String(core) }
            }
            // \mathbf{1} is a vector of ones, \vec{0} just zero.
            if plain == "0" { tokens.append("0"); return true }
            let isSingle = plain.utf8.count == 1 && (plain.utf8.first.map(isLetter) == true || plain == "1" && token != "\\hat" && token != "\\bar") || plain.first == "\\" && plain.utf8.dropFirst().allSatisfy(isLetter)
            if isSingle || token == "\\overrightarrow" && plain.utf8.allSatisfy(isLetter) || token == "\\vec" && plain.utf8.allSatisfy(isLetter) {
                tokens.append("\(token == "\\bm" || token == "\\boldsymbol" ? "\\mathbf" : token){\(plain)}")
            } else if token == "\\vec" || token == "\\overrightarrow", case let ends = Scope.points(plain[...]), ends.count == 2, ends.allSatisfy({ $0.first!.isUppercase }) {
                // \vec{P_1P_2}
                tokens.append("\(token){\(ends.joined())}")
            } else {
                // A decoration around more than a letter changes nothing here.
                var inner = inner
                tokens.append("{")
                guard read(&inner, into: &tokens, depth: depth + 1) else { return false }
                tokens.append("}")
            }
        } else if !ignored.contains(token) {
            if functionNames.contains(String(token.dropFirst())) || token.utf8.count > 2 || !["\\,", "\\-"].contains(token) { tokens.append(["\\ast", "\\star"].contains(token) && isConvolution(tokens, text) ? "\\ast" : renamed[token] ?? token) }
        } else if token == "\\ ", text.starts(with: [92, 32]), tokens.last != "\\quad" {
            // Two spaces in a row are a gap between two statements.
            tokens.append("\\quad")
        }
        return true
    }

    private static let arrowsWithNotes: Set<String> = ["\\xrightarrow", "\\xRightarrow", "\\xLeftrightarrow", "\\xleftrightarrow"]

    /// The content of `\text{...}`: words, a label such as `Ex. 3:`, or maths.
    private static func words(_ content: ArraySlice<UInt8>, into tokens: inout [String], depth: Int) -> Bool {
        var content = content.drop(while: isSpace)
        while let c = content.last, isSpace(c) { content.removeLast() }
        // Texts in each other say nothing about the words inside, and to look for some at every level takes long.
        if content.starts(with: "\\text{\\text{".utf8) { return read(&content, into: &tokens, depth: depth + 1) }
        if tokens.isEmpty { content = content.dropFirst(Words.ordinalBeforeCase(string(content))) }
        if tokens.isEmpty, let label = Words.label(string(content)) {
            content = content.dropFirst(label.length).drop(while: isSpace)
            if label.isQuestion { tokens.append("\"question") }
        }
        func isWordly(_ c: UInt8) -> Bool { isLetter(c) || isSpace(c) || c >= 128 || [39, 45, 46, 44, 58, 59, 33, 63].contains(c) }
        // `x = 5 \text{ (since }x\text{ is a length)}`: each of the two texts has one of the brackets.
        var isClosing = false
        defer { if isClosing { tokens.append(")") } }
        // b) is a label.
        let hasWords = content.count(where: isLetter) > 2
        if hasWords, content.first == 40, content.dropFirst().allSatisfy(isWordly) { content = content.dropFirst() }
        if hasWords, content.last == 41, content.dropLast().allSatisfy(isWordly) {
            content = content.dropLast()
            isClosing = tokens.reduce(0) { $0 + ($1 == "(" ? 1 : $1 == ")" ? -1 : 0) } > 0
        }
        if content.isEmpty { return true }
        if content.count == 1 { return read(&content, into: &tokens, depth: depth + 1) }
        let plain = string(content)
        if plain.uppercased() == "N/A" {
            tokens.append("\"not applicable")
            return true
        }
        if content.allSatisfy(isWordly) {
            if let side = Words.sides[plain.uppercased()] { tokens.append("\\mathbf{\(side)}") }
            else if plain == "IF" || Words.integratingFactors.contains(plain.uppercased()) { tokens.append(Words.integratingFactor) }
            else if let name = Words.divisors[plain.lowercased()] ?? matrixFunctions[plain.lowercased()] { tokens.append(name) }
            else if functionNames.contains(plain) { tokens.append(renamed["\\" + plain] ?? "\\" + plain) }
            else if let sign = Words.signs[Words.normal(plain)] { tokens.append(sign) } else { appendWords(plain, to: &tokens) }
            return true
        }
        // "Subtract 3 from both sides:", "In 5 years:"
        if tokens.isEmpty, Words.isIntroduction(plain) {
            appendWords(plain, to: &tokens)
            return true
        }
        if let first = Words.normal(plain).split(separator: " ").first.map(String.init), Words.operations.contains(first) || Words.role(first) == .remark, !content.contains(where: { [43, 47, 60, 61, 62, 92, 94].contains($0) }) {
            appendWords(plain, to: &tokens)
            return true
        }
        // A remark in brackets, such as (subtract 3)
        if let first = content.first, first == 40 || first == 91, content.last == (first == 40 ? 41 : 93), !content.contains(where: { [60, 61, 62, 92].contains($0) }), Words.normal(plain).contains(where: { $0 != " " }), content.split(whereSeparator: { !isLetter($0) }).contains(where: { $0.count > 2 }) {
            tokens.append("\"" + Words.normal(plain))
            return true
        }
        // Words and maths mixed: "Let x = 3", "Area = "
        var pending: [String] = []
        func flush() {
            if !pending.isEmpty { appendWords(pending.joined(separator: " "), to: &tokens) }
            pending = []
        }
        for part in content.split(whereSeparator: isSpace) {
            if part.allSatisfy(isWordly), part.filter({ isLetter($0) || $0 >= 128 }).count > 1, !functionNames.contains(string(part)) { pending.append(string(part)); continue }
            flush()
            var part = part
            guard read(&part, into: &tokens, depth: depth + 1) else { return false }
        }
        flush()
        return true
    }

    /// A colon behind the words tells that they are only an introduction: `\text{Total: }5+3`.
    private static func appendWords(_ text: String, to tokens: inout [String]) {
        let isFront = tokens.allSatisfy { $0.first == "\"" || $0 == ":" }
        // x\text{ must be positive, so }x = 2
        if !isFront, let comma = text.lastIndex(of: ","), case let first = Words.normal(String(text[..<comma])), first.contains(" "), Words.joint(first) == first, ["so", "also", "donc", "luego"].contains(Words.normal(String(text[text.index(after: comma)...]))) {
            tokens += ["\"" + first, "\"so"]
            return
        }
        tokens.append("\"" + Words.joint(Words.withoutRows(text)))
        if text.hasSuffix(":") { tokens.append(isFront ? ":" : Statements.colon) }
    }

    /// `\text{(1)+(2)}:` and `\text{(2)}\cdot 3:` say what was done with the equations. `\text{(2)}` on its own may also be the number of the exercise.
    private static func isNote(_ name: String, before rest: ArraySlice<UInt8>) -> Bool {
        guard name.first == "(", name.utf8.allSatisfy({ isDigit($0) || isSpace($0) || Array("()+-IV".utf8).contains($0) }) else { return false }
        let front = string(rest.prefix { $0 != 58 && $0 != 61 }).trimmingCharacters(in: .whitespaces)
        guard front.utf8.count < rest.count, front.isEmpty || ["+", "-", "\\cdot", "\\times"].contains(where: front.hasPrefix), rest.dropFirst(rest.prefix { $0 != 58 && $0 != 61 }.count).first == 58 else { return false }
        return !front.isEmpty || name.dropFirst().contains("(")
    }

    /// `(2 d.p.)`, `to 3 s.f.`, `(nearest cm)` behind a result
    private static func isAboutRounding(_ text: String) -> Bool {
        var words = text.lowercased().filter { !"().,".contains($0) }.split(separator: " ").map(String.init)
        while let first = words.first, ["to", "correct", "rounded", "the"].contains(first) { words.removeFirst() }
        if words.first == "nearest" { return true }
        guard let first = words.first, let number = first.first, number.isNumber || ["one", "two", "three"].contains(first) else { return false }
        let rest = (first.drop { $0.isNumber } + words.dropFirst().joined()).replacingOccurrences(of: "significant", with: "sig")
        return ["dp", "sf", "decimalplaces", "decimalplace", "decimals", "sigfigs", "sigfig", "sigfigures", "sigfigure", "sigdigits"].contains(number.isNumber ? rest : String(rest.dropFirst(first.count)))
    }

    /// `\text{km/h}` with its letters marked as units, or `nil` if it is something else.
    private static func unit(_ inner: ArraySlice<UInt8>, after tokens: [String], _ depth: Int) -> [String]? {
        guard inner.count < 40, UnitReader.mayFollow(tokens) else { return nil }
        var words: [[String]] = []
        // km h^{-1} is no kmh^{-1}.
        for word in inner.contains(123) ? [inner] : inner.split(separator: 32) {
            var word = word, content: [String] = []
            guard read(&word, into: &content, depth: depth + 1) else { return nil }
            words.append(content)
        }
        return UnitReader.marked(words, after: tokens)
    }
    private static func isArgument(_ token: String) -> Bool { ["(", "z", "w", "\\bar{z}", "\\bar{w}", "\\frac"].contains(token) }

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
            // x = +-3, x = +/-3, \frac{5+/-3}{2}
            case ("+", "-") where result.contains(where: ExpressionParser.isName) && Relation(rawValue: result[result.count - 2]) != nil: result[result.count - 1] = "\\pm"
            case ("-", "+") where result.contains(where: ExpressionParser.isName) && Relation(rawValue: result[result.count - 2]) != nil: result[result.count - 1] = "\\mp"
            case ("/", "-") where result.count > 1 && result[result.count - 2] == "+": result.replaceSubrange((result.count - 2)..., with: ["\\pm"])
            // \operatorname{Re}(z), but not the number \text{Re} = \frac{\rho vD}{\mu}
            case ("\"re", _) where isArgument(token), ("\"im", _) where isArgument(token), ("\"arg", _) where isArgument(token):
                result[result.count - 1] = ["\"re": "\\Re", "\"im": "\\Im"][result.last!] ?? "\\arg"
                result.append(token)
            default: result.append(token)
            }
        }
        // 3x = 12, x = ?
        if result.count > 5, result.suffix(2) == ["=", "?"], let comma = result.lastIndex(where: { [",", ";", "\\quad", "\\Rightarrow", "\\rightarrow", "\\therefore"].contains($0) }), comma > 1, !result[comma...].dropLast(2).contains("="), result.count - comma < 8 {
            result.removeSubrange(comma...)
        }
        while let last = result.last, [".", ",", ";", "?"].contains(last) { result.removeLast() }
        while let first = result.first, [".", ",", ";"].contains(first) { result.removeFirst() }
        return ShortForms.spelledOut(Moduli.joined(Statements.plain(SpokenNumbers.named(SpokenNumbers.shares(result)))))
    }

    /// LaTeX again, for showing what was written.
    static func latex(_ tokens: some Sequence<String>) -> String {
        var text = "", primes = 0
        for token in tokens {
            // y'' as y^{\prime\prime}
            if token == "\\prime", primes > 0 || text.last != "{" && !text.hasSuffix("\\prime") {
                primes += 1
                continue
            }
            if primes > 0 { text += marks(primes) }
            primes = 0
            text += token.first == "\"" ? "\\text{ \(token.dropFirst()) }" : UnitReader.isUnit(token) ? UnitReader.latex(token) : endsApart(text, repeating(token) ?? token)
        }
        return text + (primes > 0 ? marks(primes) : "")
    }

    /// `0.\overline{3}`, which is read as `0.(3)`
    private static func repeating(_ token: String) -> String? {
        guard token.last == ")", token.first?.isNumber == true, let open = token.firstIndex(of: "(") else { return nil }
        return token[..<open] + "\\overline{" + token[token.index(after: open)...].dropLast() + "}"
    }

    private static func marks(_ primes: Int) -> String { "^{" + String(repeating: "\\prime", count: primes) + "}" }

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

    /// `4\text{ rooms}\cdot 3 = 12\text{ rooms}`: what is counted says nothing about the numbers if it is the same everywhere.
    static func withoutCounted(_ tokens: [String]) -> [String] {
        guard tokens.contains(where: { $0.first == "\"" }) else { return tokens }
        let nouns = tokens.indices.map { i -> String? in
            guard i > 0, tokens[i].first == "\"", ExpressionParser.isNumber(tokens[i - 1]) else { return nil }
            let word = String(tokens[i].dropFirst())
            guard word.count > 2, !word.contains(" "), i + 1 == tokens.count || Relation(rawValue: tokens[i + 1]) != nil || ["+", "-", "\\cdot", "\\times", ":", "}", ")"].contains(tokens[i + 1]) else { return nil }
            guard !units.contains(word), !fillers.contains(word), !conclusions.contains(word), !or.contains(word), !and.contains(word), verdict(word) == nil, role(word) == .unknown else { return nil }
            return word.hasSuffix("s") ? String(word.dropLast()) : word
        }
        let found = nouns.compactMap { $0 }
        guard found.count > 1, Set(found).count == 1 else { return tokens }
        return tokens.indices.filter { nouns[$0] == nil }.map { tokens[$0] }
    }

    static let or: Set<String> = ["or", "or else", "oder", "ou"]
    static let and: Set<String> = ["and", "und", "et", "with", "where", "for", "if", "when", "since", "as", "because", "provided", "such that", "for all", "as long as", "and also", "given", "but", "at", "evaluated at", "für", "falls", "wenn", "bei", "mit", "pour", "avec", "para", "cuando", "con", "denn", "weil", "da", "wegen", "car", "parce que", "puisque", "porque", "ya que", "perché", "poiché"]
    /// Headings of exercises.
    static let exercises: Set<String> = ["question", "example", "problem", "exercise", "task", "ex", "part", "number", "no", "next question", "next", "next problem"]
    static let starts: Set<String> = [
        "let", "solve", "solve for", "find", "given", "suppose", "assume", "simplify", "expand", "factor", "factorise", "factorize", "differentiate", "integrate", "evaluate", "prove", "show",
        "show that", "prove that", "calculate", "compute", "question", "example", "problem", "define", "consider", "find the derivative", "find the integral",
    ]
    static let fillers: Set<String> = [
        "so", "then", "hence", "thus", "therefore", "answer", "ans", "final answer", "check", "solution", "solutions", "proof", "using", "by", "we get", "we have", "gives", "giving", "which gives", "it follows that",
        "which means", "that is", "ie", "is", "are", "now", "nun", "jetzt", "also", "note", "sub", "substitute", "sub in", "subbing", "substituting", "step", "first", "next", "finally", "endlich", "schließlich", "enfin", "similarly", "qed", "true", "units", "unit", "of", "the",
        "to", "from", "at", "both sides", "again", "this", "it", "and so", "so that", "square units", "exactly", "only",
        "add", "adding", "add the equations", "adding the equations", "add both equations", "adding both equations", "subtract", "subtracting", "subtract the equations", "subtracting the equations",
        "in", "into", "insert", "inserting", "plug in", "plugging in", "sub back", "back substitution", "back substitute", "elimination", "by elimination", "substitution", "by substitution", "equate", "equating", "the point", "intersection",
        "aus", "einsetzen in", "eingesetzt", "eingesetzt in", "gleichsetzen", "gleichgesetzt", "gleichsetzungsverfahren", "einsetzungsverfahren", "additionsverfahren", "schnittpunkt", "schnitt", "dans", "on remplace dans", "par substitution", "par combinaison",
    ]

    /// In front of a value that is only tried: `\text{try } x = -2`.
    static func isTrial(_ text: String) -> Bool {
        text.split(separator: " ").first.map { ["try", "trying", "test", "testing", "guess", "guessing", "trial", "versuche", "probiere", "teste", "rate", "raten", "essayer", "essai", "prueba", "probamos", "prova"].contains($0) } == true
    }

    /// Behind a factor that was found: `x+2 \text{ is a factor}`.
    static let factors: Set<String> = ["is a factor", "is factor", "factor", "must be a factor", "is a linear factor", "ist ein faktor", "ist faktor", "est un facteur", "es un factor"]

    /// Labels of a line that says where something is allowed.
    static let domains: Set<String> = ["domain", "domain of definition", "domain of f", "dom", "restriction", "restrictions", "excluded values", "excluded value", "excluded", "defined for", "is defined for", "valid for", "definition set"]
    /// Labels that say nothing about how a line follows.
    static let labels: Set<String> = ["critical values", "critical points", "critical numbers", "critical value", "critical point", "boundary points", "boundary values", "boundary", "boundaries", "endpoints", "zeros", "roots", "solution set", "interval notation", "in interval notation",
                                      "set notation", "interval", "case", "cases"]
    /// `\text{Case 1: }x > 0`, also in other languages.
    static let caseNames: Set<String> = ["case", "fall", "cas", "caso", "geval", "przypadek", "tilfelle"]
    /// `case`, `second case`, `zweiter Fall`
    static func isCaseName(_ text: String) -> Bool {
        let words = text.split(separator: " ").map(String.init)
        guard let last = words.last, caseNames.contains(last) else { return false }
        return words.count == 1 || words.count == 2 && ordinals.contains(words[0])
    }
    /// The length of `2nd ` in `2nd case`.
    static func ordinalBeforeCase(_ text: String) -> Int {
        guard text.first?.isNumber == true, let range = text.range(of: "^[0-9]\\p{L}{1,3} +", options: .regularExpression), let name = text[range.upperBound...].split(whereSeparator: { !$0.isLetter }).first, caseNames.contains(name.lowercased()) else { return 0 }
        return text[range].utf8.count
    }
    private static let ordinals: Set<String> = ["first", "second", "third", "erster", "zweiter", "dritter", "premier", "deuxième", "troisième", "primer", "primo", "segundo", "secondo"]
    /// In front of a part of the numbers that is looked at on its own: `\text{if } x > 0`.
    static let cases: Set<String> = caseNames.union(["if", "for", "when", "provided", "as long as", "assume", "assuming", "suppose", "für", "falls", "wenn", "pour", "para"])

    enum Verdict { case noSolution, allReals, undefined }

    /// "No solution" in other languages
    static let foreignNone = ["keine lösung", "keine reelle", "pas de solution", "aucune solution", "sin solución", "no tiene solución", "nessuna soluzione"]

    static func verdict(_ text: String) -> Verdict? {
        // `contradiction, no real solution exists`
        if ["no solution", "no real solution", "no real root", "no real zero"].contains(where: text.contains) || foreignNone.contains(where: text.contains) { return .noSolution }
        if ["infinitely many solutions", "true for all", "true for every", "holds for all", "all real numbers", "every real number", "any real number"].contains(where: text.contains) { return .allReals }
        let words = text.filter { $0 != " " }
        switch words {
        case "nosolution", "nosolutions", "norealsolution", "norealsolutions", "norealroots", "norealroot", "noroots", "nozeros", "nozeroes", "noxintercepts", "noxintercept", "nosol", "nosoln", "nosolns", "none", "nevertrue", "noxexists", "norealx", "nosolutionexists", "hasnosolution",
             "inconsistent", "novalues", "impossible", "norealnumbers", "notsolvable", "unsolvable", "cannotbesolved", "cantbesolved", "nichtlösbar", "unlösbar":
            return .noSolution
        case "allrealnumbers", "allreals", "allreal", "alwaystrue", "infinitelymanysolutions", "infinitesolutions", "allx", "allvalues", "anyrealnumber", "trueforall", "trueforallx", "allvaluesofx", "infinitelymany", "identity":
            return .allReals
        case "undefined", "dne", "doesnotexist", "diverges", "divergent", "notdefined", "limitdoesnotexist", "undef", "isundefined", "isnotdefined", "indeterminate", "isindeterminate", "indeterminateform", "anindeterminateform", "isanindeterminateform", "unbestimmt", "unbestimmterausdruck", "doesntexist", "existiertnicht", "nichtdefiniert", "istnichtdefiniert", "undefiniert", "istundefiniert", "nichtmöglich", "notpossible", "isnotpossible", "cannotbedone", "error", "matherror", "domainerror":
            return .undefined
        default: return nil
        }
    }

    /// "Indeterminate" is said about a form such as `\frac{0}{0}`, not about the limit.
    static func namesForm(_ latex: String) -> Bool { latex.contains("ndetermin") || latex.contains("nbestimmt") }

    /// Endings such as `cm`, which the checker leaves out.
    static let units: Set<String> = [
        "mm", "cm", "m", "km", "in", "ft", "yd", "mi", "mg", "g", "kg", "lb", "oz", "s", "sec", "secs", "seconds", "second", "min", "mins", "minutes", "h", "hr", "hrs", "hours", "days", "years", "ml", "l", "n", "j", "w", "kw", "v",
        "a", "pa", "kpa", "hz", "mol", "k", "c", "f", "rad", "radians", "units", "unit", "fe", "ve", "le", "flächeneinheiten", "volumeneinheiten", "längeneinheiten", "units squared", "units cubed", "square units", "cubic units", "cm squared", "metres", "meters", "metre", "meter", "apples", "ms", "mph", "kmh", "ohm", "ohms", "people",
        "dollars", "cents", "percent", "joules", "newtons", "watts", "volts", "amps", "litres", "liters", "inches", "feet", "miles", "degrees celsius", "kr", "zł", "kč",
        "person", "persons", "students", "children", "guests", "pieces", "items", "tickets", "bottles", "boxes", "stück", "stk", "personen", "leute", "kinder", "schüler", "schülerinnen", "gäste", "karten", "flaschen", "packungen", "äpfel", "brötchen",
    ]
}
