import Foundation

/// Swift port of `inkforge.tokenizer.InkForgeTokenizer` (encode only): LaTeX + `\text{...}` -> token ids.
struct InkForgeTokenizer {
    let tokens: [String]
    let spellFunctions: String?
    let padId: Int, bosId: Int, eosId: Int, unkId: Int
    private let tokenToId: [String: Int]

    init(tokens: [String], spellFunctions: String?, padId: Int = 0, bosId: Int = 1, eosId: Int = 2, unkId: Int = 3) {
        self.tokens = tokens
        self.spellFunctions = spellFunctions
        self.padId = padId
        self.bosId = bosId
        self.eosId = eosId
        self.unkId = unkId
        var map: [String: Int] = [:]
        for (i, t) in tokens.enumerated() where map[t] == nil { map[t] = i }
        tokenToId = map
    }

    private static let aliasMap: [String: String] = [
        "\\le": "\\leq", "\\ge": "\\geq", "\\ne": "\\neq", "\\to": "\\rightarrow", "\\dfrac": "\\frac",
        "\\tfrac": "\\frac", "\\cdotp": "\\cdot", "\\vert": "|", "\\lbrack": "[", "\\rbrack": "]",
        "\\mbox": "\\text", "\\operatorname": "\\text", "\\textrm": "\\text",
    ]
    private static let dropTokens: Set<String> = [
        "\\left", "\\right", "\\limits", "\\nolimits", "\\displaystyle", "\\textstyle",
        "\\,", "\\;", "\\:", "\\!", "\\quad", "\\qquad",
    ]
    static let spelledFunctions: Set<String> = Set(
        ("\\sin \\cos \\tan \\cot \\sec \\csc \\sinh \\cosh \\tanh \\arcsin \\arccos \\arctan \\log \\ln \\exp "
            + "\\det \\max \\min \\lim \\sup \\inf \\dim \\ker \\gcd \\arg \\deg \\Pr").split(separator: " ").map(String.init))

    /// `tokenize_inkforge`.
    static func tokenizeRaw(_ latex: String) -> [String] {
        let s = Array(latex.trimmingCharacters(in: .whitespacesAndNewlines))
        guard !s.isEmpty else { return [] }
        var tokens: [String] = []
        var i = 0
        var inText = 0
        var pendingText = false
        while i < s.count {
            let ch = s[i]
            if ch.isWhitespace {
                if inText > 0, tokens.last != "<SPACE>" { tokens.append("<SPACE>") }
                i += 1
                continue
            }
            if ch == "\\" {
                var j = i + 1
                var cmd: String
                if j < s.count {
                    if s[j].isLetter && s[j].isASCII {
                        while j < s.count && s[j].isLetter && s[j].isASCII { j += 1 }
                        cmd = String(s[i..<j])
                    } else {
                        cmd = String(s[i...j])
                        j += 1
                    }
                } else {
                    cmd = "\\"
                }
                i = j
                if dropTokens.contains(cmd) { continue }
                cmd = aliasMap[cmd] ?? cmd
                if cmd == "\\text" { pendingText = true }
                tokens.append(cmd)
                continue
            }
            if ch == "{" {
                if pendingText {
                    inText = 1
                    pendingText = false
                } else if inText > 0 {
                    inText += 1
                }
                tokens.append("{")
                i += 1
                continue
            }
            if ch == "}" {
                if inText > 0 {
                    inText -= 1
                    if tokens.last == "<SPACE>" { tokens.removeLast() }
                }
                tokens.append("}")
                i += 1
                continue
            }
            pendingText = false
            tokens.append(String(ch))
            i += 1
        }
        // x^{2} -> x^2 for single-token groups after ^ or _
        var out: [String] = []
        var k = 0
        while k < tokens.count {
            if (tokens[k] == "^" || tokens[k] == "_"), k + 3 < tokens.count, tokens[k + 1] == "{", tokens[k + 3] == "}",
               !["{", "}", "<SPACE>"].contains(tokens[k + 2]) {
                out.append(tokens[k])
                out.append(tokens[k + 2])
                k += 4
                continue
            }
            out.append(tokens[k])
            k += 1
        }
        return out
    }

    func tokenize(_ latex: String) -> [String] {
        let raw = Self.tokenizeRaw(latex)
        guard let style = spellFunctions else { return raw }
        var out: [String] = []
        for t in raw {
            if !Self.spelledFunctions.contains(t) {
                out.append(t)
            } else if style == "plain" {
                out.append(contentsOf: t.dropFirst().map { String($0) })
            } else {
                out.append("\\mathrm")
                out.append("{")
                out.append(contentsOf: t.dropFirst().map { String($0) })
                out.append("}")
            }
        }
        return out
    }

    func encode(_ latex: String, maxLen: Int = 160) -> [Int] {
        let toks = tokenize(latex).prefix(max(1, maxLen - 2))
        return [bosId] + toks.map { tokenToId[$0] ?? unkId } + [eosId]
    }

    func hasUnknown(_ latex: String) -> Bool {
        tokenize(latex).contains { tokenToId[$0] == nil }
    }
}
