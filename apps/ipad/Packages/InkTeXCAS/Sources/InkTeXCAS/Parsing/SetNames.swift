import Foundation

/// The names of solution sets, `L` and `L_{1}`, and lines in which sets are put together: `L = L_{1}\cup L_{2} = (-2, 4)`.
enum SetNames {
    private static let solutions: Set<String> = ["L", "S", "\\mathbb{L}", "\\mathbb{S}", "\\mathcal{L}", "\\mathcal{S}"], domains: Set<String> = ["D", "\\mathbb{D}", "\\mathcal{D}"], operations: Set<String> = ["\\cup", "\\cap", "\\setminus"]

    /// `L_{2}`: what one case or one condition gives.
    static func isPart(_ name: String) -> Bool {
        guard let start = name.range(of: "_{"), name.hasSuffix("}") else { return false }
        return solutions.contains(String(name[..<start.lowerBound])) && Int(name[start.upperBound...].dropLast()) != nil
    }

    /// `L_{1}` for the tokens of `\mathbb{L}_{1}`
    static func part(_ tokens: [String]) -> String? {
        guard tokens.count > 2, solutions.contains(tokens[0]), tokens[1] == "_", let index = Int(tokens[2...].filter { $0 != "{" && $0 != "}" }.joined()) else { return nil }
        return "L_{\(index)}"
    }

    /// The parts `L_{1}`, `L_{2}` and the one sign between them
    struct Joined: Equatable {
        var names: [String], isUnion: Bool
    }

    /// `L_{1}\cap L_{2}` in `L = L_{1}\cap L_{2} = \{1, 3\}`
    static func joined(_ tokens: [String]) -> Joined? {
        for side in LineParser.split(tokens, at: ["="]).map(\.tokens) {
            let signs = Set(side.filter(operations.contains)), names = LineParser.split(side, at: operations).map(\.tokens).compactMap { name in part(name).map { name[0] + $0.dropFirst() } }
            if names.count > 1, names.count == side.filter(operations.contains).count + 1, signs == ["\\cup"] || signs == ["\\cap"] { return Joined(names: names, isUnion: signs == ["\\cup"]) }
        }
        return nil
    }

    /// `[1, 4]\cap[3, 7] = [3, 4]` as two steps. Names that are joined say nothing that could be checked.
    static func apart(_ tokens: [String]) -> [String]? {
        guard tokens.contains("="), tokens.contains(where: operations.contains) else { return nil }
        var sides = LineParser.split(tokens, at: ["="]).map(\.tokens), name: [String] = []
        if let first = sides.first, let own = names(first) { (name, sides) = (own, Array(sides.dropFirst())) }
        sides.removeAll { names($0) != nil || isMixed($0) }
        guard !sides.isEmpty, sides.allSatisfy(isSet), !name.isEmpty || sides.contains(where: { $0.contains(where: operations.contains) }) else { return nil }
        return Array(sides.map { name.isEmpty ? $0 : name + ["="] + $0 }.joined(separator: ["\\Rightarrow"]))
    }

    /// The name for `L`, and `L` for `L_{1}\cup L_{2}`. `nil` if something else stands there.
    private static func names(_ tokens: [String]) -> [String]? {
        let all = LineParser.split(tokens, at: operations).map(\.tokens)
        guard all.allSatisfy({ part in part.first.map { solutions.contains($0) || domains.contains($0) } == true && (part.count == 1 || part[1] == "_") }) else { return nil }
        return all.count > 1 ? [all[0][0]] : all[0]
    }

    /// `D\cap(-\infty, 10)`
    private static func isMixed(_ tokens: [String]) -> Bool {
        let all = LineParser.split(tokens, at: operations).map(\.tokens)
        return all.count > 1 && all.contains { names($0) != nil } && all.allSatisfy { names($0) != nil || isSet($0) }
    }

    private static func isSet(_ tokens: [String]) -> Bool {
        guard let first = tokens.first, let last = tokens.last else { return false }
        return (first.hasPrefix("\\mathbb{") || ["(", "[", "\\{", "\\rbrack", "\\emptyset"].contains(first)) && (last.hasPrefix("\\mathbb{") || [")", "]", "\\}", "\\lbrack", "\\emptyset"].contains(last))
    }
}
