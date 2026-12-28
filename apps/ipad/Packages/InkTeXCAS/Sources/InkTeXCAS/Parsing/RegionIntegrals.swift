import Foundation

/// Integrals over a region or along a curve that has only a name: `\iint_{D}xy\,dA`, `\oint_{C}F\cdot dr`.
enum RegionIntegrals {
    private static let signs: Set<String> = ["\\iint", "\\iiint", "\\oint"]

    /// `\int_{0}^{1}\int_{0}^{x}xy\,dy\,dx` for `\iint_{D}xy\,dA = \int_{0}^{1}\int_{0}^{x}xy\,dy\,dx`: the work starts with the bounds.
    static func opened(_ tokens: [String]) -> [String] {
        guard tokens.count > 6, tokens.contains(where: { signs.contains($0) || $0 == "\\int" }), tokens.contains("=") else { return tokens }
        var sides: [[String]] = [[]], depth = 0
        for token in tokens {
            if ["{", "(", "["].contains(token) { depth += 1 } else if ["}", ")", "]"].contains(token) { depth -= 1 }
            if depth == 0, token == "=" { sides.append([]) } else { sides[sides.count - 1].append(token) }
        }
        let isOpen = sides.map(isRegion)
        guard isOpen.contains(true), !isOpen[sides.count - 1] else { return tokens }
        let kept = sides.indices.filter { i in !(isOpen[i] && sides[i + 1].contains("\\int")) }.map { sides[$0] }
        guard kept.count < sides.count, !kept.contains(where: isRegion) else { return tokens }
        return Array(kept.joined(separator: ["="]))
    }

    private static func isRegion(_ side: [String]) -> Bool {
        if !signs.isDisjoint(with: side) { return true }
        // \int_{C}, but not \int_{0}^{1}
        for i in side.indices.dropLast(2) where side[i] == "\\int" && side[i + 1] == "_" {
            let name = side[i + 2] == "{" ? side.dropFirst(i + 3).prefix { $0 != "}" } : side[(i + 2)...(i + 2)], end = i + 2 + (side[i + 2] == "{" ? name.count + 2 : 1)
            if name.count == 1, let first = name.first, ["C", "\\gamma", "\\Gamma", "S", "D", "R", "\\Omega"].contains(first), end >= side.count || side[end] != "^" { return true }
        }
        return false
    }
}
