import Foundation

/// Vectors written with unit vectors, `2\vec i+3\vec j-\vec k`, which are worked with as columns.
struct UnitVectors: Equatable {
    /// `\vec{i}`, `\vec{j}` and `\vec{k}` as the page writes them
    private(set) var names: [String]
    /// Two in the plane, three as soon as `\vec{k}` comes up
    var count = 2
    private var forms: [Set<String>]
    /// Letters such as `\hat{x}` may also stand for other things than directions.
    private let isSure: Bool

    private static let families: [(forms: [[String]], isSure: Bool)] = ["\\vec", "\\hat", "\\mathbf", "\\widehat"].flatMap { mark -> [([[String]], Bool)] in
        [([["\(mark){i}", "\(mark){\\imath}"], ["\(mark){j}", "\(mark){\\jmath}"], ["\(mark){k}"]], true), ([["\(mark){e}_{1}", "\(mark){e}_{x}"], ["\(mark){e}_{2}", "\(mark){e}_{y}"], ["\(mark){e}_{3}", "\(mark){e}_{z}"]], true)]
            + (mark == "\\hat" ? [([["\\hat{x}"], ["\\hat{y}"], ["\\hat{z}"]], false)] : [])
    }

    /// `nil` unless a line has at least two of them.
    init?(_ names: Set<String>) {
        guard names.count > 1, let family = Self.families.first(where: { $0.forms.filter { !names.isDisjoint(with: $0) }.count > 1 }) else { return nil }
        (self.names, forms, isSure) = (family.forms.map { form in form.first(where: names.contains) ?? form[0] }, family.forms.map { Set($0) }, family.isSure)
    }

    func isInSpace(_ names: Set<String>) -> Bool { !names.isDisjoint(with: forms[2]) }

    /// `\hat{i}`, but not `\hat{p}`
    static func isHat(_ name: String) -> Bool { name.hasPrefix("\\hat{") && name.utf8.count == 7 && "ijkxyz".contains(name[name.index(name.startIndex, offsetBy: 5)]) }

    /// The line with columns in place of unit vectors. Where something is differentiated they stay as they are.
    func columns(_ claim: Claim) -> Claim {
        let exprs = claim.exprs, all = forms.reduce(into: Set<String>()) { $0.formUnion($1) }
        guard !exprs.variables.isDisjoint(with: all), !exprs.contains(where: { $0.usesCalculus || $0.hasOpenPart }), exprs.variables.isDisjoint(with: ["x", "y", "z", "t", "r", "\\theta", "\\nabla"]) else { return claim }
        // \hat{y} = 2\hat{x}+3
        if !isSure, exprs.contains(where: { $0.name.map(all.contains) == true }) || claim.chain?.left?.expr.hasVectorLetters != true { return claim }
        return claim.map(column)
    }

    private func column(_ e: Expr) -> Expr {
        if let parts = parts(e) { return parts.allSatisfy(\.isZero) ? e : .matrix(parts.map { [$0] }) }
        // \begin{vmatrix}\vec i&\vec j&\vec k\\1&2&3\\4&5&6\end{vmatrix}
        if case .determinant(.matrix(let rows)) = e, rows.count == 3, rows.allSatisfy({ $0.count == 3 }), rows[0].enumerated().allSatisfy({ k, entry in entry.name.map(forms[k].contains) == true }) {
            return .cross(.matrix(rows[1].map { [$0] }), .matrix(rows[2].map { [$0] }))
        }
        return e.with(e.children.map(column))
    }

    /// What stands in front of each unit vector, or `nil` if `e` is no sum of multiples of them.
    private func parts(_ e: Expr) -> [Expr]? {
        switch e {
        case .variable(let name): return forms.firstIndex { $0.contains(name) }.map { k in (0..<count).map { $0 == k ? .one : .zero } }
        case .negative(let a): return parts(a)?.map { $0.isZero ? $0 : $0.negated }
        case .quotient(let a, let b): return hasUnits(b) ? nil : parts(a)?.map { $0.isZero ? $0 : .quotient($0, b) }
        case .product(let all):
            let units = all.filter(hasUnits), others = all.filter { !hasUnits($0) }
            guard units.count == 1, let inner = parts(units[0]) else { return nil }
            return inner.map { $0.isZero ? $0 : $0.isOne && others.count == 1 ? others[0] : $0.isOne ? .product(others) : .product(others + [$0]) }
        case .sum(let all):
            let terms = all.compactMap(parts)
            guard terms.count == all.count else { return nil }
            return (0..<count).map { k in
                let own = terms.map { $0[k] }.filter { !$0.isZero }
                return own.isEmpty ? .zero : own.count == 1 ? own[0] : .sum(own)
            }
        default: return nil
        }
    }

    private func hasUnits(_ e: Expr) -> Bool { e.variables.contains { name in forms.contains { $0.contains(name) } } }

    /// A text of ours with `5\vec{i}-\vec{k}` for `\begin{pmatrix}5\\0\\-1\end{pmatrix}`
    func written(_ text: String) -> String {
        var result = "", rest = text[...]
        while let start = rest.range(of: "\\begin{pmatrix}"), let end = rest.range(of: "\\end{pmatrix}"), start.upperBound <= end.lowerBound {
            let entries = rest[start.upperBound..<end.lowerBound].components(separatedBy: "\\\\")
            result += rest[..<start.lowerBound]
            result += entries.count <= 3 && !entries.joined().contains("&") ? sum(entries) : String(rest[start.lowerBound..<end.upperBound])
            rest = rest[end.upperBound...]
        }
        return result + rest
    }

    private func sum(_ entries: [String]) -> String {
        var result = ""
        for (entry, name) in zip(entries, names) where entry != "0" {
            let isLong = entry.dropFirst().contains { $0 == "+" || $0 == "-" } && !entry.contains("{")
            let term = isLong ? "\\left(\(entry)\\right)" : entry == "1" ? "" : entry == "-1" ? "-" : entry
            result += (result.isEmpty || term.hasPrefix("-") ? "" : "+") + term + name
        }
        return result.isEmpty ? "0" : result
    }
}
