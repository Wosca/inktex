import Foundation

/// Reasons not to believe in a slip that was only found by trying other signs, numbers and indices.
extension Judge {
    /// `m_{1}-m_{1}`, `\frac{p_{2}}{p_{2}}`, `\int_{a}^{a}` or `x = x`: a corrected line that says nothing was never meant.
    func isHollow(_ new: Line, than old: Line?) -> Bool {
        let count = hollowParts(new)
        return count > 0 && count > (old.map(hollowParts) ?? 0) || new.steps.contains { $0.claim.chains.contains(where: isSwapped) }
    }

    private func hollowParts(_ line: Line) -> Int {
        var count = 0
        for claim in line.steps.map(\.claim) {
            for chain in claim.chains where chain.sides.count == chain.exprs.count {
                count += zip(chain.exprs, chain.exprs.dropFirst()).filter { $0 == $1 && !$0.variables.isEmpty }.count
            }
            for e in claim.exprs { e.visit { if isEmpty($0) { count += 1 } } }
        }
        return count
    }

    private func isEmpty(_ e: Expr) -> Bool {
        func isMore(_ e: Expr) -> Bool { !e.variables.isEmpty || e.hasDecimals || e.contains { if case .constant = $0 { return true } else { return false } } }
        switch e {
        case .sum(let all): return all.count > 1 && isMore(e) && !e.usesCalculus && algebra.form(e)?.isZero == true
        case .quotient(let a, let b): return a == b && isMore(a)
        case .integral(_, _, let from?, let to?): return from == to
        case .power(let a, let n): return a.isOne && !n.variables.isEmpty
        default: return false
        }
    }

    /// `xy = yx`, `IpI^{-1} = p`: with letters that are numbers this is always so. Who writes `xy = -yx` thinks of other things than numbers.
    private func isSwapped(_ chain: Chain) -> Bool {
        guard chain.isEquation, chain.exprs.count == 2, let a = plainFactors(chain.exprs[0]), let b = plainFactors(chain.exprs[1]), a.count + b.count > 3 else { return false }
        func total(_ all: [(String, Int)]) -> [String: Int] { all.reduce(into: [:]) { $0[$1.0, default: 0] += $1.1 }.filter { $0.value != 0 } }
        return total(a) == total(b)
    }

    /// The letters of a product in which each one is written out: `x`, `y^{-1}`.
    private func plainFactors(_ e: Expr) -> [(String, Int)]? {
        var result: [(String, Int)] = []
        for factor in e.factors {
            if let name = factor.name { result.append((name, 1)); continue }
            guard case .power(let a, let n) = factor, let name = a.name, let k = n.rational, k.magnitude.isOne else { return nil }
            result.append((name, k.isNegative ? -1 : 1))
        }
        return result
    }
}

extension Chain {
    /// The same however it is written: `\frac1{k}` and `\frac{1}{k}`, or a part of it: `a = c` for `a = b = c`
    func isSame(as other: Chain) -> Bool {
        guard sides.count == exprs.count, other.sides.count == other.exprs.count else { return false }
        return exprs == other.exprs && relations == other.relations || other.exprs.count > 2 && (relations + other.relations).allSatisfy { $0 == .equal } && Set(exprs).count == exprs.count && exprs.allSatisfy(other.exprs.contains)
    }
}

/// What a line looks like when its letters and signs are no plain numbers.
enum Notations {
    /// Operators, vectors by the side of their lengths, variations.
    private static let special = ["\\hat", "\\mathbf", "\\boldsymbol", "\\mathcal", "\\iota", "\\partial", "\\overline", "\\nabla", "\\otimes", "\\circ "]

    static func isSpecial(_ latex: String) -> Bool { special.contains(where: latex.contains) }

    /// `V_{L}(\omega)`: a value of a function that was read as a product.
    static func hasPlace(_ latex: String, _ names: Set<String>) -> Bool {
        names.contains { name in
            latex.components(separatedBy: "(\(name))").dropLast().contains { $0.last.map { $0.isLetter || $0 == "}" } == true }
        }
    }

    /// `\mathbf{p}` and `p`, `\Delta S` and `S`
    static func bare(_ name: String) -> String {
        var name = name
        for front in ["\\mathbf{", "\\vec{", "\\hat{", "\\boldsymbol{", "\\overline{", "\\bar{", "\\tilde{", "\\dot{"] where name.hasPrefix(front) && name.hasSuffix("}") { name = String(name.dropFirst(front.count).dropLast()) }
        for front in ["\\Delta", "\\delta", "\\mathrm{d}"] where name.hasPrefix(front) && name.count > front.count { name = name.dropFirst(front.count).trimmingCharacters(in: CharacterSet(charactersIn: " {}")) }
        return name
    }

    /// `f_{t}` and `f_{xx}`: derivatives of one function
    static func hasPartials(_ names: Set<String>) -> Bool {
        var found: [String: Int] = [:]
        for name in names {
            guard let at = name.range(of: "_{"), name.hasSuffix("}"), case let index = name[at.upperBound...].dropLast(), !index.isEmpty, index.allSatisfy("xyzt".contains) else { continue }
            found[String(name[..<at.lowerBound]), default: 0] += 1
        }
        return found.values.contains { $0 > 1 }
    }
}
