import Foundation

extension Finding {
    /// With `M=` in front of the corrected value.
    func naming(_ name: String) -> Finding {
        func named(_ value: String) -> String { value.contains("=") ? value : Printer.join(name + (value.hasPrefix(Relation.approximately.rawValue) ? "" : "="), value) }
        switch self {
        case .wrong(let mistake, let correction?, let follows): return .wrong(mistake, correction: named(correction), follows: follows)
        case .incomplete(let mistake, let correction?): return .incomplete(mistake, correction: named(correction))
        default: return self
        }
    }

    /// With the signs that the student uses.
    func written(in style: Style) -> Finding {
        func written(_ mistake: Mistake) -> Mistake {
            var mistake = mistake
            mistake.hint = style.written(mistake.hint)
            return mistake
        }
        switch self {
        case .silent, .correct(nil, _): return self
        case .correct(let note?, let follows): return .correct(note: style.written(note), follows: follows)
        case .incomplete(let mistake, let correction): return .incomplete(written(mistake), correction: correction.map(style.written))
        case .wrong(let mistake, let correction, let follows): return .wrong(written(mistake), correction: correction.map(style.written), follows: follows)
        }
    }
}

extension Derivation {
    /// `1234:12 = 102\text{ R }10` is finished as it is.
    static func hasRemainder(_ latex: String) -> Bool {
        latex.contains("{") && latex.range(of: #"\\(?:text|mathrm)\{ *(?:[Rr]|[Rr]est[eo]?|rem|remainder) *\}"#, options: .regularExpression) != nil
    }

    /// The end result in a simpler form, if there is one.
    func simplified() -> String? {
        // A^{-1}XA is not X.
        if letters.areMatrices, latex.contains(where: \.isUppercase) { return nil }
        // The numbers are counted in another unit than the one that was written.
        if units.conversion != nil || !reading.isDisjoint(with: [.unitsInSI, .unitsOfDay, .unitsSmall]) { return nil }
        // s = 100\text{ m} is 100\cdot\frac{18}{5} next to v = 72\text{ km/h} and t = 5\text{ s}.
        if !units.basis.isEmpty, let value = claim?.written.chain?.right?.expr, value.numbersInside.contains(where: { !latex.contains("\($0.top)") }) { return nil }
        // 8\cdot 3 becomes a remainder, not 24.
        if congruences != nil { return nil }
        if let claim, let chain = claim.written.chain, let name = chain.solvedName, !name.hasPrefix("\\text") && !name.hasPrefix("\\mathbf"), let value = chain.right?.expr {
            // = \frac{24}{2} in the line below A = \frac{1}{2}\cdot 6\cdot 4
            if let expression, expression.line > claim.line { return simpler(expression.written, than: earlier + sides) }
            // x = 2+3 = 5 ends with the second value.
            let last = expression.flatMap { $0.line == claim.line ? $0.written : nil } ?? value
            return simpler(last, than: sides).map { "\(name)=\($0)" }
        }
        guard claim == nil, let expression else { return nil }
        return simpler(expression.written, than: earlier + sides)
    }

    /// `known` is on the page already, so going back to it would undo a step.
    private func simpler(_ e: Expr, than known: [Expr]) -> String? {
        // 10\%: 5 is a line of a table.
        if e.unsigned.1.percentage != nil || e.factors.first?.percentage != nil && latex.contains(":") { return nil }
        if e.contains(where: \.isMixedNumber) { return Algebra().form(e)?.constant.map(\.mixed).flatMap { $0 == e ? nil : $0.latex } }
        guard !e.isRatio, !e.hasDecimals, !e.usesCalculus, !e.hasMatrix, !e.hasPlusMinus, !e.isComplex, e.size(limit: 60) < 60, !e.isFinalNumber else { return nil }
        let style = Style([e], above: [], texts: [latex]), algebra = Algebra(style: style)
        guard let f = algebra.form(e) else { return nil }
        let plain = algebra.expr(f)
        /// `\frac{12}{18}` and `\sqrt{48}` are where the student comes from.
        func isUnfinished(_ e: Expr) -> Bool { if case .root(let u, _) = e, u.int != nil { return plain != e } else { return e.isReducible } }
        guard plain != e, plain.size(limit: 60) < e.size(limit: 60) || e.isReducible || known.contains(where: isUnfinished), !plain.hasLongNumber, !known.contains(where: { !isUnfinished($0) && algebra.form($0) == f && ($0.size(limit: 60), $0.isFractional ? 1 : 0) <= (plain.size(limit: 60), plain.isFractional ? 1 : 0) }) else { return nil }
        if e.variables.isEmpty { return style.written(plain.latex) }
        // x^{x} is no better than e^{x\ln x}.
        if case .power(let a, let n) = plain, !a.variables.isEmpty, !n.variables.isEmpty { return nil }
        // Factored and expanded forms are both fine as they are.
        if e.isProductOfSums, plain.terms.count > 1 { return nil }
        // \frac{v-u}{a}+1 is no worse than \frac{v-u+a}{a}.
        if e.terms.count > 1, case .quotient(let top, _) = plain, top.terms.count >= e.terms.reduce(0, { count, term in if case .quotient(let top, _) = term.unsigned.1 { return count + top.terms.count } else { return count + 1 } }) { return nil }
        // C_{1}e^{-x}+C_{2}e^{-2x}
        if e.terms.count > 1, plain.isProductOfSums, plain.contains(where: { if case .power(.constant(.e), let n) = $0 { return !n.variables.isEmpty } else { return false } }) { return nil }
        guard plain.terms.count < e.terms.count || e.isReducible || e.terms.count == 1 && plain.size(limit: 60) * 2 <= e.size(limit: 60) else { return nil }
        return style.written(plain.latex)
    }
}

extension Expr {
    /// A number in a form that is meant to stay: `2^{3}\cdot 5`, `2\cdot 10^{9}`, `5^{2}`.
    var isFinalNumber: Bool {
        switch self {
        case .number, .decimal: return true
        case .negative(let a): return a.isFinalNumber
        case .power(let a, let n): return a.rational != nil && n.int.map { $0 > 1 || a == .number(10) } == true
        case .product(let all): return all.allSatisfy { $0.isFinalNumber } && all.contains { if case .power = $0 { return true } else { return false } }
        default: return false
        }
    }

    /// `\frac{10}{4}` and `\frac{4x}{6y}`
    fileprivate var isReducible: Bool {
        guard case .quotient(let a, let b) = unsigned.1, a.terms.count == 1, b.terms.count == 1 else { return false }
        let (p, q) = (a.unsigned.1.factors[0].int ?? 1, b.unsigned.1.factors[0].int ?? 1)
        return p != 0 && q > 1 && Residues.gcd(p, q) > 1
    }

    /// `(x-2)(x+2)`, `3(x+1)^{2}`
    var isProductOfSums: Bool {
        switch self {
        case .negative(let a): return a.isProductOfSums
        case .product(let all): return all.contains { $0.terms.count > 1 || $0.isProductOfSums }
        case .power(let a, let n): return a.terms.count > 1 && n.int ?? 0 > 1
        default: return false
        }
    }

    /// Nobody writes out 2^{100}.
    var hasLongNumber: Bool { contains { if case .number(let value) = $0 { return value.bitWidth > 26 } else { return false } } }
}
