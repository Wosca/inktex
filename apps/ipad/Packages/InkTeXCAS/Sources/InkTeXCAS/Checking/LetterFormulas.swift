import Foundation

/// Formulas that everybody writes with the same letters, and what gets mixed up in them: `A = 2\pi r`, `v = \frac{t}{s}`, `c^{2} = a^{2}+b^{2}+2ab\cos\gamma`.
private struct LetterFormula {
    var name: String
    var right: String
    var slips: [(way: String, kind: MistakeKind, hint: String)]
    /// Letters that must not stand on the page, because the formula could be about something else with them.
    var others: Set<String> = []

    static let circles = [
        LetterFormula(name: "A", right: "\\pi r^{2}", slips: [
            ("2\\pi r", .coefficient, "This is the formula for the circumference. The area is $\\pi r^{2}$."), ("\\pi r", .coefficient, "An area needs the square of the radius: $A=\\pi r^{2}$.")
        ], others: ["h", "s"]),
        LetterFormula(name: "A", right: "\\frac{\\pi d^{2}}{4}", slips: [("\\pi d^{2}", .coefficient, "The formula $\\pi r^{2}$ needs the radius, and that is half of $d$.")], others: ["h", "s"]),
        LetterFormula(name: "V", right: "\\frac{4}{3}\\pi r^{3}", slips: [("\\frac{4}{3}\\pi r^{2}", .coefficient, "A volume needs three lengths: $V=\\frac{4}{3}\\pi r^{3}$.")], others: ["h"]),
        LetterFormula(name: "V", right: "\\pi r^{2}h", slips: [("2\\pi rh", .coefficient, "This is the curved surface. The volume is $\\pi r^{2}h$."), ("\\pi rh", .coefficient, "The circle at the bottom has the area $\\pi r^{2}$: square the radius.")]),
        LetterFormula(name: "V", right: "\\frac{\\pi d^{2}}{4}h", slips: [("\\pi d^{2}h", .coefficient, "The circle at the bottom has the area $\\pi r^{2}$, and $r$ is half of $d$.")]),
    ] + ["U", "C"].flatMap { name in [
        LetterFormula(name: name, right: "2\\pi r", slips: [("\\pi r^{2}", .coefficient, "This is the formula for the area. The circumference is $2\\pi r$."), ("\\pi r", .coefficient, "The circumference is $2\\pi r$: the factor $2$ is missing.")]),
        LetterFormula(name: name, right: "\\pi d", slips: [("2\\pi d", .coefficient, "The circumference is $\\pi d$ or $2\\pi r$, not both together."), ("\\pi d^{2}", .coefficient, "The circumference is $\\pi d$, without a square.")]),
    ] }

    static let boxes = [
        LetterFormula(name: "U", right: "2a+2b", slips: [("ab", .coefficient, "This is the formula for the area. The perimeter adds the sides: $2a+2b$.")]),
        LetterFormula(name: "A", right: "ab", slips: [("2a+2b", .coefficient, "This is the formula for the perimeter. The area is $a\\cdot b$.")]),
        LetterFormula(name: "V", right: "a^{3}", slips: [("6a^{2}", .coefficient, "This is the formula for the surface. The volume of a cube is $a^{3}$.")], others: ["b", "h"]),
        LetterFormula(name: "O", right: "6a^{2}", slips: [("a^{3}", .coefficient, "This is the formula for the volume. The six faces together have $6a^{2}$.")], others: ["b", "h"]),
    ]

    /// `x = yz` with `y = \frac{x}{z}` and `z = \frac{x}{y}`
    static let products = [("s", "v", "t"), ("U", "R", "I"), ("m", "\\rho", "V"), ("F", "m", "a")].flatMap { x, y, z -> [LetterFormula] in
        let rule = "$\(x)=\(y)\\cdot \(z)$"
        func part(_ a: String, _ b: String) -> LetterFormula {
            LetterFormula(name: a, right: "\\frac{\(x)}{\(b)}", slips: [("\\frac{\(b)}{\(x)}", .invertedWrongFraction, "This is upside down. From \(rule) it follows that $\(a)=\\frac{\(x)}{\(b)}$."), ("\(x)\\cdot \(b)", .wrongInverse, "From \(rule) it follows that $\(a)=\\frac{\(x)}{\(b)}$: divide.")])
        }
        return [
            LetterFormula(name: x, right: "\(y)\\cdot \(z)", slips: [("\\frac{\(y)}{\(z)}", .wrongInverse, "Here \(rule): multiply."), ("\\frac{\(z)}{\(y)}", .wrongInverse, "Here \(rule): multiply.")]), part(y, z), part(z, y)
        ]
    }

    static let triangles = [("a", "\\alpha", "b", "\\beta", "c"), ("a", "\\alpha", "c", "\\gamma", "b"), ("b", "\\beta", "c", "\\gamma", "a"), ("b", "\\beta", "a", "\\alpha", "c"), ("c", "\\gamma", "a", "\\alpha", "b"), ("c", "\\gamma", "b", "\\beta", "a")].flatMap { x, p, y, q, z -> [LetterFormula] in
        let square = "\(y)^{2}+\(z)^{2}-2\(y)\(z)\\cos\(p)", sum = "\(y)^{2}+\(z)^{2}+2\(y)\(z)\\cos\(p)", single = "\(y)^{2}+\(z)^{2}-\(y)\(z)\\cos\(p)"
        let minus = "The law of cosines has a minus: $\(x)^{2}=\(square)$.", twice = "The last product counts twice: $\(x)^{2}=\(square)$."
        let pythagoras = "Without a right angle between $\(y)$ and $\(z)$ the law of cosines is needed: $\(x)^{2}=\(square)$."
        return [
            LetterFormula(name: "\(x)^{2}", right: square, slips: [(sum, .wrongSign, minus), (single, .coefficient, twice), ("\(y)^{2}+\(z)^{2}", .missingTerm, pythagoras)]),
            LetterFormula(name: x, right: "\\sqrt{\(square)}", slips: [("\\sqrt{\(sum)}", .wrongSign, minus), ("\\sqrt{\(single)}", .coefficient, twice), ("\\sqrt{\(y)^{2}+\(z)^{2}}", .missingTerm, pythagoras), (square, .wrongInverse, "This is $\(x)^{2}$. The root is still missing.")]),
            LetterFormula(name: x, right: "\\frac{\(y)\\sin\(p)}{\\sin\(q)}", slips: [
                ("\\frac{\(y)\\sin\(q)}{\\sin\(p)}", .invertedWrongFraction, "The sines are upside down: $\\frac{\(x)}{\\sin\(p)}=\\frac{\(y)}{\\sin\(q)}$."), ("\\frac{\(y)\(p)}{\(q)}", .trigValue, "The sides go with the sines of the angles, not with the angles: $\\frac{\(x)}{\\sin\(p)}=\\frac{\(y)}{\\sin\(q)}$.")
            ])
        ]
    }

    static let all = Dictionary(grouping: circles + boxes + products + triangles, by: \.name)
}

extension Judge {
    /// `\gamma = 80^{\circ}` for `\alpha = 30^{\circ}` and `\beta = 70^{\circ}`
    func thirdAngle(_ chain: Chain, _ before: Derivation) -> [KnownValue] {
        let names = ["\\alpha", "\\beta", "\\gamma"]
        guard let name = chain.left?.expr.name, names.contains(name), case let others = names.filter({ $0 != name }).compactMap({ before.scope.values[$0] ?? before.found[$0] }), others.count == 2, others.allSatisfy({ if case .degrees = $0 { return true } else { return false } }) else { return [] }
        return [KnownValue(right: .degrees(180) - others[0] - others[1], isGuess: true)]
    }

    func letterFormula(_ chain: Chain, _ before: Derivation) -> Finding? {
        guard let left = chain.left, let rules = LetterFormula.all[left.expr.latex], before.scope.functions.isEmpty, left.expr.name.flatMap({ before.scope.values[$0] })?.variables.isEmpty != false, case let written = chain.exprs[1], written.steps > 0, !written.hasMatrix, !written.isComplex, !written.hasPlusMinus, chain.relations.allSatisfy(\.claimsEquality) else { return nil }
        let values = before.scope.values.merging(before.found) { a, _ in a }.filter { $0.value.variables.isEmpty && !$0.value.hasMatrix && !$0.value.hasPlusMinus && $0.value.number().isFinite }
        func parsed(_ way: String) -> Expr? {
            var seen: Reading = []
            return Lexer.tokens(way).flatMap { try? ExpressionParser.parse($0, seen: &seen) }
        }
        func isNear(_ a: Double, _ b: Double) -> Bool { abs(a - b) <= 1e-9 * max(1, abs(a)) }
        for rule in rules where rule.others.isDisjoint(with: values.keys) {
            guard let right = parsed(rule.right), right.variables.isSubset(of: values.keys), case let exact = right.replacing(values), exact.number().isFinite, !isNear(written.replacing(values).number(), exact.number()) else { continue }
            for slip in rule.slips {
                guard let way = parsed(slip.way), way.variables.isSubset(of: values.keys), case let put = way.replacing(values), isNear(written.replacing(values).number(), put.number()) else { continue }
                // 2\pi\cdot 4 is worth as much as \frac{1}{2}\pi\cdot 4^{2}.
                guard written.variables.isEmpty ? written.hasTrigonometry || written.plainNumbers.isSubset(of: put.partValues) : algebra.form(written - way).map(\.isZero) == true else { continue }
                let value = tidy(exact), number = exact.number(), isLong = value.steps > 4 || value.hasLongNumber || exact.hasDecimals
                return .wrong(Mistake(slip.kind, slip.hint, weight: 7), correction: "\(left.latex)=\(right.latex)" + (isLong ? "\\approx \(Difference.text(number, significant: 4))" : "=\(value.latex)"))
            }
        }
        return nil
    }
}

private extension Expr {
    /// The numbers that stand in it, without those inside of a fraction
    var plainNumbers: Set<Double> {
        var all: Set<Double> = []
        visit { if $0.variables.isEmpty, $0.steps == 0, case let value = $0.number(), value.isFinite { all.insert(abs(value)) } }
        return all
    }

    /// `7`, `49` and `98` for `2\cdot 7^{2}`
    var partValues: Set<Double> {
        var all = plainNumbers
        visit { if $0.variables.isEmpty, case let value = $0.number(), value.isFinite { all.insert(abs(value)) } }
        return all
    }
}
