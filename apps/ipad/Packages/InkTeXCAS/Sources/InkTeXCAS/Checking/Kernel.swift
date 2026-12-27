import Foundation

/// Equations in which the unknown only stands inside of one function, such as `2\sin^{2}x-\sin x = 1`. They are solved for `\sin x` first, like equations in a letter.
extension Judge {
    private static let letter = "\\varsigma"

    /// Both claims with a letter for the one function of `x` in them, and that function.
    private func kernel(_ old: Claim, _ new: Claim, _ x: String) -> (old: Claim, new: Claim, part: Expr)? {
        var part: Expr?, powers: [Expr] = []
        for e in old.exprs + new.exprs {
            e.visit { node in
                guard node.depends(on: x) else { return }
                switch node {
                case .function(let name, _) where name.isTrigonometric: part = part ?? node
                // \ln^{2}x-\ln x = 2
                case .power(.function(let name, let u), .number) where name == .ln || name == .log: part = part ?? .function(name, u)
                case .power(.log(let base, let u), .number): part = part ?? .log(base: base, u)
                case .power(let base, _) where !base.depends(on: x): if !powers.contains(node) { powers.append(node) }
                default: break
                }
            }
        }
        /// `2` for `e^{2x}` if the function is `e^{x}`, and for `4^{x}` if it is `2^{x}`
        func count(_ power: Expr, of unit: Expr) -> Int? {
            guard case .power(let a, let n) = power, case .power(let b, let m) = unit else { return nil }
            if n == m, let a = a.rational, let b = b.rational { return (1...6).first { b.raised(to: $0) == a } }
            guard a == b, let p = algebra.form(n), let q = algebra.form(m), !q.isZero, let k = (try? algebra.divide(p, q))?.constant, k.isInteger, k >= .one else { return nil }
            return Expr(k).int
        }
        var others: [(Expr, Int)] = []
        // An equation in e^{x} has several powers of it, but 2^{3x} = 32 after 2^{x}\cdot 2^{3} = 32 is a slip with the exponents.
        if powers.count > 1, powers.filter({ power in old.exprs.contains { $0.contains(where: { $0 == power }) } }).count < 2 { return nil }
        if part == nil, let unit = powers.first(where: { unit in powers.allSatisfy { count($0, of: unit) != nil } }) {
            part = unit
            others = powers.compactMap { power in power == unit ? nil : count(power, of: unit).map { (power, $0) } }
        }
        guard let part else { return nil }
        func named(_ e: Expr) -> Expr { others.reduce(e.replacing(part: part, with: .variable(Self.letter))) { $0.replacing(part: $1.0, with: .power(.variable(Self.letter), Expr($1.1))) } }
        let (a, b) = (old.map(named), new.map(named))
        return a.variables == [Self.letter] && b.variables == [Self.letter] ? (a, b, part) : nil
    }

    /// How the values of the function in both lines relate.
    func kernelFit(_ old: Claim, _ new: Claim, _ x: String) -> Fit? { kernel(old, new, x).map { fit($0.old, $0.new) } }

    /// `\sin x = -\frac{1}{2}` after `(2\sin x-1)(\sin x-1) = 0`: a slip on the way to the values of the function.
    mutating func kernelSlip(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard !isSolved(new), let x = single(current.written), single(new) == x, let (a, b, part) = kernel(current.written, new, x), isSolved(b) || b.chains.contains(where: { $0.isEquation }) else { return nil }
        // \sin x = \frac{1}{2} below \sin x = 1 with nothing before it is the next one of a list, like x = 3 below x = 2.
        if current.written == state.origin, isSolved(a), isSolved(b), let p = a.chain?.right?.expr, let q = b.chain?.right?.expr, p.steps == 0, abs(number(p)) != abs(number(q)), fit(a, b) == .different { return fresh(new, current) }
        // \sin x = \frac{1\pm\sqrt{-7}}{4}
        let isNowhere = isSolved(b) && b.exprs.contains { $0.variables.isEmpty && !number($0).isFinite } && !current.written.exprs.contains(where: \.isComplex)
        guard isNowhere || fit(a, b) == .different, case let found = formulaSlip(a, b) ?? explain(a, b), found?.mistake.weight ?? 0 >= 3 || isSolved(b) else { return nil }
        let right = current.truth ?? current.written
        func plain(_ text: String) -> String { Self.named(text, part) }
        let named = found?.mistake.weight ?? 0 >= 3 || new.hasDecimals && [.arithmetic, .rounding].contains(found?.mistake.kind) ? found?.mistake : nil
        let mistake = named.map { Mistake($0.kind, plain($0.hint), weight: $0.weight) } ?? Mistake(.differentSolution, isSolved(b) && b.chain?.exprs.contains(where: \.hasPlusMinus) == false ? "This value of \(part.inline) does not solve the line above." : "These values of \(part.inline) do not solve the line above.")
        fail(new, current)
        return .wrong(mistake, correction: (isSolved(b) ? solutions(kernel(right, new, x)?.old ?? a, Self.letter, like: new.hasDecimals ? b : nil).map(plain) : nil) ?? found?.right.map { plain($0.latex) }, follows: current.fault)
    }

    /// `x-1 = 4` after `|x-1| = 3`: a wrong value for the brackets, if nothing else explains it.
    mutating func innerSlip(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard let chain = new.chain, chain.isEquation, let u = chain.left?.expr, let v = chain.right?.expr, v.variables.isEmpty, !v.isComplex, u.terms.count > 1 || u.factors.count > 1, single(new) == single(current.written), current.written.chain?.isEquation == true else { return nil }
        let a = current.written.map { $0.replacing(part: u, with: .variable(Self.letter)) }, b = Claim.chain(Chain(.variable(Self.letter), .equal, v))
        guard a.variables == [Self.letter], fit(a, b) == .different, let right = solutions(a, Self.letter) else { return nil }
        fail(new, current)
        return .wrong(Mistake(.differentSolution, "This value of \(u.inline) does not solve the line above."), correction: Self.named(right, u), follows: current.fault)
    }

    /// `\sin\beta = 0.803` after `\frac{\sin\beta}{5} = \frac{\sin 40^{\circ}}{4}`: the value of the function is rounded, not the angle.
    mutating func roundedKernel(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard new.exprs.contains(where: \.hasDecimals), !isSolved(new), let x = single(current.written), single(new) == x, let (a, b, _) = kernel(current.written, new, x), isSolved(b), fit(a, b) == .same else { return nil }
        advance(new, current)
        return .correct(follows: current.fault)
    }

    /// `s = \frac{1\pm\sqrt{1-8}}{4}` for `2s^{2}-s-1 = 0`
    private func formulaSlip(_ a: Claim, _ b: Claim) -> EquationDiagnosis.Found? {
        guard let chain = a.chain, case .values(let s, let values) = target(b).asValues, values.count == 1, let found = equations.formulaPart(values[0], chain, s), found.mistake.weight >= 3 else { return nil }
        return found
    }

    /// `\cos x = \frac{1}{2}` after `\cos^{2}x = \frac{1}{4}`: the other value of the function.
    func lostValue(_ new: Claim, _ current: Claim, _ x: String) -> (hint: String, correction: String?)? {
        guard let (a, b, part) = kernel(current, new, x), case .narrower(let lost) = fit(a, b), !lost.isEmpty else { return nil }
        func plain(_ text: String) -> String { Self.named(text, part) }
        let isDivided = !isSolved(b) && lost.contains { abs($0.value) < 1e-9 }
        return (plain(text(Self.letter, lost)) + (lost.count == 1 ? " also works." : " also work.") + (isDivided ? " It got lost when you divided by \(part.inline)." : ""), solutions(a, Self.letter).map(plain))
    }

    /// The function in place of the letter, in brackets before a power.
    private static func named(_ text: String, _ part: Expr) -> String {
        let name = part.latex
        var text = text
        // \cos^{2}x
        for n in 2...4 { text = text.replacingOccurrences(of: "\(letter)^{\(n)}", with: Expr.power(part, Expr(n)).latex) }
        text = text.replacingOccurrences(of: letter + "^", with: "\\left(\(name)\\right)^")
        // 8\cdot 2^{x}
        if name.first?.isNumber == true { for digit in 0...9 { text = text.replacingOccurrences(of: "\(digit)\(letter)", with: "\(digit)\\cdot \(letter)") } }
        for sign in ["$", "=", "+", "-", "\\right"] { text = text.replacingOccurrences(of: letter + sign, with: name + sign) }
        return text.replacingOccurrences(of: letter, with: name + " ")
    }
}
