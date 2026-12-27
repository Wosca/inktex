import Foundation

/// Slips with complex numbers: `|3+4i| = \sqrt{3^{2}-4^{2}}`, `(1+i)^{2} = 1+1`, `\frac{1}{2+i} = \frac{2-i}{4-1}`.
struct ComplexDiagnosis {
    let algebra: Algebra
    let budget: Budget

    /// `a` and `b` of `a+bi`
    private struct Parts {
        var re, im: Expr
        var conjugate: Expr { Self.whole(re, im.negated) }
        /// `a^{2}+b^{2}`
        var square: Expr { (re ^ 2) + (im ^ 2) }
        /// `a^{2}-b^{2}`
        var difference: Expr { (re ^ 2) - (im ^ 2) }

        static func whole(_ re: Expr, _ im: Expr) -> Expr { re + im * .i }
    }

    private func tidy(_ e: Expr) -> Expr { algebra.form(e).map(algebra.expr) ?? e }

    func split(_ e: Expr) -> (re: Expr, im: Expr)? { parts(e).map { ($0.re, $0.im) } }

    /// `nil` unless `e` comes down to `a+bi`, where letters other than `z` and `w` are real.
    private func parts(_ e: Expr) -> Parts? {
        guard !e.hasOpenPart, !e.variables.contains(where: { $0.first == "z" || $0.first == "w" }), let f = algebra.form(opened(e)), f.bottom.atoms.allSatisfy({ algebra.atom(.i) != $0 }) else { return nil }
        let all = f.top.coefficients(in: algebra.atom(.i))
        guard all.count <= 2, !f.top.atoms.contains(where: { algebra.atoms[$0].isComplex && algebra.atoms[$0] != .i }) else { return nil }
        func part(_ p: Poly) -> Expr { (try? algebra.divide(Fraction(p), Fraction(f.bottom))).map(algebra.expr) ?? .zero }
        return Parts(re: part(all[0]), im: all.count > 1 ? part(all[1]) : .zero)
    }

    /// `\sqrt{x^{2}+y^{2}}` for `|x+iy|`, and the parts of `\bar z`, `\operatorname{Re}` and `\operatorname{Im}` worked out
    func real(_ e: Expr) -> Expr {
        let open = opened(e)
        guard open.isComplex, let a = parts(open), a.im.isZero else { return open }
        return a.re
    }

    private func opened(_ e: Expr) -> Expr {
        e.map { node -> Expr in
            guard case .function(let name, let u) = node, let a = parts(u) else { return node }
            switch name {
            case .abs: return a.im.isZero ? node : .sqrt(a.square)
            case .re: return a.re
            case .im: return a.im
            case .conjugate: return a.conjugate
            default: return node
            }
        }
    }

    /// `nil` if the two may be equal after all, as with roots and logarithms, which have several values.
    func explain(_ old: Expr, _ new: Expr) -> Diagnosis? {
        var best: Mistake?
        walk(old, { $0 }, 0) { wrong, mistake in
            guard mistake.weight > best?.weight ?? 0, budget.check(), Compare.complex(wrong, new) == .equal else { return }
            best = mistake
        }
        // z-\bar z = 2y for 2yi
        if best == nil, !old.hasSeveralValues, !new.isZero, !old.isPolar, !new.isPolar, let a = parts(old), a.re.isZero || a.im.isZero {
            if Compare.complex(old, new * .i) == .equal { best = Mistake(.complexNumber, "The factor $i$ is missing.", weight: 6) }
            if new.isComplex, Compare.complex(old * .i, new) == .equal { best = Mistake(.complexNumber, "There is one factor $i$ too many.", weight: 6) }
        }
        let right = new.isPolar ? polar(old, like: new) : { $0 == old ? nil : tidy($0) }(real(old))
        if let best { return Diagnosis(mistake: best, correction: written(right, like: new), right: right) }
        guard old.variables.isEmpty, new.variables.isEmpty, !old.hasSeveralValues, !new.hasSeveralValues else { return nil }
        // 3i = 6 is an equation for some i.
        if !new.isComplex, old.isComplex, isWorked(old) { return nil }
        return Diagnosis(mistake: difference(old, new), correction: written(right, like: new), right: right, isExplained: false)
    }

    /// `60^{\circ}` where the student counts in degrees, and the polar form as it is.
    private func written(_ right: Expr?, like new: Expr) -> String? {
        if new.unsigned.1.isDegrees, let turn = right.flatMap({ algebra.form($0 / .pi)?.constant }) { return Expr.degrees(halfTurns: turn).latex }
        return new.isPolar ? right?.latex : nil
    }

    /// `3+4i`, with nothing left to do
    private func isWorked(_ e: Expr) -> Bool {
        !e.contains { node in
            switch node {
            case .power(let a, _): return a.isComplex
            case .product(let all): return all.filter(\.isComplex).count > 1
            case .quotient(_, let b): return b.isComplex
            case .function: return true
            default: return false
            }
        }
    }

    /// `2e^{\frac{i\pi}{3}}` or `2(\cos\frac{\pi}{3}+i\sin\frac{\pi}{3})`, whichever the student writes. `nil` if the angle has no short form.
    private func polar(_ e: Expr, like new: Expr) -> Expr? {
        if !e.variables.isEmpty {
            // \cos\varphi+i\sin\varphi for e^{i\varphi}
            let open = e.map { node -> Expr in
                guard case .power(.constant(.e), let n) = node, let a = parts(n), !a.im.isZero else { return node }
                let direction = tidy(.function(.cos, a.im)) + tidy(.function(.sin, a.im)) * .i
                return a.re.isZero ? direction : (.e ^ a.re) * direction
            }
            return open == e || new.contains { if case .power(.constant(.e), let n) = $0 { return n.isComplex } else { return false } } ? nil : tidy(open)
        }
        guard let size = algebra.form(.function(.abs, e)).map(algebra.expr), let angle = algebra.form(.function(.arg, e)).map(algebra.expr), !size.isComplex, !angle.isComplex, !size.isZero else { return nil }
        let hasExponent = new.contains { if case .power(.constant(.e), _) = $0 { return true } else if case .function(.exp, _) = $0 { return true } else { return false } }
        let direction = hasExponent ? Expr.power(.e, tidy(angle * .i)) : .sum([.function(.cos, angle), .product([.i, .function(.sin, angle)])])
        return size.isOne ? direction : .product([size, direction])
    }

    private func walk(_ e: Expr, _ rebuild: @escaping (Expr) -> Expr, _ depth: Int, _ report: (Expr, Mistake) -> Void) {
        guard depth < 8, budget.check() else { return }
        slips(e) { report(rebuild($0), $1) }
        let children = e.children
        for i in children.indices where !children[i].children.isEmpty {
            walk(children[i], { new in
                var all = children
                all[i] = new
                return rebuild(e.with(all))
            }, depth + 1, report)
        }
    }

    private func slips(_ e: Expr, _ report: (Expr, Mistake) -> Void) {
        switch e {
        case .power(.constant(.e), let n): exponential(n, report)
        case .function(.exp, let n): exponential(n, report)
        case .power(let u, let n):
            guard let n = n.int, let a = parts(u), !a.im.isZero else { return }
            if n == -1 { quotient(.one, u, report) } else if n > 1 { power(a, n, report) }
        case .function(.abs, let u):
            guard let a = parts(u), !a.im.isZero else { return }
            length(a, report)
            // |z+w| = |z|+|w|
            if case .sum(let all) = u, all.contains(where: { $0.unsigned.1.terms.count > 1 }) {
                report(.sum(all.map { .function(.abs, $0.unsigned.1) }), Mistake(.absoluteValue, "$|z+w|$ is not $|z|+|w|$. Work out the inside first.", weight: 10))
            }
        case .function(.conjugate, let u): if let a = parts(u) { conjugate(a, report) }
        case .function(.arg, let u): if let a = parts(u) { angle(e, a, report) }
        case .function(.re, let u): if let a = parts(u), !a.im.isZero { report(a.im, Mistake(.complexNumber, "This belongs to the imaginary part. The real part is what stands without $i$.", weight: 7)) }
        case .function(.im, let u):
            guard let a = parts(u), !a.im.isZero else { return }
            report(a.im * .i, Mistake(.complexNumber, "The imaginary part is the real number in front of $i$, without the $i$ itself.", weight: 7))
            report(a.re, Mistake(.complexNumber, "This is the real part. The imaginary part is the number in front of $i$.", weight: 7))
        case .product(let all): if all.count == 2, let a = parts(all[0]), let b = parts(all[1]) { product(a, b, report) }
        case .quotient(let a, let b): quotient(a, b, report)
        case .root(let u, .number(2)):
            guard let value = algebra.form(u)?.constant, value.isNegative else { return }
            let size = Expr(value.magnitude), rule = "$\\sqrt{-a}=i\\sqrt{a}$"
            report(size * .i, Mistake(.imaginarySquare, rule + ": the root of \(size.inline) is still to be taken.", weight: 7))
            report(.sqrt(size), Mistake(.imaginarySquare, rule + ": the $i$ is missing.", weight: 7))
        case .sum:
            guard let a = parts(e), !a.re.isZero, !a.im.isZero else { return }
            let mistake = Mistake(.unlikeTerms, "Real and imaginary parts stay apart: they are not like terms.", weight: 6)
            report((a.re + a.im) * .i, mistake)
            report(a.re + a.im, mistake)
        default: break
        }
    }

    // MARK: Rules

    private func length(_ a: Parts, _ report: (Expr, Mistake) -> Void) {
        let rule = "$|a+bi|=\\sqrt{a^{2}+b^{2}}$"
        func slip(_ value: Expr, _ text: String) { report(value, Mistake(.complexNumber, rule + text, weight: 9)) }
        if a.re.isZero {
            report(a.im.unsigned.isNegative ? a.im : a.im.negated, Mistake(.complexNumber, "A length is never negative.", weight: 9))
            report(a.im * .i, Mistake(.complexNumber, "The length is a real number: how far \(tidy(a.im * .i).inline) is away from $0$.", weight: 9))
            return
        }
        slip(.sqrt(a.difference), ": the squares are added. The $i$ is not squared with them.")
        slip(.sqrt(a.difference.negated), ": the squares are added.")
        slip(a.difference, ": the squares are added, and the root is taken at the end.")
        slip(a.square, ". The root is missing.")
        slip(a.re + a.im, ", not the sum of the two parts.")
        slip(.function(.abs, a.re) + .function(.abs, a.im), ", not the sum of the two parts.")
        slip(.function(.abs, a.re - a.im), ". The two parts cannot simply be taken away from each other.")
        slip(.sqrt(a.re + a.im), ". The squares are missing.")
        slip(Parts.whole(.function(.abs, a.re), .function(.abs, a.im)), ". It is a real number.")
    }

    private func conjugate(_ a: Parts, _ report: (Expr, Mistake) -> Void) {
        func slip(_ re: Expr, _ im: Expr, _ text: String) { report(Parts.whole(re, im), Mistake(.complexNumber, text, weight: 7)) }
        slip(a.re.negated, a.im, "Only the sign of the imaginary part changes, not that of the real part.")
        slip(a.re.negated, a.im.negated, "Only the sign of the imaginary part changes. The real part stays as it is.")
        slip(a.re, a.im, "The conjugate has the other sign in front of the imaginary part.")
    }

    private func power(_ a: Parts, _ n: Int, _ report: (Expr, Mistake) -> Void) {
        let last = a.im.unsigned == (false, .one) ? "i" : "(\(tidy(a.im * .i).latex))"
        if n == 2 {
            let middle = 2 * a.re * a.im
            if !a.re.isZero {
                report(a.square, Mistake(.imaginarySquare, "$(a+bi)^{2}=a^{2}+2abi-b^{2}$: the middle term is missing, and $i^{2}=-1$.", weight: 8))
                report(Parts.whole(a.re ^ 2, a.im ^ 2), Mistake(.powerOfSum, "Square the whole sum, not each part: $(a+bi)^{2}=a^{2}+2abi-b^{2}$.", weight: 8))
                report(a.difference, Mistake(.powerOfSum, "$(a+bi)^{2}=a^{2}+2abi-b^{2}$: the middle term is missing.", weight: 8))
                report(Parts.whole(a.difference, a.re * a.im), Mistake(.crossTerm, "$(a+bi)^{2}=a^{2}+2abi-b^{2}$: the factor $2$ in the middle term is missing.", weight: 7))
            }
            let size = tidy(a.im ^ 2)
            report(Parts.whole(a.square, middle), Mistake(.imaginarySquare, last == "i" ? "$i^{2}$ is $-1$, not $1$." : "$i^{2}=-1$, so $\(last)^{2}$ is \(size.negated.inline), not \(size.inline).", weight: 8))
        }
        turned(a, n, report)
        guard !a.re.isZero, n > 2, n <= 20 else { return }
        let text = "A power of a sum is not the sum of the powers. " + (n == 4 ? "Square first, and then square the result." : "Take the length to the power $\(n)$ and the angle times $\(n)$, or multiply out one factor after the other.")
        report((a.re ^ n) + ((a.im * .i) ^ n), Mistake(.powerOfSum, text, weight: 7))
        report(Parts.whole(a.re ^ n, a.im ^ n), Mistake(.powerOfSum, text, weight: 7))
    }

    /// Slips with length and angle: `(2e^{i\varphi})^{3} = 6e^{3i\varphi}`
    private func turned(_ a: Parts, _ n: Int, _ report: (Expr, Mistake) -> Void) {
        let z = Parts.whole(a.re, a.im), size = Expr.function(.abs, z), angle = Expr.function(.arg, z), power = Expr(n)
        // Powers of i go round in four steps.
        guard !a.re.isZero || !a.im.unsigned.1.isOne else { return }
        func slip(_ size: Expr, _ angle: Expr, _ text: String) { report(size * (.e ^ (angle * .i)), Mistake(.complexNumber, "For the power $\(n)$, " + text, weight: 6)) }
        slip(size * power, angle * power, "the length is raised to that power, not multiplied by it.")
        slip(size, angle * power, "the length is raised to that power as well.")
        slip(size ^ n, angle, "the angle is multiplied by $\(n)$ as well.")
        slip(size ^ n, angle ^ n, "the angle is multiplied by $\(n)$, not raised to a power.")
        slip(size ^ n, angle / power, "the angle is multiplied by $\(n)$, not divided by it.")
        slip(size ^ n, angle + power, "the angle is multiplied by $\(n)$. Nothing is added to it.")
    }

    private func product(_ a: Parts, _ b: Parts, _ report: (Expr, Mistake) -> Void) {
        guard !a.im.isZero, !b.im.isZero else { return }
        if tidy(a.re - b.re).isZero, tidy(a.im + b.im).isZero {
            report(a.difference, Mistake(.imaginarySquare, "$(a+bi)(a-bi)=a^{2}+b^{2}$, for $-(bi)^{2}=+b^{2}$.", weight: 8))
        }
        let ac = a.re * b.re, bd = a.im * b.im, mixed = a.re * b.im + a.im * b.re
        let first = tidy(a.im * .i).inline, second = tidy(b.im * .i).inline
        report(Parts.whole(ac + bd, mixed), Mistake(.imaginarySquare, "Check the sign of \(first) times \(second): $i^{2}$ is $-1$.", weight: 7))
        func sign(_ one: Expr, _ other: Expr, _ value: Expr) {
            if !value.isZero { report(value, Mistake(.wrongSign, "Check the sign of \(one.inline) times \(other.inline).", weight: 7)) }
        }
        if !a.re.isZero { sign(tidy(a.re), tidy(b.im * .i), Parts.whole(ac - bd, a.im * b.re - a.re * b.im)) }
        if !b.re.isZero { sign(tidy(a.im * .i), tidy(b.re), Parts.whole(ac - bd, a.re * b.im - a.im * b.re)) }
        if !ac.isZero {
            sign(tidy(a.re), tidy(b.re), Parts.whole(ac.negated - bd, mixed))
            let rule = "Multiply each part with each part: $(a+bi)(c+di)=ac+adi+bci+bdi^{2}$."
            report(ac + bd, Mistake(.crossTerm, rule, weight: 6))
            report(ac - bd, Mistake(.crossTerm, rule, weight: 6))
            report(Parts.whole(ac, bd), Mistake(.crossTerm, rule, weight: 6))
        }
    }

    private func quotient(_ top: Expr, _ bottom: Expr, _ report: (Expr, Mistake) -> Void) {
        guard let a = parts(top), let b = parts(bottom), !b.im.isZero else { return }
        let rule = "Multiply above and below by the conjugate \(tidy(b.conjugate).inline)"
        func slip(_ above: Expr, _ below: Expr, _ kind: MistakeKind, _ text: String) { if !below.isZero { report(above / below, Mistake(kind, text, weight: 7)) } }
        let right = top * b.conjugate, folded = Parts.whole((a.re * b.re) - (a.im * b.im), (a.im * b.re) - (a.re * b.im)), difference = tidy(b.difference)
        let square = "The denominator is $(c+di)(c-di)=c^{2}+d^{2}$, with a plus."
        if b.re.isZero {
            // \frac{3+i}{2i}
            slip(a.re - a.im * .i, b.im, .imaginarySquare, "$\\frac{1}{i}=-i$, so the numerator is multiplied by $-i$.")
            slip(top * .i, b.im, .imaginarySquare, "Multiply above and below by $i$: below stands $i^{2}=-1$ then, so the sign changes.")
            slip(top, b.im, .imaginarySquare, "The $i$ in the denominator is lost: $\\frac{1}{i}=-i$.")
            return
        }
        slip(right, .one, .complexNumber, "Multiplied by \(tidy(b.conjugate).inline), the denominator becomes $\(tidy(b.square).latex)$. It is lost here.")
        slip(right, difference, .imaginarySquare, square)
        slip(folded, difference, .imaginarySquare, square + " And $i^{2}=-1$ in the numerator, too.")
        if !a.im.isZero { slip(folded, b.square, .imaginarySquare, "$i^{2}=-1$ in the numerator, too.") }
        slip(top * bottom, b.square, .complexNumber, rule + ": the sign in front of the imaginary part changes.")
        slip(top * bottom, difference, .complexNumber, rule + ": the sign in front of the imaginary part changes.")
        slip(top, b.square, .complexNumber, rule + ": the numerator is multiplied by it as well.")
        slip(right, b.re + b.im, .complexNumber, "The denominator is $(c+di)(c-di)=c^{2}+d^{2}$. The squares are missing.")
        slip(right, .sqrt(b.square), .complexNumber, "The denominator is $(c+di)(c-di)=c^{2}+d^{2}$, without a root.")
        // \frac{1}{3}+\frac{1}{4}i and \frac{1}{3}+\frac{1}{4i}
        if a.im.isZero { for below in [b.im, .negative(b.im)] { report(Parts.whole(a.re / b.re, a.re / below), Mistake(.addedFractions, "A sum in the denominator cannot be split into two fractions. " + rule + ".", weight: 7)) } }
        if !a.re.isZero, !a.im.isZero { report(Parts.whole(a.re / b.re, a.im / b.im), Mistake(.complexNumber, "Real and imaginary parts cannot be divided one by one. " + rule + ".", weight: 7)) }
    }

    private func exponential(_ exponent: Expr, _ report: (Expr, Mistake) -> Void) {
        guard let a = parts(exponent), !a.im.isZero else { return }
        let size: Expr = a.re.isZero ? .one : .e ^ a.re, (cosine, sine) = (Expr.function(.cos, a.im), Expr.function(.sin, a.im)), rule = "$e^{i\\varphi}=\\cos\\varphi+i\\sin\\varphi$"
        func slip(_ re: Expr, _ im: Expr, _ text: String) { report(size * Parts.whole(re, im), Mistake(.complexNumber, rule + text, weight: 6)) }
        // \cos\pi a stays as it is.
        let isKnown = tidy(cosine) != cosine || tidy(sine) != sine, values = "Here $\(cosine.latex)=\(tidy(cosine).latex)$ and $\(sine.latex)=\(tidy(sine).latex)$."
        slip(cosine, sine.negated, ", with a plus.")
        slip(sine, cosine, ": the cosine is the real part.")
        slip(cosine.negated, sine, isKnown ? ". " + values : ": the cosine has no minus in front.")
        slip(cosine.negated, sine.negated, isKnown ? ". " + values : ". Check the sign of the whole result.")
    }

    private static func place(of z: Complex) -> String {
        if z.re == 0 { return "on the imaginary axis, \(z.im > 0 ? "above" : "below") $0$" }
        if z.im == 0 { return "on the real axis, \(z.re > 0 ? "right" : "left") of $0$" }
        return "\(z.im > 0 ? "above" : "below") the real axis on the \(z.re > 0 ? "right" : "left")"
    }

    private func angle(_ e: Expr, _ a: Parts, _ report: (Expr, Mistake) -> Void) {
        let point = tidy(Parts.whole(a.re, a.im)).inline, z = Parts.whole(a.re, a.im).complex([:])
        guard z.isFinite, z.size > 0 else { return }
        let hint = "Look at where \(point) lies: \(Self.place(of: z)). "
        for turn in [Expr.pi, .negative(.pi)] { report(e + turn, Mistake(.complexNumber, a.re.isZero || a.im.isZero ? String(hint.dropLast()) : hint + "$\\arctan\\frac{b}{a}$ alone does not tell opposite directions apart.", weight: 7)) }
        for turn in [Expr.zero, .multiply([.two, .pi])] { report(turn - e, Mistake(.complexNumber, hint + "Check the sign of the angle.", weight: 6)) }
        if !a.im.isZero, !a.re.isZero { report(.function(.arctan, a.re / a.im), Mistake(.complexNumber, "The tangent of the angle is $\\frac{b}{a}$: the imaginary part goes above.", weight: 6)) }
    }

    // MARK: Without a known slip

    /// What is right and what is not.
    private func difference(_ old: Expr, _ new: Expr) -> Mistake {
        let (p, q) = (old.complex([:]), new.complex([:]))
        func isNear(_ a: Double, _ b: Double) -> Bool { abs(a - b) <= 1e-9 * max(1, abs(a), abs(b)) }
        if case .function(.abs, _) = old { return Mistake(.complexNumber, "The length is $|a+bi|=\\sqrt{a^{2}+b^{2}}$.", weight: 3) }
        if case .function(.arg, let z) = old, let a = parts(z), a.re.isZero || a.im.isZero {
            let point = Parts.whole(a.re, a.im)
            return Mistake(.complexNumber, "Look at where \(tidy(point).inline) lies: \(Self.place(of: point.complex([:]))).", weight: 3)
        }
        if case .function(.arg, _) = old { return Mistake(.complexNumber, "The angle of $a+bi$ has the tangent $\\frac{b}{a}$. Look at the quadrant as well.", weight: 3) }
        if case .product(let all) = old, all.count == 2, let a = parts(all[0]), let b = parts(all[1]), tidy(a.re - b.re).isZero, tidy(a.im + b.im).isZero { return Mistake(.complexNumber, "A number times its conjugate is $(a+bi)(a-bi)=a^{2}+b^{2}$.", weight: 3) }
        if old.isPolar || new.isPolar, p.size > 0, q.size > 0 {
            if isNear(p.size, q.size) { return Mistake(.complexNumber, "The length is right. Check the angle.", weight: 3) }
            if isNear((p.angle - q.angle) / (2 * .pi), ((p.angle - q.angle) / (2 * .pi)).rounded()) { return Mistake(.complexNumber, "The angle is right. Check the length.", weight: 3) }
        }
        // 1.62 for the exact 1.618
        let places = new.decimalPlaces, half = new.hasDecimals ? 0.501 * pow(10, -Double(places)) : 0
        func isClose(_ a: Double, _ b: Double) -> Bool { isNear(a, b) || abs(a - b) <= half }
        func value(_ part: Double) -> String {
            guard new.hasDecimals, case let text = Difference.text(part, places + 1) else { return "." }
            return ": it is \(isNear(Double(text) ?? .nan, part) ? "" : "about ")$\(text)$."
        }
        if isClose(p.re, -q.re), isClose(p.im, -q.im) { return Mistake(.wrongSign, isNear(p.re, 0) || isNear(p.im, 0) ? "Check the sign." : "Check the signs: both parts are turned around.", weight: 3) }
        if isClose(p.re, q.re) { return Mistake(.complexNumber, isClose(p.im, -q.im) ? "Check the sign of the imaginary part." : "The real part is right. Check the imaginary part" + value(p.im), weight: 3) }
        if isClose(p.im, q.im), !isNear(p.im, 0) { return Mistake(.complexNumber, isClose(p.re, -q.re) ? "Check the sign of the real part." : "The imaginary part is right. Check the real part" + value(p.re), weight: 3) }
        if isClose(p.re, q.im), isClose(p.im, q.re) { return Mistake(.complexNumber, "The real part and the imaginary part have changed places.", weight: 3) }
        return Mistake(.complexNumber, "Check this calculation: work out the real part and the imaginary part one after the other.", weight: 2)
    }
}

extension Expr {
    /// `2e^{i\pi/3}` or `2(\cos\frac{\pi}{3}+i\sin\frac{\pi}{3})`
    var isPolar: Bool {
        contains { node in
            switch node {
            case .power(.constant(.e), let n), .function(.exp, let n): return n.isComplex
            case .function(.cos, _), .function(.sin, _): return true
            default: return false
            }
        }
    }

    /// Roots, logarithms and powers with other exponents have several complex values.
    var hasSeveralValues: Bool {
        contains { node in
            switch node {
            case .root(let a, _), .function(.ln, let a), .function(.log, let a), .log(_, let a):
                let z = a.complex([:])
                return !z.isFinite || abs(z.im) > 1e-12 || z.re < 0
            case .power(let a, let n): return n.int == nil && a != .e && { let z = a.complex([:]); return !z.isFinite || abs(z.im) > 1e-12 || z.re < 0 }()
            case .plusMinus: return true
            case .function(let name, let a): return name.isInverseTrigonometric && a.isComplex
            default: return false
            }
        }
    }
}
