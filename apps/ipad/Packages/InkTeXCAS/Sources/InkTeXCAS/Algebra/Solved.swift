import Foundation

/// Results in the form in which they would be written down.
extension Algebra {
    /// Worked out, but without taking `\ln 12` apart into `2\ln 2+\ln 3`.
    func neat(_ e: Expr) -> Expr {
        if let number = e.numberInLogarithm, form(e)?.constant == nil { return e.with(e.children.dropLast() + [Expr(number)]) }
        guard let f = form(e) else { return e }
        if let root = rootOverPi(f) { return root }
        var plain = joined(expr(f))
        // \frac{\sqrt{y}}{\sqrt{x}} rather than \frac{\sqrt{x}\sqrt{y}}{x}
        if let short = withRootBelow(f), short.size(limit: 120) <= plain.size(limit: 120) { plain = short }
        // \frac{12\sin 40^{\circ}}{\sin 75^{\circ}} without the roots of \sin 75^{\circ}
        if e.hasAngleFunction, plain.hasAngleFunction, plain.size() > e.size() { return e }
        // 2+\ln 4 stays as it is.
        let isShort = e.terms.count > 1 && plain.terms.count == e.terms.count && plain.logarithms == e.logarithms && plain.logarithms > 0
        guard isShort || plain.logarithms > e.logarithms, !e.children.isEmpty else { return plain }
        return e.with(e.children.map { asFraction(neat($0)) })
    }

    /// `\sqrt{\frac{50}{\pi}}` for `\frac{5\sqrt{2\pi}}{\pi}`, the radius of a circle
    func rootOverPi(_ f: Fraction) -> Expr? {
        let pi = atom(.pi)
        guard f.top.terms.count == 1, f.bottom.terms.count == 1, f.bottom.degree(in: pi) > 0, f.top.leading.key.degree > 0 else { return nil }
        for n in 2...3 {
            guard let power = try? (1..<n).reduce(f, { result, _ in try multiply(result, f) }), power.atoms.isSubset(of: [pi]) else { continue }
            let inside = expr(power).unsigned.1
            var root = Expr.root(inside, index: Expr(n))
            if case .quotient(.one, let below) = inside { root = .quotient(.one, .root(below, index: Expr(n))) }
            return f.top.content.isNegative || f.top.leading.value.isNegative ? .negative(root) : root
        }
        return nil
    }

    /// `\frac{1}{2}x` as `\frac{x}{2}`
    private func asFraction(_ e: Expr) -> Expr {
        guard case .product(let all) = e, let c = all[0].rational, !c.isInteger, all[0].decimalPlaces == 0 else { return e }
        return .quotient(.multiply([Expr(Rational(c.top))] + all.dropFirst()), Expr(Rational(c.bottom)))
    }

    /// The value of a letter in a formula, short: `\frac{5}{9}(F-32)`, `\sqrt{\frac{2E}{m}}`.
    func solved(_ e: Expr) -> Expr {
        guard !e.variables.isEmpty else { return neat(e).withPlainSign.withTurnedLogarithm }
        if case .root(let u, let n) = e { return .root(solved(u), index: n) }
        if e.unsigned.isNegative, case .root = e.unsigned.1 { return .negative(solved(e.unsigned.1)) }
        if case .product(let all) = e, all.contains(.plusMinus) { return .multiply([.plusMinus, solved(.times(all.filter { $0 != .plusMinus }))]) }
        // \ln\frac{y+3}{2} rather than \ln\left(\frac{y}{2}+\frac{3}{2}\right), e^{\frac{y-1}{3}} rather than \frac{e^{\frac{y}{3}+\frac{2}{3}}}{e}
        switch e {
        case .function(let name, let u) where name == .ln || name == .log: return .function(name, solved(u))
        case .power(let base, let n) where base.variables.isEmpty && n.rational == nil && !n.variables.isEmpty: return .power(base, asFraction(solved(n)))
        case .quotient(let a, let b) where b.rational?.isInteger == true && !b.isOne && a.logarithms == 1:
            if case .function(_, let u) = a, !u.variables.isEmpty { return .quotient(solved(a), b) }
        default: break
        }
        let plain = signed(neat(e).withPlainSign)
        // \frac{5}{9}(F-32), but not \frac{(v+u)(v-u)}{2a}
        func sums(_ e: Expr) -> Int { e.children.reduce(e.terms.count > 1 ? 1 : 0) { $0 + sums($1) } }
        guard e.terms.count == 1, case let count = sums(plain), count > 0, let f = form(e), let product = factored(f), product.size() <= plain.size(), sums(product) <= count else { return plain }
        return signed(product)
    }

    /// `-\frac{3y}{y-2}` as `\frac{3y}{2-y}`, `-\frac{a^{2}-b^{2}-c^{2}}{2bc}` as `\frac{b^{2}+c^{2}-a^{2}}{2bc}`
    func signed(_ e: Expr) -> Expr {
        /// What is added comes first.
        func turned(_ e: Expr) -> Expr {
            let all = e.terms.map(\.negated)
            return .sum(all.filter { !$0.unsigned.isNegative } + all.filter(\.unsigned.isNegative))
        }
        guard case .negative(.quotient(let a, let b)) = e, [a, b].contains(where: { $0.terms.count > 1 && $0.terms.contains(where: \.unsigned.isNegative) }) else { return e }
        return b.terms.contains(where: \.unsigned.isNegative) ? .quotient(a, turned(b)) : .quotient(turned(a), b)
    }

    /// `2\ln 2+\ln 3` as `\ln 12`; with `isWhole` also `2\ln 2` as `\ln 4`.
    func joined(_ e: Expr, isWhole: Bool = false) -> Expr {
        guard e.logarithms > 1 || isWhole else { return e }
        if isWhole, let (count, inside, make) = Self.logarithm(e), let power = inside.raised(to: count) { return make(Expr(power)) }
        return e.map { node in
            guard case .sum(let terms) = node else { return node }
            var groups: [(of: (Expr) -> Expr, at: [Int], value: Rational)] = []
            for (i, term) in terms.enumerated() {
                guard let (count, inside, make) = Self.logarithm(term), let power = inside.raised(to: count) else { continue }
                if let k = groups.firstIndex(where: { $0.of(.one) == make(.one) }) {
                    groups[k].at.append(i)
                    groups[k].value = groups[k].value * power
                } else { groups.append((make, [i], power)) }
            }
            groups.removeAll { $0.at.count < 2 || $0.value.bitWidth > 40 }
            guard !groups.isEmpty else { return node }
            let used = Set(groups.flatMap(\.at))
            return .total(groups.map { $0.of(Expr($0.value)) } + terms.indices.filter { !used.contains($0) }.map { terms[$0] })
        }
    }

    /// `\frac{3\ln 2}{2}` as `\frac{\ln 8}{2}`, the way it comes out of `e^{2x} = 8`
    func underOneLogarithm(_ e: Expr) -> Expr {
        if case let turned = e.withTurnedLogarithm, turned != e { return turned }
        guard case .quotient(let a, let b) = e.unsigned.1, b.rational != nil, let (count, inside, make) = Self.logarithm(a), count > 1, let power = inside.raised(to: count), power <= 1000 else { return e }
        let whole = Expr.quotient(make(Expr(power)), b)
        return e.unsigned.isNegative ? .negative(whole) : whole
    }

    /// `3\ln 2` as 3, 2 and the logarithm.
    private static func logarithm(_ term: Expr) -> (count: Int, inside: Rational, make: (Expr) -> Expr)? {
        let (isNegative, size) = term.unsigned
        let factors = size.factors, numbers = factors.compactMap(\.rational)
        guard numbers.count + 1 == factors.count, let count = numbers.reduce(.one, *).int, abs(count) < 40, let log = factors.first(where: { $0.rational == nil }), log.numberInLogarithm != nil else { return nil }
        let signed = isNegative ? -count : count
        switch log {
        case .function(let name, let u): return u.rational.map { (signed, $0, { .function(name, $0) }) }
        case .log(let base, let u): return u.rational.map { (signed, $0, { .log(base: base, $0) }) }
        default: return nil
        }
    }
}

extension Expr {
    /// `\frac{\ln 3}{\ln\frac{5}{3}}` for `-\frac{\ln 3}{\ln\frac{3}{5}}`
    var withTurnedLogarithm: Expr {
        guard unsigned.isNegative, case .quotient(let a, .function(let name, let u)) = unsigned.1, name == .ln || name == .log, let value = u.rational, !value.isNegative, value < .one, !u.hasDecimals, let turned = value.inverse else { return self }
        return .quotient(a, .function(name, Expr(turned)))
    }

    /// One of the two cases of `\pm`, written without a 1 in front: `-3+1` for `\pm 3+1`.
    func branch(_ sign: Int) -> Expr {
        guard hasPlusMinus else { return self }
        return map { node in
            guard case .product(let all) = node, let k = all.firstIndex(of: .plusMinus) else { return node }
            var rest = all
            rest.remove(at: k)
            return sign < 0 ? Expr.times(rest).negated : .times(rest)
        }.withSign(sign)
    }

    /// `2\pm 1` for `2-(\pm 1)`
    var withPlainSign: Expr {
        guard hasPlusMinus, case .sum(let all) = self, all.filter(\.hasPlusMinus).count == 1 else { return self }
        return .sum(all.filter { !$0.hasPlusMinus } + all.filter(\.hasPlusMinus).map { .product([.plusMinus] + $0.branch(1).unsigned.1.factors) })
    }

    /// With the letters and brackets of every product and the terms of every sum in the order in which other lines have them, and with their logarithms.
    func arranged(like lines: [Expr]) -> Expr {
        var pairs: Set<[String]> = [], sums: [Set<Expr>: Expr] = [:], log: MathFunction?
        for line in lines {
            line.visit { e in
                if case .function(let name, _) = e, name == .ln || name == .log { log = name }
                if case .sum(let all) = e, all.count < 6 { sums[Set(all)] = e }
                guard case .product(let all) = e else { return }
                let names = all.compactMap(\.mark)
                for i in names.indices { for j in names.indices where j > i { pairs.insert([names[i], names[j]]) } }
            }
        }
        guard !pairs.isEmpty || !sums.isEmpty || log != nil else { return self }
        return map { e in
            if case .sum(let all) = e { return sums[Set(all)] ?? e }
            // \log_{b}a as \frac{\ln a}{\ln b}
            if case .log(let base, let u) = e, !base.variables.isEmpty, let log { return .quotient(.function(log, u), .function(log, sums[Set(base.terms)] ?? base)) }
            guard case .product(var all) = e else { return e }
            for _ in all.indices {
                for i in all.indices.dropLast() {
                    if let a = all[i].mark, let b = all[i + 1].mark, a != b, pairs.contains([b, a]), !pairs.contains([a, b]) { all.swapAt(i, i + 1) }
                }
            }
            return .product(all)
        }
    }

    /// The `x` of `x` and `x^{2}`, or `(` for a bracket
    private var mark: String? {
        switch self {
        case .power(let a, let n): return n.rational == nil ? nil : a.mark
        case .sum: return "("
        default: return name
        }
    }

    /// The 12 of `\ln 12`
    var numberInLogarithm: Rational? {
        switch self {
        case .function(.ln, let u), .function(.log, let u), .log(_, let u): return u.rational
        default: return nil
        }
    }

    /// `\frac{\ln 2}{5}` for `\ln\sqrt[5]{2}`
    var withRootsOutsideLogarithms: Expr {
        map { node in
            switch node {
            case .function(let name, .root(let u, let n)) where name == .ln || name == .log: return .quotient(.function(name, u), n)
            case .function(let name, .power(let u, let n)) where (name == .ln || name == .log) && n.fractionValue?.top == 1: return .quotient(.function(name, u), Expr(Rational(n.fractionValue!.bottom)))
            case .log(let base, .root(let u, let n)): return .quotient(.log(base: base, u), n)
            default: return node
            }
        }
    }

    /// How many logarithms there are.
    var logarithms: Int {
        let own: Int
        switch self {
        case .function(.ln, _), .function(.log, _), .log: own = 1
        default: own = 0
        }
        return children.reduce(own) { $0 + $1.logarithms }
    }
}
