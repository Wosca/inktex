import Foundation

/// The way to one letter, an operation at a time: `2x+3 = 11`, `2x = 11-3`, `x = \frac{11-3}{2}`. Every step knows its typical slips.
struct Isolation {
    struct Step {
        /// The side with the letter, before and after.
        let before: Expr, after: Expr
        /// What has to be done to the other side.
        let undo: (Expr) -> Expr
        /// The other side as it comes out with a slip.
        let slips: (Expr) -> [(Expr, Mistake)]
        /// Why `before` cannot be negative.
        var bound: String?
        /// It cannot be zero either.
        var isPositive = false
    }

    private(set) var steps: [Step] = []
    /// The side without the letter at the beginning.
    private(set) var start: Expr
    private let algebra: Algebra
    private let name: String

    /// `nil` if the letter cannot be reached this way, as in `x^{2}+x = 1`.
    init?(_ left: Expr, _ right: Expr, for name: String, _ algebra: Algebra) {
        (self.algebra, self.name) = (algebra, name)
        let isLeft = left.depends(on: name)
        guard isLeft || right.depends(on: name) else { return nil }
        var side = isLeft ? left : right
        start = isLeft ? right : left
        // \frac{a}{x}+\frac{b}{x} is \frac{a+b}{x}.
        let inside = side.terms.filter { $0.depends(on: name) }, tops = inside.compactMap { term -> Expr? in
            guard case .quotient(let a, let b) = term.unsigned.1, case .quotient(_, b) = inside[0].unsigned.1, !a.depends(on: name) else { return nil }
            return term.unsigned.isNegative ? a.negated : a
        }
        if inside.count > 1, tops.count == inside.count, case .quotient(_, let d) = inside[0].unsigned.1 { side = .total([.quotient(.sum(tops), d)] + side.terms.filter { !$0.depends(on: name) }) }
        // y = \frac{x+1}{x-1} \to x+1 = yx-y
        if case .quotient(let u, let d) = side.unsigned.1, u.depends(on: name), d.depends(on: name), !start.depends(on: name) { (side, start) = (side.unsigned.isNegative ? .negative(u) : u, .multiply([start, d])) }
        if start.depends(on: name) || side.terms.filter({ $0.depends(on: name) }).count > 1 {
            var step = gathering(side, start)
            if step == nil {
                (side, start) = (opened(side), opened(start))
                step = gathering(side, start)
            }
            guard let step else { return nil }
            start = Expr.add(start.terms.filter { !$0.depends(on: name) } + side.terms.filter { !$0.depends(on: name) }.map(\.negated))
            steps.append(step)
            side = step.after
        }
        while side.name == nil {
            guard steps.count < 12, let step = step(side) else { return nil }
            steps.append(step)
            side = step.after
        }
    }

    /// The right side after every step, the start included.
    var rights: [Expr] { steps.reduce(into: [start]) { $0.append($1.undo($0[$0.count - 1])) } }
    var lefts: [Expr] { steps.map(\.before) + [.variable(name)] }

    // MARK: Steps

    private func step(_ side: Expr) -> Step? {
        let (isNegative, size) = side.unsigned
        if isNegative {
            if case .product(let all) = size, all.contains(where: \.variables.isEmpty) { return factor(side, all, isNegative: true) }
            return Step(before: side, after: size, undo: { $0.negated }) { v in
                [(v, Mistake(.wrongSign, "The minus in front of \(size.inline) has to go to the other side as well.", weight: 6))]
            }
        }
        switch size {
        case .sum(let terms): return terms.allSatisfy { $0.depends(on: name) } ? gathering(side, .zero) : term(side, terms)
        case .product(let all): return factor(side, all, isNegative: false)
        case .quotient(let a, let b): return quotient(side, a, b)
        case .power(let a, let n): return n.depends(on: name) ? a.depends(on: name) ? nil : exponential(side, a, n) : power(side, a, n)
        case .root(let a, let n): return n.depends(on: name) ? nil : root(side, a, n)
        case .function(let f, let a): return function(side, f, a)
        case .log(let base, let a):
            guard !base.depends(on: name) else { return nil }
            return Step(before: side, after: a, undo: { Self.raised(base, $0) }) { v in Self.logarithm(base, a, v) }
        default: return nil
        }
    }

    private func tidy(_ e: Expr) -> Expr { algebra.form(e).map(algebra.expr) ?? e }
    /// `11-3` as 8, `V-b` as it is
    private func shown(_ v: Expr) -> Expr { v.variables.isEmpty ? algebra.neat(v) : v }

    /// Brackets with the letter multiplied out: `y(x-1)` as `xy-y`
    private func opened(_ e: Expr) -> Expr {
        .sum(e.terms.flatMap { term in term.unsigned.1.factors.contains { $0.terms.count > 1 && $0.depends(on: name) } ? tidy(term).terms : [term] })
    }

    /// Puts all terms with the letter on one side: `5x-3 = 2x+9` becomes `(5-2)x = 9+3`.
    private func gathering(_ side: Expr, _ other: Expr) -> Step? {
        var kernel: Expr?, form: Fraction?, parts: [(coefficient: Expr, term: Expr, isMoved: Bool)] = []
        for (terms, isMoved) in [(side.terms, false), (other.terms, true)] {
            for term in terms where term.depends(on: name) {
                let (isNegative, size) = term.unsigned
                var top = size.factors, bottom: Expr?
                if case .quotient(let a, let b) = size, !b.depends(on: name) { (top, bottom) = (a.factors, b) }
                let inner = Expr.times(top.filter { $0.depends(on: name) }), f = algebra.form(inner)
                guard kernel == nil || f == form else { return nil }
                if kernel == nil { (kernel, form) = (inner, f) }
                let front = Expr.times(top.filter { !$0.depends(on: name) }), c = bottom.map { .quotient(front, $0) } ?? front
                parts.append((isNegative != isMoved ? c.negated : c, term, isMoved))
            }
        }
        guard let kernel, parts.count > 1 else { return nil }
        let total = Expr.sum(parts.map(\.coefficient))
        guard let sum = algebra.form(total), !sum.isZero else { return nil }
        let known = side.terms.filter { !$0.depends(on: name) }, others = other.terms.filter { !$0.depends(on: name) }
        return Step(before: .multiply([total, kernel]), after: kernel, undo: { .divide($0, total) }) { v in
            var result: [(Expr, Mistake)] = []
            for part in parts where parts.contains(where: \.isMoved) {
                let size = part.term.unsigned.1
                result.append((.divide(v, .sum([total, .multiply([-2, part.coefficient])])), Mistake(.signOnMoving, EquationDiagnosis.signHint(size), weight: part.isMoved ? 7 : 6)))
                result.append((.divide(v, .sum([total, part.coefficient.negated])), Mistake(.oneSided, EquationDiagnosis.goneHint(part.term), weight: part.isMoved ? 6 : 5)))
            }
            for t in known where !t.isZero {
                result.append((.divide(.sum(v.terms + [t, t]), total), EquationDiagnosis.moved(t, weight: 7)))
                result.append((.divide(.sum(v.terms + [t]), total), Mistake(.oneSided, EquationDiagnosis.goneHint(t), weight: 6)))
            }
            for t in others where !t.isZero && parts.contains(where: \.isMoved) {
                result.append((.divide(.sum(v.terms + [t.negated, t.negated]), total), EquationDiagnosis.moved(t, weight: 6)))
            }
            // ax-cx = d-b \to x = \frac{d-b}{ac}
            if !total.variables.isEmpty, parts.count == 2 {
                let both = Expr.sum(parts.map { $0.isMoved ? $0.term.negated : $0.term })
                result.append((.divide(v, .multiply(parts.map { $0.coefficient.unsigned.1 })), Mistake(.unlikeTerms, "Take \(kernel.inline) out: \(both.inline) is \(Expr.multiply([tidy(total), kernel]).inline), not a product of the two terms.", weight: 6)))
            }
            if !total.variables.isEmpty || sum.constant?.magnitude.isOne == true { result.append((.divide(v, total).negated, Mistake(.wrongSign, "Check the signs. With all terms with \(kernel.inline) on one side you get \(EquationDiagnosis.equation(.multiply([tidy(total), kernel]), tidy(v))).", weight: 6))) }
            // Nothing is left to divide by.
            if sum.constant?.isOne == true { return result }
            // y-1 rather than 1-y if the solution has it below
            let isTurned = { () -> Bool in if case .quotient(_, let d) = algebra.solved(.divide(v, total)).unsigned.1 { return algebra.form(d) == algebra.form(total.negated) } else { return false } }()
            let front = tidy(isTurned ? total.negated : total), whole = isTurned ? v.negated : v
            let hint = "\(kernel.inline) is multiplied by \(front.inline), so divide both sides by \(front.inline)."
            result.append((whole, Mistake(.wrongInverse, hint, weight: 5)))
            result.append((whole - front, Mistake(.wrongInverse, hint + " Do not subtract it.", weight: 5)))
            result.append((.quotient(total, v), Mistake(.wrongInverse, hint + " Not the other way round.", weight: 5)))
            return result
        }
    }

    /// `u+3 = v`
    private func term(_ side: Expr, _ terms: [Expr]) -> Step? {
        let inner = Expr.total(terms.filter { $0.depends(on: name) }), rest = terms.filter { !$0.depends(on: name) }
        return Step(before: side, after: inner, undo: { .add($0.terms + rest.map(\.negated)) }) { v in
            let right = v.terms + rest.map(\.negated)
            var result: [(Expr, Mistake)] = []
            // v = \frac{2s}{t}-u as \frac{2s-u}{t}
            for whole in [v, tidy(v)] where rest.count == 1 {
                guard case .quotient(let p, let q) = whole.unsigned.1 else { continue }
                let (isNegative, size) = rest[0].unsigned, way = isNegative ? "to" : "from"
                let wrong = Expr.quotient(.sum([whole.unsigned.isNegative ? p.negated : p, rest[0].negated]), q)
                result.append((wrong, Mistake(.addedFractions, "\(size.inline) is \(isNegative ? "added" : "subtracted") \(way) the whole fraction \(whole.unsigned.1.inline), not only \(way) its numerator.", weight: 7)))
            }
            // T_{2}-T_{1} = v \to T_{1} = v+T_{2}
            if inner.unsigned.isNegative, !v.isZero { result.append((.add((v.terms + rest).map(\.negated)), Mistake(.signOnMoving, EquationDiagnosis.signHint(shown(v)), weight: 7))) }
            for t in rest where !(t.variables.isEmpty && t.number() == 0) {
                let (isNegative, size) = t.unsigned
                // \frac{1}{2}at instead of \frac{1}{2}at^{2}
                for case .power(let base, let n) in size.factors where !base.variables.isEmpty && n.int ?? 0 > 1 {
                    result.append((.add(right + [t, .divide(t.negated, .power(base, n - .one))]), Mistake(.missingTerm, "It is \(size.inline) that moves to the other side. The power of \(base.inline) got lost.", weight: 6)))
                }
                result.append((.add(right + [t, t]), v.isZero ? EquationDiagnosis.moved(t, weight: 7) : Mistake(.signOnMoving, EquationDiagnosis.signHint(size), weight: 7)))
                if !v.isZero { result.append((.add(right + [t]), Mistake(.oneSided, EquationDiagnosis.goneHint(t), weight: 6))) }
                guard rest.count == 1, !v.isZero else { continue }
                let hint = "\(size.inline) is \(isNegative ? "subtracted" : "added") here, so undo it by \(isNegative ? "adding" : "subtracting")"
                result.append((.quotient(v, size), Mistake(.wrongInverse, hint + ", not by dividing.", weight: 5)))
                if v.branch(1).unsigned.1 != .one { result.append((.multiply([size, v]), Mistake(.wrongInverse, hint + ", not by multiplying.", weight: 5))) }
                // x-8 = 3 \to x = 8-3
                result.append((.sum([size, v.negated]), isNegative ? Mistake(.wrongInverse, hint + ": \(Expr.sum([v, size]).inline).", weight: 5)
                    : Mistake(.wrongSign, "Mind the order: \(size.inline) is subtracted from \(v.inline), so it is \(Expr.sum([v, size.negated]).inline).", weight: inner.unsigned.isNegative || v.variables.isEmpty && size.variables.isEmpty ? 5 : 7)))
            }
            return result
        }
    }

    /// `c\cdot u = v`
    private func factor(_ side: Expr, _ all: [Expr], isNegative: Bool) -> Step? {
        guard let i = all.firstIndex(where: { $0.depends(on: name) }) else { return nil }
        var rest = all
        let inner = rest.remove(at: i)
        guard !rest.contains(where: { $0.depends(on: name) }) else { return nil }
        // G\frac{Mm}{r^{2}} is one fraction.
        if case .quotient(let a, let b) = inner, b.depends(on: name), !a.depends(on: name) {
            func split(_ f: Expr) -> (Expr, Expr) { if case .quotient(let p, let q) = f { return (p, q) } else { return (f, .one) } }
            let parts = rest.map(split), top = Expr.multiply(parts.map(\.0) + [a]), below = Expr.multiply(parts.map(\.1) + [b])
            return quotient(side, isNegative ? top.negated : top, below)
        }
        let size = Expr.times(rest), c = isNegative ? Expr.negative(size) : size
        // (1-e^{2\pi i})J = r says nothing about J.
        if size.variables.isEmpty, size.complex([:]).size < 1e-12 { return nil }
        return Step(before: side, after: inner, undo: { .divide($0, c) }) { v in
            var result: [(Expr, Mistake)] = []
            func note(_ wrong: Expr, _ kind: MistakeKind, _ hint: String, _ weight: Int) { result.append((wrong, Mistake(kind, hint, weight: weight))) }
            let right = Expr.divide(v, c), hint = "\(inner.inline) is multiplied by \(c.inline), so divide both sides by \(c.inline)"
            if isNegative || v.unsigned.isNegative || v.variables.isEmpty && EquationDiagnosis.number(v) < 0 { note(right.negated, .wrongSign, "Check the sign when you divide by \(c.inline).", 6) }
            else if v.terms.count == 2, !v.variables.isEmpty { note(right.negated, .wrongSign, "Mind the order: it is \(shown(v).inline) that is divided by \(c.inline).", 7) }
            if let value = size.rational, !value.isInteger {
                result += Self.fraction(c, isNegative ? -value : value, of: inner, v)
            } else {
                note(.multiply([c, v]), .wrongInverse, hint + ". Do not multiply by it.", 6)
                note(v, .oneSided, hint + ". So far only one side is divided.", 6)
            }
            if !(size.rational.map { !$0.isInteger } ?? false) {
                note(v - c, .wrongInverse, hint + ". Do not subtract it.", 6)
                note(v + c, .wrongInverse, hint + ". Do not add it.", 5)
                note(.quotient(c, v), .wrongInverse, hint + ": \(shown(v).inline) goes above and \(c.inline) below.", size.rational == nil ? 5 : 6)
            }
            // x = \frac{\ln 5}{\ln 2} for 2x = \ln 5
            if let value = size.rational, value > .one, let log = v.unsigned.1.factors.first(where: { $0.numberInLogarithm != nil }), case .function(let name, _) = log {
                note(.divide(v, .function(name, size)), .wrongInverse, "\(hint), not by \(Expr.function(name, size).inline).", 7)
            }
            // h = \frac{3V}{\pi r} for a factor r^{2}
            for case .power(let base, let n) in rest where n.int ?? 0 > 1 {
                note(.multiply([right, .power(base, n - .one)]), .wrongInverse, "\(inner.inline) is multiplied by \(Expr.power(base, n).inline), not only by \(base.inline).", 6)
            }
            for (k, f) in rest.enumerated() where rest.count > 1 {
                let isFraction = f.rational.map { !$0.isInteger } ?? false
                if isFraction { result += Self.fraction(f, f.rational!, of: .times(rest.enumerated().filter { $0.offset != k }.map(\.element) + [inner]), .multiply([right, f])) } else {
                    let own = "\(inner.inline) is multiplied by \(f.inline), so divide both sides by \(f.inline)"
                    note(.multiply([right, f, f]), .wrongInverse, own + ". Do not multiply by it.", 6)
                    note(.multiply([right, f]), .oneSided, own + " as well.", 5)
                    for wrong in [.multiply([right, f]) - f, .multiply([.divide(v - f, c), f])] { note(wrong, .wrongInverse, own + ". Do not subtract it.", 6) }
                }
            }
            for (k, t) in v.terms.enumerated() where v.terms.count > 1 {
                let wrong = Expr.sum(v.terms.enumerated().map { $0.offset == k ? $0.element : .divide($0.element, c) })
                let back = size.rational.flatMap { $0.isInteger || c.hasDecimals ? nil : $0.inverse }
                note(wrong, .partOfSideDivided, back.map { "Put \(v.inline) in brackets: \(Expr(isNegative ? -$0 : $0).inline) multiplies all of it, also \(t.unsigned.1.inline)." } ?? "Divide every term by \(c.inline), also \(t.unsigned.1.inline).", v.variables.isEmpty && back != nil ? 5 : 7)
            }
            // x = \frac{c}{a}-b for x(a-b) = c
            for sum in rest where sum.terms.count == 2 {
                let whole = Expr.multiply([right, sum]), hint = "\(inner.inline) is multiplied by all of \(sum.inline), so all of it goes into the denominator."
                for (t, other) in [(sum.terms[0], sum.terms[1]), (sum.terms[1], sum.terms[0])] { note(.divide(whole, t) + other, .partOfSideDivided, hint, 6) }
            }
            // Something done to u before the factor is gone
            let first = "\(inner.inline) is multiplied by \(c.inline). Divide by \(c.inline) first, then undo "
            /// `3\ln x = 6 \to x = \frac{e^{6}}{3}`, or `e^{6}-3`, or `3e^{6}`
            func early(_ undone: Expr, _ name: String, _ redo: (Expr) -> Expr) {
                for wrong in [.divide(undone, c), undone - c, .multiply([c, undone])] { note(redo(wrong), .wrongInverse, first + name + ".", 7) }
            }
            switch inner {
            case .function(let f, _) where Self.inverse[f] != nil: early(.function(Self.inverse[f]!, v), "$\\\(f.rawValue)$") { .function(f, $0) }
            case .function(.ln, _): early(.power(.e, v), "$\\ln$") { .function(.ln, $0) }
            case .function(.log, _): early(.power(10, v), "$\\log$") { .function(.log, $0) }
            case .log(let base, _): early(.power(base, v), "the logarithm") { .log(base: base, $0) }
            case .root(let u, let n) where n.int != nil:
                let mistake = EquationDiagnosis.squaredFactor(size, side, tidy(.multiply([.power(c, n), u])), n.int!)
                note(.root(.divide(.power(v, n), c), index: n), mistake.kind, mistake.hint, 7)
            case .power(_, let n) where n.int.map { $0 > 1 } == true:
                note(.power(.root(v, index: n) - c, n), .wrongInverse, hint + ". Do not subtract it.", 6)
                note(.power(.divide(.root(v, index: n), c), n), .rootOfProduct, "Divide by \(c.inline) first, then take the root. Or take the root of \(size.inline) as well.", 7)
            case .power(let base, let n) where !n.variables.isEmpty && !base.depends(on: name):
                note(.power(base, .divide(Self.logarithm(base, v), c)), .logOfProduct, "Divide by \(c.inline) first, then take the logarithm: \(Expr.function(.ln, side).inline) is not $\(Expr.multiply([c, .function(.ln, inner)]).latex)$.", 7)
            default: break
            }
            return result
        }
    }

    /// `\frac{9}{5}u = v`: dividing by a fraction multiplies by its reciprocal.
    static func fraction(_ c: Expr, _ value: Rational, of unknown: Expr, _ v: Expr) -> [(Expr, Mistake)] {
        guard let back = value.inverse else { return [] }
        let (p, q) = (Expr(Rational(value.top)), Expr(Rational(value.bottom)))
        let hint: String
        if case .decimal = c.unsigned.1 { hint = "\(unknown.inline) is multiplied by \(c.inline), so divide both sides by \(c.inline)." }
        else if c.percentage != nil, let places = value.decimalPlaces { hint = "\(unknown.inline) is multiplied by \(c.inline), so divide both sides by \(Expr.decimal(value, places: places).inline)." }
        else if back.isInteger { hint = "Multiply both sides by \(Expr(back).inline) to remove the \(c.inline)." }
        else { hint = "\(unknown.inline) is multiplied by \(c.inline). To undo that, multiply both sides by the reciprocal \(Expr(back).inline)." }
        var isDecimal = false
        if case .decimal = c.unsigned.1 { isDecimal = true } else if c.percentage != nil { isDecimal = true }
        var result = [(Expr.multiply([c, v]), Mistake(.wrongInverse, isDecimal ? hint + " Do not multiply by it." : hint, weight: 7)), (v, Mistake(.oneSided, hint, weight: 6)), (v - c, Mistake(.wrongInverse, hint, weight: 5))]
        if !back.isInteger { result += [.multiply([q, v]), .multiply([p, v]), .divide(v, p)].map { ($0, Mistake(.wrongInverse, hint, weight: 5)) } }
        // -\frac{2}{3}x = 6 \to x = -6
        if c.unsigned.isNegative { result += [v.negated, .multiply([q.negated, v])].map { ($0, Mistake(.wrongInverse, hint, weight: 5)) } }
        return result
    }

    private func quotient(_ side: Expr, _ a: Expr, _ b: Expr) -> Step? {
        if a.depends(on: name) {
            guard !b.depends(on: name) else { return nil }
            return Step(before: side, after: a, undo: { .multiply([b, $0]) }) { v in
                let hint = "\(a.inline) is divided by \(b.inline), so multiply both sides by \(b.inline)"
                var result = [(Expr.quotient(v, b), Mistake(.wrongInverse, hint + ". Do not divide by it.", weight: 6)),
                              (v - b, Mistake(.wrongInverse, hint + ". Do not subtract it.", weight: 5)), (v + b, Mistake(.wrongInverse, hint + ". Do not add it.", weight: 5)),
                              (v, Mistake(.oneSided, "The denominator \(b.inline) is gone on one side only. Multiply both sides by it.", weight: 6))]
                // \frac{2x}{3} = 6 \to x = \frac{2}{3}\cdot 6
                if case let front = Expr.times(a.factors.filter { !$0.depends(on: name) }), !front.isOne, let whole = Expr.quotient(front, b).rational, !whole.isInteger {
                    let unknown = Expr.times(a.factors.filter { $0.depends(on: name) })
                    result.append((.divide(.multiply([front, front, v]), b), Mistake(.wrongInverse, "\(unknown.inline) is multiplied by \(Expr.quotient(front, b).inline). To undo that, multiply both sides by \(b.inline) and divide by \(front.inline).", weight: 7)))
                }
                // N_{0}e^{\lambda t} for N_{0}e^{-\lambda t} is another slip.
                if case .power = v {} else { result.append((.quotient(b, v), Mistake(.wrongInverse, hint + (v.rational?.isInteger == false ? ". \(v.inline) is not turned over." : ". Do not divide."), weight: 6))) }
                for f in b.factors where b.factors.count > 1 {
                    let own = "\(a.inline) is divided by \(f.inline), so multiply both sides by \(f.inline)"
                    result.append((.divide(.multiply([b, v]), .multiply([f, f])), Mistake(.wrongInverse, own + ". Do not divide by it.", weight: 6)))
                    result.append((.divide(.multiply([b, v]), f), Mistake(.oneSided, own + " as well.", weight: 5)))
                }
                for (k, t) in v.terms.enumerated() where v.terms.count > 1 {
                    result.append((.sum(v.terms.enumerated().map { $0.offset == k ? $0.element : .multiply([b, $0.element]) }), Mistake(.clearedOneTerm, "Multiply every term by \(b.inline), also \(t.unsigned.1.inline).", weight: 7)))
                }
                return result
            }
        }
        return Step(before: side, after: b, undo: { v in v.negated.isOne ? a.negated : .divide(a, v) }) { v in
            let product = "Multiplying both sides by \(b.inline) gives $\(Expr.multiply([v, b]).latex)=\(a.latex)$"
            var result = a.isOne ? [(v, Mistake(.wrongInverse, "This is still $\\frac{1}{\(b.latex)}$, not \(b.inline). Turn both sides over.", weight: 7))] : [(Expr.multiply([a, v]), Mistake(.wrongInverse, "\(b.inline) is in the denominator. \(product), so divide by \(v.inline) then. Do not multiply by it.", weight: 6)),
                    (.quotient(v, a), Mistake(.invertedWrongFraction, "\(product). So divide \(a.inline) by \(v.inline), not the other way round.", weight: 6)),
                    (a - v, Mistake(.wrongInverse, "\(product), so divide by \(v.inline). Do not subtract it.", weight: 5)),
                    (v - a, Mistake(.wrongInverse, "\(product), so divide by \(v.inline). Do not subtract.", weight: 4)),
                    (a, v.negated.isOne ? Mistake(.wrongSign, "\(product), so \(b.inline) is \(a.negated.inline).", weight: 6) : Mistake(.oneSided, "\(product), so \(v.inline) still has to be divided away.", weight: 5))]
            for (i, t) in a.terms.enumerated() where a.terms.count > 1 { result.append((.divide(.total(a.terms.enumerated().map { $0.offset == i ? $0.element.negated : $0.element }), v), Mistake(.wrongSign, "Check the sign of \(t.unsigned.1.inline).", weight: 5))) }
            // \frac{1}{f} = \frac{1}{g}+\frac{1}{b} \to f = g+b
            if v.terms.count > 1 { result.append((EquationDiagnosis.termwise(v.terms) { .divide(a, $0) }, Mistake(.addedFractions, "Turn over the whole side at once, not each term: put \(v.inline) over one denominator first.", weight: 8))) }
            return result
        }
    }

    // MARK: Powers, roots and functions

    private func power(_ side: Expr, _ a: Expr, _ n: Expr) -> Step? {
        guard let value = n.rational else { return n.variables.isEmpty ? nil : lettered(side, a, n) }
        guard !value.isZero else { return nil }
        guard value > .zero, value.isInteger else { return broken(side, a, n, value) }
        let count = value.int ?? 0, isEven = count != 0 && count % 2 == 0, isSquare = count == 2
        func signed(_ e: Expr) -> Expr { isEven && !e.isZero ? .multiply([.plusMinus, e]) : e }
        var step = Step(before: side, after: a, undo: { v in v.isZero ? .zero : signed(count > 1 ? .root(v, index: n) : v) }) { v in
            guard !v.isZero else { return [] }
            let hint = isSquare ? "Take the square root of both sides to undo the square" : "Take the root of both sides to undo the power"
            var result = [(signed(.quotient(v, n)), Mistake(.wrongInverse, hint + ". Do not divide by \(n.inline).", weight: 7)), (signed(v), Mistake(.oneSided, hint + ": the other side needs a root as well.", weight: 6)),
                          (signed(.power(v, n)), Mistake(.wrongInverse, hint + ". Do not raise it again.", weight: 5))]
            guard count > 1 else { return result }
            if !isEven, let value = v.rational ?? (v.unsigned.isNegative ? v.unsigned.1.rational.map { -$0 } : nil), let size = value.magnitude.root(count) {
                let other = Expr(value.isNegative ? size : -size)
                result.append((other, Mistake(.wrongSign, "\(Expr.power(other, n).inline) is \(Expr(-value).inline), not \(Expr(value).inline). An odd power keeps the sign.", weight: 7)))
            }
            if !isSquare { result.append((signed(.sqrt(v)), Mistake(.wrongInverse, "The power is \(n.inline), so take the root with the index \(n.inline), not a square root.", weight: 6))) }
            // \frac{E}{\frac{1}{2}m} is \frac{2E}{m}.
            let v = v.variables.isEmpty ? v : tidy(v)
            let all = "The root belongs to all of \(v.inline)"
            if case .quotient(let p, let q) = v {
                result.append((signed(.quotient(.root(p, index: n), q)), Mistake(.rootOfProduct, all + ", also to the denominator \(q.inline).", weight: 7)))
                if algebra.form(q)?.constant != .one { result.append((signed(.quotient(p, .root(q, index: n))), Mistake(.rootOfProduct, all + ", also to the numerator \(p.inline).", weight: 7))) }
            } else if v.unsigned.1.factors.count > 1 {
                for (k, f) in v.unsigned.1.factors.enumerated() {
                    let rest = v.unsigned.1.factors.enumerated().filter { $0.offset != k }.map(\.element)
                    result.append((signed(.multiply([f, .root(.times(rest), index: n)])), Mistake(.rootOfProduct, all + ", also to \(f.inline).", weight: 7)))
                }
            } else if case .sum(let terms) = v {
                result.append((signed(EquationDiagnosis.termwise(terms) { .root($0, index: n) }), Mistake(.rootOfSum, "The root of a sum is not the sum of the roots.", weight: 7)))
            }
            return result
        }
        if isEven, count > 0 { step.bound = isSquare ? "The square of a real number is never negative" : "An even power is never negative" }
        return step
    }

    /// `u^{n} = v`
    private func lettered(_ side: Expr, _ a: Expr, _ n: Expr) -> Step {
        Step(before: side, after: a, undo: { .root($0, index: n) }) { v in
            let hint = "To undo the power \(n.inline), take the root with the index \(n.inline) of both sides", all = "The root belongs to all of \(v.inline)"
            var result = [(Expr.quotient(v, n), Mistake(.wrongInverse, hint + ". Do not divide by \(n.inline).", weight: 7)), (.power(v, n), Mistake(.wrongInverse, hint + ". Do not raise it again.", weight: 6)),
                          (.sqrt(v), Mistake(.wrongInverse, hint + ", not a square root.", weight: 6))]
            // q = \sqrt[n]{\frac{b}{a}} for q^{n-1} = \frac{b}{a}
            for other in n.variables.sorted().map(Expr.variable) + [n - .one, n + .one] where algebra.form(other) != algebra.form(n) && algebra.form(other)?.constant != .one {
                result.append((.root(v, index: algebra.neat(other)), Mistake(.wrongInverse, "The power is \(n.inline), so take the root with the index \(n.inline), not \(algebra.neat(other).inline).", weight: 7)))
            }
            // u = 3 next to u^{n} = 3 may be a second thing that is known.
            if !v.variables.isEmpty { result.append((v, Mistake(.oneSided, hint + ".", weight: 6))) }
            if case .quotient(let p, let q) = v {
                result.append((.quotient(.root(p, index: n), q), Mistake(.rootOfProduct, all + ", also to the denominator \(q.inline).", weight: 7)))
                result.append((.quotient(p, .root(q, index: n)), Mistake(.rootOfProduct, all + ", also to the numerator \(p.inline).", weight: 7)))
            }
            return result
        }
    }

    /// `u^{\frac{2}{3}} = v` and `u^{-2} = v`
    private func broken(_ side: Expr, _ a: Expr, _ n: Expr, _ value: Rational) -> Step? {
        guard let back = value.inverse else { return nil }
        let isEven = value.top % 2 == 0
        func signed(_ e: Expr) -> Expr { isEven ? .multiply([.plusMinus, e]) : e }
        let hint: String
        if value.isInteger { hint = "A negative exponent means a fraction: \(side.inline) is \(Expr.quotient(.one, .raise(a, Expr(-value))).inline)." }
        else { hint = "To undo the power \(n.inline), raise both sides to the power \(Expr(back).inline)." }
        return Step(before: side, after: a, undo: { v in v.isZero ? .zero : signed(.power(v, Expr(back))) }) { v in
            guard !v.isZero else { return [] }
            var wrong: [(Expr, String)] = [(.multiply([n, v]), value.isInteger ? "" : " Do not multiply by it."), (.quotient(v, n), value.isInteger ? "" : " Do not divide by it."), (.power(v, n), value.isInteger ? "" : " Do not raise it to \(n.inline) again."), (v, ""), (.power(v, .number(-back)), "")]
            if value.isInteger { wrong += [(.negative(.power(v, .number(-back))), ""), (v.negated, ""), (.quotient(v, .number(-value)), "")] }
            return wrong.map { (signed($0.0), Mistake(value.isInteger ? .negativeExponent : .wrongInverse, hint + $0.1, weight: 7)) }
        }
    }

    private func root(_ side: Expr, _ a: Expr, _ n: Expr) -> Step? {
        guard let count = n.int, count > 1 else { return nil }
        let isSquare = count == 2
        var step = Step(before: side, after: a, undo: { v in if case .root(let u, n) = v { return u } else { return .power(v, n) } }) { v in
            var result = [(v, Mistake(.oneSided, isSquare ? "Square both sides to remove the root, not only one." : "Raise both sides to the power \(n.inline) to remove the root.", weight: 7)),
                          (.multiply([n, v]), Mistake(.wrongInverse, "Undo the root by raising to the power \(n.inline), not by multiplying.", weight: 6)),
                          (.root(v, index: n), Mistake(.wrongInverse, "Undo the root by raising to the power \(n.inline), not by taking another root.", weight: 5))]
            if !isSquare { result.append((.power(v, .two), Mistake(.wrongInverse, "The root has the index \(n.inline), so raise to the power \(n.inline), not \(Expr.two.inline).", weight: 6))) }
            // v = \sqrt{2gh} \to v^{2} = 4gh
            let inside = { () -> [Expr] in if case .quotient(let p, _) = a.unsigned.1 { return p.factors } else { return a.unsigned.1.factors } }()
            for f in inside where inside.count > 1 && !f.isOne {
                result.append((.divide(.power(v, n), .power(f, n - .one)), Mistake(.wrongInverse, "\(isSquare ? "Squaring" : "The power \(n.latex)") removes the root and nothing else: \(Expr.power(side, n).inline) is just \(a.inline).", weight: 6)))
            }
            let factors = v.unsigned.1.factors
            for (k, f) in factors.enumerated() where factors.count > 1 && !f.isOne {
                let rest = factors.enumerated().filter { $0.offset != k }.map(\.element)
                result.append((.multiply([f, .power(.times(rest), n)]), Mistake(.powerOfProduct, "\(isSquare ? "Square" : "Raise") every factor\(isSquare ? "" : " to the power \(n.latex)"), also \(f.inline).", weight: 7)))
            }
            if case .quotient(let p, let q) = v {
                result.append((.quotient(.power(p, n), q), Mistake(.powerOfProduct, "The power belongs to the whole fraction, also to the denominator \(q.inline).", weight: 7)))
                result.append((.quotient(p, .power(q, n)), Mistake(.powerOfProduct, "The power belongs to the whole fraction, also to the numerator \(p.inline).", weight: 7)))
            }
            if case .sum(let terms) = v, isSquare {
                let hint = "Squaring a sum gives a middle term: \(Expr.power(v, n).inline) is \(tidy(.power(v, n)).inline)."
                result.append((.sum(terms.map { .power($0, n) }), Mistake(.powerOfSum, hint, weight: 7)))
                result.append((EquationDiagnosis.termwise(terms) { .power($0, n) }, Mistake(.powerOfSum, hint, weight: 7)))
            }
            return result
        }
        if count % 2 == 0 { step.bound = isSquare ? "A square root is never negative" : "This root is never negative" }
        return step
    }

    private func exponential(_ side: Expr, _ base: Expr, _ n: Expr) -> Step? {
        guard !base.depends(on: name), base.rational.map({ !$0.isNegative && !$0.isZero && !$0.isOne }) ?? true else { return nil }
        var step = Step(before: side, after: n, undo: { Self.logarithm(base, $0) }) { v in Self.exponent(base, n, v, shown) }
        if base.variables.isEmpty { (step.bound, step.isPositive) = ("\(side.inline) is always positive", true) }
        return step
    }

    private func function(_ side: Expr, _ f: MathFunction, _ a: Expr) -> Step? {
        switch f {
        case .ln: return Step(before: side, after: a, undo: { Self.raised(.e, $0) }) { v in Self.logarithm(.e, a, v) }
        case .log: return Step(before: side, after: a, undo: { Self.raised(10, $0) }) { v in Self.logarithm(10, a, v) }
        case .exp:
            var step = Step(before: side, after: a, undo: { .function(.ln, $0) }) { v in Self.exponent(.e, a, v, shown) }
            (step.bound, step.isPositive) = ("\(side.inline) is always positive", true)
            return step
        case .abs:
            var step = Step(before: side, after: a, undo: { $0.isZero ? .zero : .multiply([.plusMinus, $0]) }) { _ in [] }
            step.bound = "An absolute value is never negative"
            return step
        case .sin, .cos, .tan: return Step(before: side, after: a, undo: { .function(Self.inverse[f]!, $0) }) { v in Self.angle(f, a, v) }
        case .arcsin, .arccos, .arctan:
            let wave = Self.inverse.first { $0.value == f }!.key
            return Step(before: side, after: a, undo: { .function(wave, $0) }) { v in Self.wave(f, wave, a, v) }
        default: return nil
        }
    }

    // MARK: Slips in undoing a function

    static let inverse: [MathFunction: MathFunction] = [.sin: .arcsin, .cos: .arccos, .tan: .arctan]

    /// `b^{v}`, where `10^{\log a+x\log c}` is `ac^{x}`
    static func raised(_ base: Expr, _ v: Expr) -> Expr {
        func isInverse(_ f: Expr) -> Bool {
            switch f {
            case .function(.ln, _): return base == .e
            case .function(.log, _): return base == .number(10)
            case .log(let b, _): return b == base
            default: return false
            }
        }
        var above: [Expr] = [], below: [Expr] = [], rest: [Expr] = []
        for t in v.terms {
            let (isNegative, size) = t.unsigned
            guard let k = size.factors.firstIndex(where: isInverse), let u = size.factors[k].children.last else { rest.append(t); continue }
            let n = Expr.times(size.factors.enumerated().filter { $0.offset != k }.map(\.element))
            if isNegative { below.append(.raise(u, n)) } else { above.append(.raise(u, n)) }
        }
        if !rest.isEmpty { above.append(.power(base, .total(rest))) }
        return below.isEmpty ? .times(above) : .quotient(.times(above), .times(below))
    }

    static func logarithm(_ base: Expr, _ v: Expr) -> Expr { base == .e ? .function(.ln, v) : base == .number(10) ? .function(.log, v) : .log(base: base, v) }

    /// `b^{n} = v`: values for n.
    static func exponent(_ base: Expr, _ n: Expr, _ v: Expr, _ shown: (Expr) -> Expr) -> [(Expr, Mistake)] {
        let hint = "The unknown is in the exponent. Take the logarithm of both sides", ln = { (e: Expr) in Expr.function(.ln, e) }
        var result = [(Expr.quotient(v, base), Mistake(.wrongInverse, hint + ". Do not divide by \(base.inline).", weight: 7)), (.root(v, index: base), Mistake(.wrongInverse, hint + ". A root undoes $x^{n}$, not $a^{x}$.", weight: 5)),
                      (v, Mistake(.oneSided, hint + ", also of \(shown(v).inline).", weight: 6)), (.power(.e, v), Mistake(.wrongInverse, hint + ". Another power does not undo it.", weight: 6)),
                      (v - base, Mistake(.wrongInverse, hint + ". Do not subtract \(base.inline).", weight: 5))]
        // (\frac{1}{2})^{x} = 8 \to x = 3
        if let b = base.rational, b < .one, b.top.isOne {
            result.append((logarithm(base, v).negated, Mistake(.negativeExponent, "\(Expr.power(base, n).inline) is $\(Expr.power(Expr(Rational(b.bottom)), .negative(n)).latex)$. Mind the minus in this exponent.", weight: 7)))
        }
        if base != .e {
            result.append((.quotient(ln(base), ln(v)), Mistake(.logBase, "\(n.inline) is the logarithm of \(shown(v).inline) to the base \(base.inline), so it is $\\frac{\(ln(shown(v)).latex)}{\(ln(base).latex)}$ and not the other way round.", weight: 6)))
            result.append((ln(v), Mistake(.logBase, "The base is \(base.inline), so divide by $\\ln \(base.latex)$ as well.", weight: 6)))
            result.append((.function(.log, v), Mistake(.logBase, "The base is \(base.inline), so divide by $\\log \(base.latex)$ as well.", weight: 6)))
            for name in [MathFunction.ln, .log] { result.append((.function(name, .quotient(v, base)), Mistake(.logQuotient, "$\\frac{\\\(name.rawValue) a}{\\\(name.rawValue) b}$ is neither $\\\(name.rawValue)\\frac{a}{b}$ nor $\\\(name.rawValue) a-\\\(name.rawValue) b$.", weight: 6))) }
            result.append((.multiply([ln(v), ln(base)]), Mistake(.logBase, "\(n.inline) is multiplied by $\\ln \(base.latex)$, so divide by it.", weight: 6)))
        }
        if case .quotient(let p, let q) = v { result.append((.quotient(logarithm(base, p), q), Mistake(.logQuotient, "The logarithm belongs to all of \(v.inline), not only to the numerator.", weight: 7))) }
        // e^{y} = x+1 \to y = \ln x+1
        guard v.terms.count > 1 else { return result }
        result += parts(of: v) { logarithm(base, $0) }.map { ($0.1, Mistake(.logOfSum, "The logarithm belongs to the whole side: \(EquationDiagnosis.equation(n, logarithm(base, v))).", weight: 7)) }
        if v.terms.allSatisfy({ !$0.unsigned.isNegative }) { result.append((EquationDiagnosis.termwise(v.terms) { logarithm(base, $0) }, Mistake(.logOfSum, "The logarithm of a sum is not the sum of the logarithms. It stays \(logarithm(base, v).inline).", weight: 7))) }
        return result
    }

    /// `\log_{b}u = v`: values for u.
    static func logarithm(_ base: Expr, _ u: Expr, _ v: Expr) -> [(Expr, Mistake)] {
        let isNatural = base == .e, rule = isNatural ? "$\\ln a=c$ means $a=e^{c}$" : base == .number(10) ? "$\\log a=c$ means $a=10^{c}$" : "$\\log_{b}a=c$ means $a=b^{c}$"
        let hint = rule + ", here \(EquationDiagnosis.equation(u, .power(base, v)))."
        // \ln(x+1) = \ln 5 \to x+1 = \ln 5
        let inside = { () -> Expr? in if case .function(.ln, let w) = v { return isNatural ? w : nil } else if case .function(.log, let w) = v { return base == .number(10) ? w : nil } else if case .log(base, let w) = v { return w } else { return nil } }()
        // \ln y = x+1 \to y = e^{x}+1
        var sums = v.terms.count > 1 && !v.hasLogarithm ? parts(of: v) { raised(base, $0) }.map { ($0.1, Mistake(.wrongInverse, "All of \(v.inline) goes into the exponent: \(EquationDiagnosis.equation(u, .power(base, v))).", weight: 7)) } : []
        if v.terms.count > 1, !v.hasLogarithm { sums.append((EquationDiagnosis.termwise(v.terms) { .power(base, $0) }, Mistake(.addedExponents, "A sum in the exponent gives a product, not a sum: $a^{m+n}=a^{m}\\cdot a^{n}$.", weight: 7))) }
        // \ln x = \ln 5 \to x = e^{5}
        if let inside { sums.append((.power(base, inside), EquationDiagnosis.undone(base, v, inside))) }
        return sums + [(.multiply([base, v]), Mistake(.logBase, hint + " It is a power, not a product.", weight: 7)), (.power(v, base), Mistake(.logBase, hint + " Base and exponent are swapped.", weight: v.isOne ? 1 : 7)),
                (v, inside != nil ? EquationDiagnosis.oneLogarithm : Mistake(.oneSided, hint, weight: 6)), (.quotient(v, base), Mistake(.logBase, hint, weight: 5)), (base, Mistake(.logBase, hint, weight: 5)), (.log(base: base, v), Mistake(.wrongInverse, hint, weight: 5)),
                (.power(isNatural ? 10 : .e, v), Mistake(.logBase, isNatural ? "$\\ln$ has the base $e$." : "The base of this logarithm is \(base.inline), not $e$.", weight: 6))]
    }

    /// The function on one term of a side only: `\ln x+1` and `x+\ln 1` for `\ln(x+1)`
    static func parts(of v: Expr, _ change: (Expr) -> Expr) -> [(Int, Expr)] {
        v.terms.indices.map { i in (i, .sum(v.terms.enumerated().map { $0.offset != i ? $0.element : $0.element.unsigned.isNegative ? .negative(change($0.element.unsigned.1)) : change($0.element) })) }
    }

    /// `\arctan u = v`: values for u.
    static func wave(_ name: MathFunction, _ undo: MathFunction, _ u: Expr, _ v: Expr) -> [(Expr, Mistake)] {
        let right = EquationDiagnosis.equation(u, .function(undo, v)), hint = "$\\\(undo.rawValue)$ undoes $\\\(name.rawValue)$, and it belongs to the whole side: \(right)."
        return [(v, Mistake(.oneSided, "Undo $\\\(name.rawValue)$ on both sides: \(right).", weight: 6)), (.function(name, v), Mistake(.wrongInverse, "$\\\(undo.rawValue)$ undoes $\\\(name.rawValue)$: \(right).", weight: 6)),
                (.quotient(.one, .function(undo, v)), Mistake(.wrongInverse, "$\\\(undo.rawValue)$ undoes $\\\(name.rawValue)$: \(right).", weight: 6))]
            + (v.terms.count > 1 ? parts(of: v) { .function(undo, $0) }.map { ($0.1, Mistake(.functionOfSum, hint, weight: 7)) } : [])
    }

    /// `\sin u = v`: values for u.
    static func angle(_ name: MathFunction, _ u: Expr, _ v: Expr) -> [(Expr, Mistake)] {
        guard let undo = inverse[name] else { return [] }
        let hint = "$\\\(name.rawValue)$ is a function, not a factor. Undo it with $\\\(undo.rawValue)$."
        // x = 0 for \cos x = 0 comes from anywhere.
        var result = (v.isZero ? [] : [(Expr.quotient(v, .function(name, .one)), Mistake(.functionIsNotFactor, hint, weight: 5))]) + [(.function(name, v), Mistake(.wrongInverse, hint, weight: 5))]
        if v.terms.count > 1 { result += parts(of: v) { .function(undo, $0) }.map { ($0.1, Mistake(.functionOfSum, "$\\\(undo.rawValue)$ belongs to the whole side: \(EquationDiagnosis.equation(u, .function(undo, v))).", weight: 7)) } }
        for (other, inner) in inverse.sorted(by: { $0.key.rawValue < $1.key.rawValue }) where other != name && !v.isZero { result.append((.function(inner, v), Mistake(.trigValue, "This angle belongs to $\\\(other.rawValue)$, not to $\\\(name.rawValue)$.", weight: 4))) }
        return result
    }
}
