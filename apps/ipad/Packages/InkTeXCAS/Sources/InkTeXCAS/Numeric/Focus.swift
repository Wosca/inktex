import Foundation

/// Points for expressions that vanish or grow beyond all bounds in ordinary samples.
extension Env {
    /// Points where every power has a size that tells something: `t` about 0.0005 for `e^{-2000t}`, `x` close to 1 for `x^{12000}`. `nil` if ordinary samples will do.
    static func focused(on all: [Expr], _ names: Set<String>, _ integers: Set<String> = []) -> Env? {
        let exponents = all.exponents
        guard !exponents.isEmpty else { return nil }
        var env = sample(names, integers: integers), free = names.subtracting(integers)
        let sizes = exponents.compactMap { u in u.typicalSize(env).map { (u, abs(log($0))) } }.sorted { $0.1 > $1.1 }
        // Those furthest from 1 come first, as they leave the least choice.
        for (u, _) in sizes {
            guard let size = u.typicalSize(env), size > 20 || size < 1e-4 else { continue }
            for name in u.variables.intersection(free).sorted() {
                guard let value = env.focus(name, of: u) else { continue }
                env.set(name, value)
                free.remove(name)
                break
            }
        }
        return free.count + integers.intersection(names).count < names.count ? env : nil
    }

    /// Values of a letter for which an exponent is between 0.4 and 2.3 in size. Lanes without one are not a number.
    private func focus(_ name: String, of u: Expr) -> Lanes? {
        var env = self
        func size(_ x: Eight) -> Eight {
            env.set(name, Lanes(v: x, e: .zero))
            return Lanes.magnitude(u.lanes(&env).v)
        }
        let goals = Eight(0.4, 0.7, 1.1, 1.6, 2.3, 0.5, 0.9, 1.4), directions = Eight(1, 1, 1, 1, 1, -1, -1, -1)
        for centre in centres(name, of: u) {
            var low = Eight(repeating: -30), high = Eight(repeating: 30)
            func point(_ power: Eight) -> Eight {
                var x = centre
                for i in 0..<8 { x[i] += directions[i] * pow(10, power[i]) }
                return x
            }
            let isReached = size(point(low)) .< goals
            for _ in 0..<12 {
                let middle = (low + high) / 2, isBelow = size(point(middle)) .< goals
                low.replace(with: middle, where: isBelow)
                high.replace(with: middle, where: .!isBelow)
            }
            var x = point(low)
            let found = size(x)
            x.replace(with: .nan, where: .!(isReached .& (found .> goals / 4) .& (found .< goals * 4)))
            if (0..<8).filter({ x[$0].isFinite }).count >= 3 { return Lanes(v: x, e: .zero) }
        }
        return nil
    }

    /// Where an exponent may be zero: 500 in `2x-1000` and in `-(x-500)^{2}`, 1 for the base of `x^{12000}`, and 0.
    private func centres(_ name: String, of u: Expr) -> [Eight] {
        var env = self, result: [Eight] = []
        func value(_ e: Expr, _ x: Double) -> Eight {
            env.set(name, Lanes(x))
            return e.lanes(&env).v
        }
        for e in [u] + u.children.compactMap({ if case .function(.ln, .function(.abs, let base)) = $0 { return base - .one } else { return nil } }) {
            let start = value(e, 0), slope = value(e, 1) - start, bend = value(e, 2) - start - 2 * slope
            if all(Lanes.magnitude(bend) .<= 1e-9 * Lanes.magnitude(slope)), all(slope .!= 0) { result.append(-start / slope) }
        }
        result.append(.zero)
        for number in u.writtenNumbers.map(\.double).sorted().prefix(3) { result += [Eight(repeating: number), Eight(repeating: -number)] }
        return result
    }
}

extension [Expr] {
    /// `-2000t` for `e^{-2000t}`: what decides how fast the powers in these expressions grow or vanish.
    var exponents: Set<Expr> {
        var result: Set<Expr> = []
        for e in self { e.visit { if let u = $0.growth { result.insert(u) } } }
        return result
    }
}

extension Expr {
    /// `e^{-1000}` as `e^{-1}`: with all exponents divided by the same number, two calculations with powers of `e` stay equal if they are. `nil` if they are small as they stand, or not fractions.
    static func withSmallExponents(_ all: [Expr]) -> [Expr]? {
        func exponent(_ e: Expr) -> Expr? {
            switch e {
            case .function(let name, let u) where [.exp, .sinh, .cosh, .tanh, .sech, .csch, .coth].contains(name): return u
            case .power(.constant(.e), let n): return n
            default: return nil
            }
        }
        var largest = 0.0, isPlain = true
        func visit(_ e: Expr) {
            if e == .constant(.e) || e.usesCalculus { isPlain = false }
            guard let u = exponent(e) else { return e.children.forEach(visit) }
            if let value = u.fractionValue { largest = max(largest, abs(value.double)) } else { isPlain = false }
        }
        all.forEach(visit)
        guard isPlain, largest > 20, let scale = Rational(1, Int(clamped: largest.rounded(.up))) else { return nil }
        return all.map { e in
            e.map { node in
                guard let u = exponent(node), let value = u.fractionValue else { return node }
                if case .function(let name, _) = node { return .function(name, Expr(value * scale)) } else { return .power(.constant(.e), Expr(value * scale)) }
            }
        }
    }

    /// `-2000t` for `e^{-2000t}` and `12000\ln|x|` for `x^{12000}`
    fileprivate var growth: Expr? {
        switch self {
        case .function(let name, let u) where [.exp, .sinh, .cosh, .tanh, .sech, .csch, .coth].contains(name): return u.variables.isEmpty ? nil : u
        case .power(let a, let n):
            guard !(n.rational.map { $0.magnitude <= 12 } ?? false), !a.variables.isEmpty || !n.variables.isEmpty else { return nil }
            return a == .constant(.e) ? n : .product([n, .function(.ln, .function(.abs, a))])
        default: return nil
        }
    }

    /// The size in the middle of eight samples.
    fileprivate func typicalSize(_ env: Env) -> Double? {
        var env = env
        let v = Lanes.magnitude(lanes(&env).v), sizes = (0..<8).map { v[$0] }.filter { $0.isFinite && $0 > 0 }.sorted()
        return sizes.count < 3 ? nil : sizes[sizes.count / 2]
    }
}
