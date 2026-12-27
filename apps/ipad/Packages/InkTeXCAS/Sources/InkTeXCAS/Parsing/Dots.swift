import Foundation

/// Sums with dots in them, such as `1+2+3+\cdots+n`: the first terms and the last one tell what the others are.
extension Expr {
    /// The index of a sum that was written with dots, which is also printed that way.
    static let dots = "\\cdots"

    /// The sum of `lead`, everything the dots stand for, and `last`. `nil` if that is not plain.
    static func dotted(_ lead: [Expr], _ last: Expr) -> Expr? {
        guard lead.count > 1, lead.count < 8, !last.hasOpenPart, !lead.contains(where: \.hasOpenPart) else { return nil }
        func fits(_ term: Expr, from start: Int) -> Bool {
            lead.enumerated().allSatisfy { i, e in Compare.values(term.replacing(dots, with: Expr(start + i)), e).isEqual }
        }
        let k = Expr.variable(dots), names = last.variables.subtracting(lead.variables)
        if let n = names.first, names.count == 1 {
            let term = last.replacing(n, with: k)
            if let start = [1, 0, 2].first(where: { fits(term, from: $0) }) { return .series(term, by: dots, from: Expr(start), to: .variable(n), isProduct: false) }
            // 1+2+\cdots+2n
            guard let a = lead[0].rational, let b = lead[1].rational, case let step = b - a, !step.isZero else { return nil }
            let even = Expr.add([lead[0], .multiply([Expr(step), k])]), count = Expr.divide(last - lead[0], Expr(step)), algebra = Algebra()
            guard fits(even, from: 0), (1...4).allSatisfy({ i in algebra.form(count.replacing(n, with: Expr(i)))?.constant?.isInteger == true }), let end = algebra.form(count) else { return nil }
            return .series(even, by: dots, from: .zero, to: algebra.expr(end), isProduct: false)
        }
        guard names.isEmpty else { return nil }
        // 1^{2}+2^{2}+\cdots+10^{2}
        var steps: Int?
        let start = lead.count - 2
        guard let term = pattern(lead[start], lead[start + 1], last, start, &steps), let count = steps, count + start > lead.count, count < 10_000, fits(term, from: 0) else { return geometric(lead, last) }
        // 2+4+\cdots+64 could go on by doubling as well.
        if lead.count == 2, geometric(lead, last) != nil { return nil }
        return .series(term, by: dots, from: .zero, to: Expr(count + start), isProduct: false)
    }

    /// The term with the number `k`, if the numbers in `a` and `b`, its neighbours at `start` and `start+1`, go on evenly up to `last`.
    private static func pattern(_ a: Expr, _ b: Expr, _ last: Expr, _ start: Int, _ steps: inout Int?) -> Expr? {
        if a == b, b == last { return a }
        if let p = a.int, let q = b.int, let r = last.int, case .number = a {
            guard q != p, (r - p) % (q - p) == 0, case let count = (r - p) / (q - p), count > 1, steps == nil || steps == count else { return nil }
            steps = count
            return .add([Expr(p - start * (q - p)), .multiply([Expr(q - p), .variable(dots)])])
        }
        let (x, y, z) = (a.children, b.children, last.children)
        guard !x.isEmpty, x.count == y.count, y.count == z.count, a.with(y) == b, a.with(z) == last else { return nil }
        var parts: [Expr] = []
        for i in x.indices {
            guard let part = pattern(x[i], y[i], z[i], start, &steps) else { return nil }
            parts.append(part)
        }
        return a.with(parts)
    }

    /// `1+2+4+\cdots+64`
    private static func geometric(_ lead: [Expr], _ last: Expr) -> Expr? {
        guard let a = lead[0].rational, let b = lead[1].rational, let z = last.rational, let ratio = b.divided(by: a), !ratio.isZero, ratio != .one, ratio != -1 else { return nil }
        for (i, e) in lead.enumerated() where e.rational != ratio.raised(to: i).map({ a * $0 }) { return nil }
        guard let count = (lead.count..<64).first(where: { n in ratio.raised(to: n).map { a * $0 } == z }) else { return nil }
        return .series(.multiply([lead[0], .power(Expr(ratio), .variable(dots))]), by: dots, from: .zero, to: Expr(count), isProduct: false)
    }

    /// `1+2+\cdots+n` for the sum over an index that is only called `\cdots`.
    var withDots: (first: Expr, second: Expr, last: Expr)? {
        guard case .series(let a, Expr.dots, let from, let to, false) = self, let start = from.int else { return nil }
        return (a.replacing(Expr.dots, with: from).neat, a.replacing(Expr.dots, with: Expr(start + 1)).neat, a.replacing(Expr.dots, with: to).neat)
    }
}
