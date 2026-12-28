import Foundation

/// Where a power series has a value: `\sum_{n=1}^{\infty}\frac{(x-3)^{n}}{n\cdot 2^{n}}` has the centre 3 and the radius 2.
struct ConvergenceRange {
    let letter: String, centre: Double, radius: Double
    private let term: Expr, index: String
    /// `|x-3|`
    private let distance: String

    init?(_ series: Expr) {
        guard case .series(let a, let n, _, .infinity, false) = series, case let letters = a.variables.subtracting([n]), letters.count == 1, let x = letters.first, !a.hasUnknownFunction, !a.usesCalculus else { return nil }
        var powers: Set<[Expr]> = []
        a.visit { if case .power(let base, let k) = $0, base.depends(on: x), k.depends(on: n) { powers.insert([base, k]) } }
        guard powers.count == 1, let power = powers.first else { return nil }
        let front = a.map { $0 == .power(power[0], power[1]) ? .one : $0 }
        // (2x-1)^{3n}: the base is linear in x, the exponent in n.
        func line(_ e: Expr, _ name: String) -> (start: Double, slope: Double)? {
            let values = [0.0, 1, 2].map { e.number([name: $0]) }
            guard e.variables == [name], values.allSatisfy(\.isFinite), abs(values[2] - 2 * values[1] + values[0]) < 1e-9, abs(values[1] - values[0]) > 1e-9 else { return nil }
            return (values[0], values[1] - values[0])
        }
        guard !front.depends(on: x), let base = line(power[0], x), let count = line(power[1], n), count.slope > 0 else { return nil }
        func ratio(_ k: Double) -> Double { abs(front.number([n: k + 1]) / front.number([n: k])) }
        let (near, far) = (ratio(40), ratio(80))
        guard near.isFinite, far.isFinite, near > 0, far > 0 else { return nil }
        // A ratio such as \frac{1}{n+1} halves from 40 to 80; one that goes to a number hardly changes.
        let goal = far < 0.7 * near ? 0 : far > 1.4 * near ? .infinity : 2 * far - near
        (letter, term, index) = (x, a, n)
        let size = pow(1 / goal, 1 / count.slope) / abs(base.slope)
        (centre, radius) = (base.start == 0 ? 0 : -base.start / base.slope, Self.fraction(size).map { Double($0) / Double($1) } ?? size)
        distance = centre == 0 ? "|\(x)|" : "|\(x)\(centre > 0 ? "-" : "+")\(Difference.text(abs(centre)))|"
    }

    /// A simple fraction nearby: the ratios only come close to their limit.
    private static func fraction(_ x: Double) -> (Int, Int)? {
        guard x < 1e6, let below = (1...12).first(where: { abs(x * Double($0) - (x * Double($0)).rounded()) < 1e-3 * Double($0) }) else { return nil }
        return (Int((x * Double(below)).rounded()), below)
    }

    private enum Verdict { case converges, interval, diverges }

    /// `\sum_{n=0}^{\infty}x^{n}` for `\sum_{n=0}^{\infty}x^{n}\text{ converges for }|x| < 1`
    static func series(in latex: String) -> Expr? {
        guard latex.contains("\\sum"), let words = latex.range(of: "\\text"), let line = try? LineParser.parse(String(latex[..<words.lowerBound])), line.steps.count == 1, let sides = line.steps[0].claim.chain?.exprs, sides.count == 1 else { return nil }
        return sides[0]
    }

    private static let glue: Set<String> = [
        "the", "this", "series", "sum", "power", "it", "is", "for", "if", "when", "only", "all", "every", "x", "and", "so", "hence", "thus", "therefore", "then", "absolutely", "of", "interval", "radius", "on", "in", "where", "with",
        "die", "reihe", "potenzreihe", "für", "wenn", "falls", "ist", "somit", "also", "daher", "absolut", "der", "das", "und", "im", "auf", "alle",
    ]

    /// `R = 2`, `\text{converges for }|x| < 2`, `|x| < 2`. `nil` if the line says something else.
    func judge(_ latex: String, _ algebra: Algebra) -> Finding? {
        guard let pieces = Piece.all(latex, letter), pieces.count < 12 else { return nil }
        var claims: [(verdict: Verdict?, parts: [String], isOr: Bool)] = [], isRadius = false, isOr = false, isForAll = false, startsWithZone = false
        for piece in pieces {
            switch piece {
            case .arrow: break
            case .joint(let other): isOr = other
            case .words(let words):
                let about = words.filter { $0.contains("verg") }
                guard about.count < 2, words.allSatisfy({ $0.contains("verg") || Self.glue.contains($0) }) else { return nil }
                isForAll = words.contains { ["all", "alle", "every"].contains($0) }
                if words.contains("radius") || words.contains("konvergenzradius") { isRadius = true } else if let word = about.first {
                    let verdict = word.hasPrefix("div") ? Verdict.diverges : words.contains("interval") || word.hasSuffix("bereich") ? .interval : .converges
                    // |x| < 1 \Rightarrow\text{converges}
                    if startsWithZone, claims.last?.verdict == nil { claims[claims.count - 1].verdict = verdict } else { claims.append((verdict, [], false)) }
                }
            case .maths(let maths):
                // \sum_{n=0}^{\infty}x^{n} = \frac{1}{1-x}
                if maths.contains("\\sum"), maths.replacingOccurrences(of: #"_\{[^{}]*\}"#, with: "", options: .regularExpression).contains("=") { return nil }
                if maths.contains("\\sum") || maths == letter && isForAll && !claims.isEmpty { continue }
                if let finding = judge(radius: maths, isRadius) { return pieces.allSatisfy { if case .maths(let other) = $0 { return other == maths || other.contains("\\sum") } else { return true } } ? finding : nil }
                guard maths.contains(where: { "<>\\".contains($0) }), !isRadius else { return nil }
                if claims.isEmpty { startsWithZone = true }
                if startsWithZone, claims.last.map({ $0.verdict != nil }) != false { claims.append((nil, [], false)) }
                if maths != letter + "\\in\\mathbb{R}" { claims[claims.count - 1].parts.append(maths) }
                claims[claims.count - 1].isOr = isOr
                isOr = false
            }
        }
        var result: Finding?
        for claim in claims {
            guard let zone = Zone(claim.parts, letter, isOr: claim.isOr), let finding = judge(zone, claim.verdict, algebra) else { return nil }
            if claim.verdict == nil, claims.count > 1 || claim.parts.isEmpty { return nil }
            result = result.map { Finding.worse($0, finding) } ?? finding
        }
        return result
    }

    /// `R = \frac{1}{2}`, or the number alone behind the words
    private func judge(radius maths: String, _ isNamed: Bool) -> Finding? {
        guard let line = try? LineParser.parse(maths), line.steps.count == 1, line.steps[0].conditions.isEmpty, let chain = line.steps[0].claim.chain, chain.relations.allSatisfy(\.claimsEquality), chain.sides.count < 3, let name = chain.sides.count == 2 ? chain.left?.expr.name : isNamed ? "" : nil, ["", "R", "\\rho"].contains(name) || name == "r" && isNamed, let value = chain.exprs.last, value.variables.isEmpty else { return nil }
        let given = value.isInfinite ? Double.infinity : value.number()
        guard !given.isNaN, given >= 0 else { return nil }
        if given == radius || abs(given - radius) < 0.006 * radius { return .correct() }
        guard !radius.isFinite || !given.isFinite || abs(given - radius) > 0.05 * max(radius, given) else { return .silent }
        let isTurned = radius.isFinite && radius > 0 && abs(given * radius - 1) < 0.01
        let hint = "The ratio of two terms in a row has to go to a number below $1$: solve that for $\(distance)$."
        return .wrong(Mistake(.series, isTurned ? "This is upside down. " + hint : hint, weight: 6), correction: written.map { (name.isEmpty ? "" : name + "=") + $0 })
    }

    /// The radius as LaTeX, if it is a simple fraction
    private var written: String? {
        guard radius.isFinite else { return "\\infty" }
        return Self.fraction(radius).map { above, below in below == 1 ? "\(above)" : "\\frac{\(above)}{\(below)}" }
    }

    /// - Parameter verdict: What the words say. `nil` without words, where only the whole range is recognised.
    private func judge(_ zone: Zone, _ verdict: Verdict?, _ algebra: Algebra) -> Finding? {
        let near = Zone.places.filter { abs($0 - centre) < 0.98 * radius }, far = Zone.places.filter { abs($0 - centre) > 1.02 * radius }, isInside = verdict != .diverges
        if let x = (isInside ? far : near).first(where: zone.surrounds) {
            guard verdict != nil else { return nil }
            return .wrong(Mistake(.series, "Try $\(letter)=\(Difference.text(x))$: there the terms \(isInside ? "do not go to $0$, so the sum has no value" : "get small fast enough, so the sum is a number").", weight: 6))
        }
        guard (isInside ? near : far).allSatisfy(zone.contains) else { return verdict == nil ? nil : .silent }
        // The two ends are a question of their own.
        for end in radius.isFinite ? [centre - radius, centre + radius] : [] where zone.contains(end) || verdict == .interval {
            guard let (above, below) = Self.fraction(end), case let a = term.replacing(letter, with: .quotient(Expr(above), Expr(below))).neat,
                  let converges = a.variables.isEmpty ? a.isZero : Convergence(a, index, algebra)?.converges else { return .silent }
            if !zone.contains(end), converges { return .silent }
            if zone.contains(end), converges != isInside { return verdict == nil ? nil : .wrong(Mistake(.series, "Look at the end $\(letter)=\(Difference.text(end))$ on its own: \(isInside ? "the sum has no value there" : "the sum is a number there").", weight: 6)) }
        }
        return .correct()
    }
}
