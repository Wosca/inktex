import Foundation

/// `\text{vertical asymptote: }x = 3`, `y = 2\text{ is a horizontal asymptote}`: the lines that a graph comes close to.
struct Asymptotes {
    private struct Line {
        /// `x = 3` stands upright.
        var isUpright: Bool
        var value: Expr
        /// As the student wrote it
        var latex: String
    }

    private let name: String, letter: String
    private let body: Expr
    private var lines: [Line] = []
    /// What the words say about a single line: "vertical", "horizontal"
    private var isSaidUpright: Bool?
    /// `\lim_{x\to \infty}f(x) = 2 \Rightarrow y = 2 …`: what stands before the arrow is not looked at here.
    private(set) var hasFormula = false

    private static let upright = ["vertical", "vertikal", "senkrecht"], level = ["horizontal", "waagerecht", "waagrecht"]
    private static let glue: Set<String> = [
        "is", "are", "the", "a", "an", "at", "and", "with", "has", "f", "g", "h", "graph", "of", "function", "line", "lines", "equation", "so", "hence", "therefore", "oblique", "slant", "so", "there", "also", "one",
        "ist", "sind", "die", "der", "eine", "bei", "und", "hat", "schiefe", "schräge", "schief", "gerade", "geraden", "mit", "gleichung", "graph", "funktion", "somit", "daher",
    ]

    init?(_ latex: String, _ page: Derivation) {
        guard latex.utf8.count < 200, latex.lowercased().contains("asympto") else { return nil }
        let functions = page.scope.functions.filter { $0.value.parameters.count == 1 }.map { ($0.key, $0.value.body) } + page.scope.values.filter { $0.key == "y" }.map { ($0.key, $0.value) }
        guard functions.count == 1, case let (name, body) = functions[0], body.variables.count == 1, let letter = body.variables.first, letter != "y", !body.hasUnknownFunction, !body.usesCalculus, !body.hasOpenPart, !body.hasMatrix, let pieces = Piece.all(latex, letter) else { return nil }
        (self.name, self.letter, self.body) = (name, letter, body)
        var kinds: Set<Bool> = []
        for piece in pieces {
            switch piece {
            case .joint: break
            case .arrow: (lines, hasFormula, kinds) = ([], true, [])
            case .words(let words):
                for word in words {
                    if Self.upright.contains(where: word.hasPrefix) { kinds.insert(true) } else if Self.level.contains(where: word.hasPrefix) { kinds.insert(false) } else if !word.hasPrefix("asympto"), !Self.glue.contains(word) { return nil }
                }
            case .maths(let maths):
                guard let found = Self.lines(maths, letter) else {
                    // Only allowed in front of an arrow
                    guard pieces.last(where: { $0 == .arrow || $0 == piece }) == .arrow else { return nil }
                    continue
                }
                lines += found
            }
        }
        guard !lines.isEmpty, lines.count < 5 else { return nil }
        if lines.count == 1, kinds.count == 1 { isSaidUpright = kinds.first }
    }

    /// `x = \pm 2` are two lines.
    private static func lines(_ maths: String, _ letter: String) -> [Line]? {
        let sides = maths.components(separatedBy: "=").map { $0.trimmingCharacters(in: .whitespaces) }
        guard sides.count > 1, let left = sides.first, let right = sides.last, !right.isEmpty else { return nil }
        let isUpright = left == letter || left.hasPrefix(letter + "_")
        guard isUpright || left == "y" || left.hasPrefix("y_") || ["a", "A", "g", "t"].contains(where: { left == "\($0)(\(letter))" }) else { return nil }
        let all = (right.hasPrefix("\\pm") ? ["", "-"].map { $0 + right.dropFirst(3) } : [right]).compactMap { text -> Line? in
            guard let line = try? LineParser.parse(text), line.steps.count == 1, line.steps[0].conditions.isEmpty, case let exprs = line.steps[0].claim.chain?.exprs ?? line.steps[0].claim.exprs, exprs.count == 1, exprs[0].variables.isSubset(of: isUpright ? [] : [letter]), !exprs[0].hasOpenPart else { return nil }
            return Line(isUpright: isUpright, value: exprs[0], latex: (isUpright ? letter : "y") + "=" + text)
        }
        return all.count == (right.hasPrefix("\\pm") ? 2 : 1) ? all : nil
    }

    private func height(_ x: Double) -> Double { body.number([letter: x]) }

    /// The first three heights that can all be worked out: `e^{1/x}` is too big a number for `x = 0.0001`.
    private static func finite(_ tries: [[Double]], _ value: (Double) -> Double) -> [Double]? { tries.map { $0.map(value) }.first { $0.allSatisfy(\.isFinite) } }

    func judge(_ page: Derivation) -> Finding {
        guard !page.hasGap else { return .silent }
        if let isSaidUpright, isSaidUpright != lines[0].isUpright {
            return .wrong(Mistake(.coordinates, isSaidUpright ? "A vertical line has an equation of the form $\(letter)=\\ldots$, with a number on the right side." : "A horizontal line has an equation of the form $y=\\ldots$, with a number on the right side.", weight: 6))
        }
        var result = Finding.correct()
        for line in lines {
            guard let finding = line.isUpright ? upright(line) : level(line) else { result = .silent; continue }
            if case .wrong = finding { return finding }
        }
        return result
    }

    /// The function goes to infinity next to the line, on one side at least.
    private func upright(_ line: Line) -> Finding? {
        let a = line.value.number()
        guard a.isFinite else { return nil }
        var sides: [Bool] = []
        for side in [1.0, -1] {
            func height(_ gap: Double) -> Double { abs(self.height(a + side * gap * max(1, abs(a)))) }
            guard let values = Self.finite([[1e-4, 1e-6, 1e-8], [0.1, 0.01, 0.002], [0.5, 0.2, 0.05]], height) else {
                // Nothing there at all, or numbers that are too big
                if [0.5, 0.1].contains(where: { height($0).isFinite }) { return nil } else { continue }
            }
            // \ln x grows by the same amount each time, \sqrt{x} by less and less.
            sides.append(values[2] > values[1] && values[2] - values[1] > 0.5 * abs(values[1] - values[0]))
        }
        if sides.contains(true) { return .correct() }
        // 1.41 for \sqrt{2}
        guard !line.value.hasDecimals, !sides.isEmpty else { return nil }
        let place = height(a), text = place.isFinite ? "$\(name)\(name == "y" ? "" : "(\(letter))")$ has a value at $\(line.latex)$. A vertical asymptote can only be where it has none." : "Near $\(line.latex)$ the graph does not go up or down without end. It has a hole there, not an asymptote."
        return .wrong(Mistake(.coordinates, text, weight: 6))
    }

    /// The graph and the line come together far away, on one side at least.
    private func level(_ line: Line) -> Finding? {
        func gap(_ x: Double) -> Double { height(x) - line.value.number([letter: x]) }
        var error = 1e-3
        line.value.visit { if case .decimal(_, let places) = $0 { error = max(error, 2 * pow(10, -Double(places))) } }
        // `nil`: hard to tell from a few numbers
        func meets(_ side: Double) -> Bool? {
            guard let gaps = Self.finite([[1e4, 1e5, 1e6], [30, 100, 300], [10, 20, 40]], { abs(gap(side * $0)) }) else { return nil }
            if gaps[2] <= error { return true }
            if gaps[2] > 1.5 * gaps[1] && gaps[1] > 1.5 * gaps[0] { return false }
            return abs(gaps[2] - gaps[1]) < 1e-3 * gaps[2] && abs(gaps[1] - gaps[0]) < 1e-2 * gaps[2] && gaps[2] > 5 * error ? false : nil
        }
        let sides = [meets(1), meets(-1)]
        if sides.contains(true) { return .correct() }
        guard !sides.contains(nil), let far = [[1000.0, -1000], [100, -100]].compactMap({ $0.filter { gap($0).isFinite }.min { abs(gap($0)) < abs(gap($1)) } }).first else { return nil }
        let place = Int(far), value = Difference.text(height(far)), other = Difference.text(line.value.number([letter: far]))
        guard value != other else { return nil }
        return .wrong(Mistake(.coordinates, "Try $\(letter)=\(place)$: the function gives $\(value)$, which is not close to \(line.value.variables.isEmpty ? "$\(other)$" : "the $\(other)$ of the line").", weight: 6))
    }
}
