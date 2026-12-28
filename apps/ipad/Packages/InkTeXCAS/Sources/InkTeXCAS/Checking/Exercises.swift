import Foundation

/// The exercises of a page, as far as they have labels: `a)`, `b)`, or `1.` with `a)` and `b)` in it.
struct Exercises: Equatable {
    enum Kind { case heading, number, letter, roman }

    struct Label: Equatable {
        var kind: Kind
        /// `a`, `1` or `i`: what stands above it is the text of the exercise, not another one.
        var isFirst: Bool
    }

    private struct Level: Equatable {
        var kind: Kind
        /// The lines with the first and with the last label of this kind
        var first: Int, last: Int
        var hasText: Bool
    }

    private var levels: [Level] = []
    /// What other exercises say is already left out.
    var isAlone = false

    /// `b)` ends the exercise `a)`, and `2.` ends `1.` with all its parts.
    mutating func enter(_ labels: [Label], at line: Int) {
        for label in labels {
            isAlone = false
            if let at = levels.firstIndex(where: { $0.kind == label.kind }) {
                levels.removeSubrange((at + 1)...)
                levels[at].last = line
            } else { levels.append(Level(kind: label.kind, first: line, last: line, hasText: label.isFirst && label.kind != .heading)) }
        }
    }

    /// Whether a line further up belongs to the present exercise or to the text above it.
    func includes(_ line: Int) -> Bool {
        for (i, level) in levels.enumerated() {
            if line < level.first { return i > 0 || level.hasText }
            if line < level.last { return false }
        }
        return true
    }

    /// The labels in front of a line: `2` and `a` in `2. a)`. What was read of it says whether `a` is a letter in brackets.
    static func labels(_ latex: String, _ line: Line?) -> [Label] {
        guard let start = latex.first(where: { $0 != " " }), start == "\\" || start == "(" || start.isLetter || start.isNumber, line?.steps.contains(where: { $0.isCase || $0.isNamedCase }) != true else { return [] }
        // 2.\ f(x) = 3 with a gap behind the point is never 2\cdot f(x).
        let isRead = line?.steps.first?.isLabelled != false || latex.range(of: #"^\s*([0-9]{1,2}|[a-l])\.(\\[ ,;]|\\quad|~)"#, options: .regularExpression) != nil
        var rest = latex.prefix(80).replacingOccurrences(of: #"\\(text|textbf|mathrm|mathbf|underline|left|right|quad|,|;| )(?![a-z])|[{}~]"#, with: " ", options: .regularExpression)[...], result: [Label] = []
        while result.count < 3 {
            rest = rest.drop { $0 == " " }
            // II: 2x+y = 1 is the second equation of a system.
            let word = rest.prefix(while: \.isLetter), hasWord = word == "Q" || word.count > 1 && word.contains(where: \.isLowercase) && !Words.romans.contains(String(word))
            if hasWord, rest.dropFirst().first.map({ $0.isLetter || $0.isNumber || $0 == " " || $0 == "." }) == true, let (length, isQuestion) = Words.label(String(rest)), isQuestion, let end = rest.utf8.index(rest.startIndex, offsetBy: length, limitedBy: rest.endIndex) {
                result.append(Label(kind: .heading, isFirst: false))
                // Aufgabe 3a)
                if let part = rest[..<end].range(of: #"[0-9][a-h](?=[).:]*$)"#, options: .regularExpression) { result.append(Label(kind: .letter, isFirst: rest[part].last == "a")) }
                rest = rest[end...]
                continue
            }
            guard isRead, let found = rest.range(of: #"^(\(? *([a-l]|[ivx]{2,4}) *\)|[0-9]{1,2} *[a-h]? *\)|([0-9]{1,2}[a-h]?|[a-l]|[ivx]{2,4})\.(?![0-9]|[a-z]\.))"#, options: .regularExpression) else { break }
            let name = rest[found].filter { $0.isLetter || $0.isNumber }, number = name.prefix { $0.isNumber }, letter = name.dropFirst(number.count)
            if !number.isEmpty { result.append(Label(kind: .number, isFirst: number == "1")) }
            if !letter.isEmpty {
                let isRoman = letter.count > 1 || letter == "i"
                result.append(Label(kind: isRoman ? .roman : .letter, isFirst: letter == "a" || letter == "i"))
            }
            rest = rest[found.upperBound...]
        }
        // 1. Fall: x > 3
        if Words.isCaseName(rest.drop { $0 == " " }.prefix(while: \.isLetter).lowercased()) { return [] }
        return result
    }
}

/// What stands in `b)` does not have to fit what was found in `a)`: every line below the first exercise is also judged with its own exercise alone.
extension StepChecker {
    /// The outcome for the page, corrected by what the exercise alone says.
    func settled(_ line: MathLine, _ usual: Outcome, at index: Int, after node: Node) -> (Outcome, own: Node?) {
        let exercises = usual.state.exercises
        guard !exercises.isAlone, let first = (0..<index).first(where: { !exercises.includes($0) }) else { return (usual, nil) }
        var above: [Node] = [], at = node
        while let parent = at.parent {
            above.insert(at, at: 0)
            at = parent
        }
        guard above.count == index else { return (usual, nil) }
        // The nodes only know their parents, so each one keeps those above it.
        func next(_ line: MathLine?, _ i: Int, _ last: Node) -> Node {
            let new = Node(judge(line, at: i, after: last), line: line, parent: last)
            new.kept = last
            return new
        }
        var last = first == 0 ? Node(Outcome(state: Derivation()), line: nil, parent: nil) : above[first - 1]
        if let own = node.own, node.state.exercises == exercises { last = own } else {
            for i in first..<index where exercises.includes(i) { last = next(above[i].line, i, last) }
        }
        let own = next(line, index, last)
        guard !Deadline.isOver else { return (usual, nil) }
        return (joined(usual, own, above, exercises), own)
    }

    private func joined(_ usual: Outcome, _ own: Node, _ above: [Node], _ exercises: Exercises) -> Outcome {
        let isWrong = usual.finding.rank > 1 || usual.suggestion != nil, amendments = own.amendments.filter { exercises.includes($0.key) }
        guard isWrong || own.finding.rank > 0 else { return usual }
        if !isWrong, own.finding.rank == 1 || own.suggestion != nil {
            guard usual.finding == .silent, own.suggestion == nil else { return usual }
            var result = usual
            (result.finding, result.amendments) = (own.finding, amendments)
            return result
        }
        if isAboutOthers(own.parsed ?? usual.parsed, above, exercises, countsValues: !isWrong) { return usual }
        var result = Outcome(state: own.state, finding: own.finding, amendments: amendments, suggestion: own.suggestion, ambiguities: own.ambiguities, whole: own.whole, isRead: own.isRead, parsed: own.parsed)
        result.state.exercises = exercises
        result.state.exercises.isAlone = true
        return result
    }

    /// Whether `f(2) = 5` in `b)` needs the `f(x)` that was given in `a)`, or `y = ax+1` the `a` from there.
    private func isAboutOthers(_ line: Line?, _ above: [Node], _ exercises: Exercises, countsValues: Bool) -> Bool {
        func base(_ name: String) -> String { String(name.prefix { $0 != "_" }) }
        guard let start = above.indices.last(where: { !exercises.includes($0) }).map({ $0 + 1 }) else { return false }
        let state = countsValues ? above[start - 1].state : above.last!.state, text = above[..<start].indices.filter(exercises.includes).map { above[$0].parsed }, own = above[start...].map(\.parsed) + [line]
        let defined = (text + own).flatMap { $0?.steps ?? [] }.flatMap(\.claim.chains).filter { $0.sides.count > 1 }.reduce(into: Set<String>()) { result, chain in
            switch chain.left?.expr {
            case .variable(let name)?: result.insert(base(name))
            // f(2) = 5 and f'(x) = 0 say nothing about another f.
            case .apply(let name, let primes, let places)? where places.contains { $0.name != nil } && (primes == 0 || chain.right?.expr.variables.isEmpty == false): result.insert(base(name))
            default: break
            }
        }
        func isKnown(_ name: String) -> Bool {
            state.scope.functions[name] != nil || state.scope.values[name]?.hasMatrix == true || state.scope.sequences[base(name)] != nil || countsValues && (state.scope.values[name] != nil || state.found[name] != nil || state.given[name] != nil)
        }
        // y(1) = 5 for the y = 3e^{2x} from there
        func isFunction(_ name: String) -> Bool { isKnown(name) || state.flow?.y == name || state.scope.values[name]?.variables.isEmpty == false }
        var used: Set<String> = []
        for e in (countsValues ? own : [line]).flatMap({ $0?.steps ?? [] }).flatMap(\.claim.exprs) {
            _ = e.contains { node in
                switch node {
                case .apply(let name, _, _) where isFunction(name): used.insert(base(name))
                case .variable(let name) where isKnown(name): used.insert(base(name))
                default: break
                }
                return false
            }
        }
        return !used.isSubset(of: defined)
    }
}
