import Foundation
import InkTeXCAS

/// Lines that stand below each other, seen as one or more exercises.
struct Working: Equatable, Sendable {
    /// Lines that begin something new, although they stand below another line. The first line is not among them.
    private(set) var starts: Set<Int> = []
    /// Lines that Check has to speak about: nothing is known about them, not even from a line that carries on from them.
    private(set) var unjudged: [Int] = []

    /// - Parameters:
    ///   - lines: `nil` stands for a line that could not be read.
    ///   - isWrongAlone: Whether a line is wrong whatever stands above it, such as `1+1=3`.
    init(_ lines: [MathLine?], _ marks: [CheckMark?], isWrongAlone: (MathLine) -> Bool) {
        for i in lines.indices.dropFirst() {
            guard let line = lines[i] else { continue }
            switch marks[i]?.level {
            // The checker sees no step from an answer to a line that is no answer to the same question.
            case nil: if let above = lines[i - 1], Self.isAnswer(above.latex), !Self.isAnswer(line.latex) { starts.insert(i) }
            case .wrong: if marks[i]?.follows == nil, isWrongAlone(line) { starts.insert(i) }
            case .correct, .incomplete, .misread: break
            }
        }
        for i in lines.indices {
            if lines[i] == nil || marks[i]?.level == .misread {
                unjudged.append(i)
            } else if marks[i] == nil {
                // The exercise itself needs no mark once the working below it has one.
                let isExercise = i == 0 || starts.contains(i)
                let rest = lines.indices.dropFirst(i + 1).prefix { !starts.contains($0) }
                if !isExercise || !rest.contains(where: { marks[$0] != nil && marks[$0]?.level != .misread }) { unjudged.append(i) }
            }
        }
    }

    /// The first line of an exercise. Without a mark it is only what was given.
    func isExercise(_ line: Int) -> Bool { line == 0 || starts.contains(line) }

    /// A value or a range for one variable, as in `x=\frac{11}{2}` or `x>-3`.
    static func isAnswer(_ latex: String) -> Bool {
        var text = latex.replacingOccurrences(of: #"\\(left|right|[,;:! ])|\s|\\text\{[^{}]*\}"#, with: "", options: .regularExpression)
        let name = #"^([A-Za-z]|\\(alpha|beta|gamma|delta|theta|lambda|mu|phi|omega))(_(\w|\{\w+\}))?(=|<|>|\\leq?|\\geq?|\\in|\\approx)"#
        guard let start = text.range(of: name, options: .regularExpression) else { return false }
        text.removeSubrange(start)
        // Functions such as \ln or \frac are fine, further variables are not.
        let letters = text.replacingOccurrences(of: #"\\[A-Za-z]+"#, with: "", options: .regularExpression).filter(\.isLetter)
        return !text.isEmpty && letters.allSatisfy { $0 == "e" || $0 == "i" }
    }
}
