import Foundation
import InkTeXCAS

/// What the tutor says about lines without a verdict. It always names the line as it was read, so that a wrong reading
/// can be told from something the checker does not know.
enum TutorRemark {
    /// What to say after the reading of a line without a verdict. Takes a moment, so call it off the main thread.
    /// - Parameter line: `nil` if the reading is too unsure to be checked.
    static func note(_ line: MathLine?, _ mark: CheckMark?, _ checker: StepChecker) -> String {
        guard let line else { return "I'm not sure of this reading. Try writing it more clearly." }
        return mark?.level == .misread ? mark?.hint ?? "That may be a misreading." : checker.about(line)
    }

    /// - Parameters:
    ///   - marks: One for each reading.
    ///   - working: From the same lines and marks.
    static func text(_ readings: [TutorReading], _ marks: [CheckMark?], _ working: Working, _ checker: StepChecker) -> String? {
        // A step is more interesting than the exercise above it.
        let open = working.unjudged
        guard let line = open.first(where: { !working.isExercise($0) }) ?? open.first, readings.indices.contains(line) else { return nil }
        let reading = readings[line], isAlone = readings.count == 1
        var text: String
        if reading.latex.trimmingCharacters(in: .whitespaces).isEmpty {
            text = isAlone ? "I couldn't read this." : "I couldn't read line \(line + 1)."
        } else {
            text = (isAlone ? "Read as" : "Line \(line + 1) was read as") + " $\(reading.latex)$. "
                + note(reading.checked, marks[line], checker)
        }
        let others = open.filter { $0 != line && !working.isExercise($0) }.map { "\($0 + 1)" }
        if let last = others.last {
            text += others.count == 1 ? " Line \(last) is open too." : " Lines \(others.dropLast().joined(separator: ", ")) and \(last) are open too."
        }
        let right = marks.filter { $0?.level == .correct }.count
        if right > 0 { text += right == 1 ? " One other line is right." : " \(right) other lines are right." }
        return text
    }

    /// All lines as they were read, with what came out for each.
    static func readings(_ readings: [String], _ marks: [CheckMark?]) -> String {
        readings.enumerated().map { i, latex in
            let sign = switch marks.indices.contains(i) ? marks[i]?.level : nil {
            case .correct: "✓ "
            case .wrong: "✗ "
            case .incomplete: "… "
            case .misread: "? "
            case nil: ""
            }
            return "\(i + 1)  \(sign)" + (latex.isEmpty ? "not read" : "$\(latex)$")
        }.joined(separator: "\n")
    }
}
