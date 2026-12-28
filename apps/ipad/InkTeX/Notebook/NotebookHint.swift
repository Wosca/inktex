import Foundation
import InkTeXCAS

/// What the Notebook says in print.
enum NotebookHint {
    /// Says where to look, not what to write.
    /// - Parameter math: Something from the student's own work that it is about.
    static func question(_ kind: MistakeKind?, about math: String = "") -> String {
        // The words are made for the handwriting model, which only knows a few.
        let text = (kind.map(TutorCASDiagnoser.question) ?? "is this step right?").replacingOccurrences(of: " times ", with: " multiply ")
        let place = math.isEmpty ? "" : math.count == 1 ? "Look at the $\(math)$. " : "Look at $\(math)$. "
        return place + text.prefix(1).uppercased() + text.dropFirst()
    }

    /// The hint for unfinished work or a doubtful reading. Each tap tells a little more, and only the last the answer.
    static func text(_ mark: CheckMark, tap: Int) -> String {
        if mark.level == .misread { return mark.hint ?? "I may have misread this." }
        switch tap {
        case ...1: return TutorVerdict.unfinished
        case 2: return question(mark.kind)
        default: return (mark.hint ?? question(mark.kind)) + (mark.correction.map { "$$\($0)$$" } ?? "")
        }
    }

    /// The answer to a tap on Check. It says something in any case, and never more than was checked.
    static func report(_ review: PageReview) -> String {
        func count(_ number: Int, _ one: String, _ many: String) -> String { "\(number) \(number == 1 ? one : many)" }
        var parts: [String] = []
        if review.mistakes > 0 {
            parts.append(count(review.mistakes, "slip, underlined. Tap it for a hint.", "slips, underlined. Tap one for a hint."))
        }
        if review.warnings > 0 {
            parts.append(count(review.warnings, "line isn't finished: tap the dots.", "lines aren't finished: tap the dots."))
        }
        if !review.unjudged.isEmpty {
            parts.append("I can't judge \(count(review.unjudged.count, "line", "lines")) yet. Below the ink stands how I read \(review.unjudged.count == 1 ? "it" : "them").")
        }
        if parts.isEmpty { return review.correct > 0 ? "I checked every step, and all are right." : "I found no equations on this page." }
        let carried = review.marks.values.reduce(0) { $0 + ($1.level == .correct && $1.follows != nil ? 1 : 0) }, right = review.correct - carried
        if right > 0 { parts.append(count(right, "step is right.", "steps are right.")) }
        if carried > 0 { parts.append(count(carried, "more only carries on a slip.", "more only carry on a slip.")) }
        return parts.joined(separator: " ")
    }
}
