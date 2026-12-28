import SwiftUI

/// The result for the whole page in a few words. Nothing is praised before every line is read and checked.
struct PageVerdict: Equatable {
    enum Tone { case good, slip, open, unknown }

    var title: String
    var tone: Tone

    /// `nil` while there is nothing to say yet.
    init?(_ review: PageReview) {
        let slips = review.mistakes, open = review.warnings + review.misreadings
        func lines(_ count: Int) -> String { "\(count) line\(count == 1 ? "" : "s")" }
        if slips > 0 {
            (title, tone) = ("\(slips) mistake\(slips == 1 ? "" : "s")" + (open > 0 ? ", \(open) to look at" : ""), .slip)
        } else if open > 0 {
            (title, tone) = ("Almost there", .open)
        } else if !review.isFinal {
            return nil
        } else if review.undecided > 0 {
            (title, tone) = ((review.correct > 0 ? "\(review.correct) right, " : "") + "\(lines(review.undecided)) not judged", .unknown)
        } else if review.correct > 0 {
            (title, tone) = ("All steps correct", .good)
        } else if !review.unjudged.isEmpty {
            (title, tone) = ("\(lines(review.unjudged.count)) read, no step to check yet", .unknown)
        } else {
            return nil
        }
    }

    var icon: String {
        switch tone {
        case .good: "checkmark.circle.fill"
        case .slip: "xmark.circle.fill"
        case .open: "exclamationmark.circle.fill"
        case .unknown: "questionmark.circle"
        }
    }

    var color: Color {
        switch tone {
        case .good: .green
        case .slip: .red
        case .open: .orange
        case .unknown: .secondary
        }
    }
}
