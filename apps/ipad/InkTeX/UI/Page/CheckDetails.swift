import InkTeXCAS
import SwiftUI

extension CheckMark {
    /// The verdict in a few words.
    var title: String {
        switch level {
        case .correct: return follows == nil ? "Correct" : "Carries on an earlier slip"
        case .wrong: return "Mistake"
        case .incomplete: return "Incomplete"
        case .misread: return "Maybe misread"
        }
    }

    /// What stands under the reading of the line. The hint for unfinished work often is the answer, so it takes a tap.
    var remark: String? { level == .incomplete ? TutorVerdict.unfinished : explanation }

    /// What the details of the line say.
    var explanation: String? { follows != nil && level == .correct ? "Right, but it builds on the slip above." : hint }

    /// How its chip differs from others of its level.
    var style: String { level != .correct ? "" : follows != nil ? "follows" : note != nil ? "noted" : "" }

    /// What VoiceOver says.
    var spoken: String { [title, kind?.title, (remark ?? note).map(SpokenMath.sentence)].compactMap { $0 }.joined(separator: ". ") }
}

extension CheckMark.Level {
    var color: Color {
        switch self {
        case .correct: return .green
        case .wrong: return .red
        case .incomplete: return .orange
        case .misread: return .indigo
        }
    }

    var icon: String {
        switch self {
        case .correct: return "checkmark.circle.fill"
        case .wrong: return "xmark.circle.fill"
        case .incomplete: return "exclamationmark.circle.fill"
        case .misread: return "questionmark.circle.fill"
        }
    }
}

/// What the checker says about one line. The corrected step stays hidden until the user asks for it.
struct CheckDetails: View {
    let mark: CheckMark
    /// Shows the line with the slip that this one carries on.
    let onShowOrigin: (() -> Void)?
    /// Takes over another reading of the ink.
    let onAccept: (String) -> Void

    @State private var showsCorrection = false

    var body: some View {
        Section("Check") {
            HStack(spacing: 8) {
                Label(mark.title, systemImage: mark.level.icon)
                    .font(.headline)
                    .foregroundStyle(mark.level.color)
                Spacer(minLength: 0)
                if let kind = mark.kind {
                    Text(kind.title)
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(mark.level.color)
                        .padding(.horizontal, 9)
                        .padding(.vertical, 4)
                        .background(mark.level.color.opacity(0.13), in: Capsule())
                        .accessibilityLabel("Kind: \(kind.title)")
                }
            }
            if let explanation = mark.explanation { MathText(text: explanation) }
            if let note = mark.note { MathText(text: note) }
            if let onShowOrigin { Button("Go to the slip", systemImage: "arrow.turn.left.up", action: onShowOrigin) }
            if let suggestion = mark.suggestion {
                Button("Read it this way", systemImage: "checkmark") { onAccept(suggestion) }
            }
            if let correction = mark.correction {
                Button(showsCorrection ? "Hide corrected step" : "Show corrected step", systemImage: showsCorrection ? "eye.slash" : "eye") {
                    withAnimation { showsCorrection.toggle() }
                }
                if showsCorrection { MathText(text: "$$\(correction)$$") }
            }
        }
        .onChange(of: mark) { showsCorrection = false }
    }
}
