import InkTeXCAS
import SwiftUI
import UIKit

/// Details of one equation: rendered maths, what the checker says about it, LaTeX to copy or correct, and what the
/// model read in each phase.
struct EquationInspector: View {
    let equation: PageObject
    /// What the checker found.
    var mark: CheckMark?
    /// Opens the line with the slip that this one carries on.
    var onShowOrigin: (() -> Void)?
    let onEdit: (String?) -> Void

    @Environment(\.dismiss) private var dismiss
    @Environment(\.colorScheme) private var colorScheme
    @State private var draft = ""
    @State private var copied = false

    private var isChanged: Bool { draft.trimmingCharacters(in: .whitespacesAndNewlines) != (equation.latex ?? "") }

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    KaTeXWebView(latex: draft, isDark: colorScheme == .dark)
                        .frame(height: 130)
                        .listRowInsets(EdgeInsets())
                }

                if let mark {
                    CheckDetails(mark: mark, onShowOrigin: onShowOrigin) { suggestion in
                        draft = suggestion
                        onEdit(suggestion)
                    }
                }

                Section("LaTeX") {
                    TextField("LaTeX", text: $draft, axis: .vertical)
                        .font(.callout.monospaced())
                        .lineLimit(2...8)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                    Button(copied ? "Copied" : "Copy", systemImage: copied ? "checkmark" : "doc.on.doc") {
                        UIPasteboard.general.string = draft
                        copied = true
                    }
                    .disabled(draft.isEmpty)
                }

                Section("Model") {
                    if equation.edit != nil {
                        LabeledContent("Shown", value: "Your edit")
                        Button("Use the model's reading", systemImage: "arrow.uturn.backward") { onEdit(nil) }
                    }
                    if let greedy = equation.greedy { row("First reading", greedy) }
                    if let refined = equation.refined {
                        if refined.changedFromGreedy {
                            row("Refined", refined)
                        } else {
                            LabeledContent("Refined", value: "No change, \(percent(refined))")
                        }
                    } else if equation.greedy != nil {
                        LabeledContent("Refined", value: "Not yet")
                    }
                    if equation.reading == nil {
                        Text(equation.readingFailed ? "The model could not read this equation." : "Not read yet.")
                            .foregroundStyle(.secondary)
                    }
                }
            }
            .navigationTitle("Equation")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Close") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Save") {
                        onEdit(draft)
                        dismiss()
                    }
                    .disabled(!isChanged)
                }
            }
        }
        .onAppear { draft = equation.latex ?? "" }
        // A refined reading replaces the text only if the user has not started typing.
        .onChange(of: equation.latex) { old, new in
            if draft == old ?? "" { draft = new ?? "" }
        }
        .onChange(of: draft) { copied = false }
    }

    private func percent(_ reading: EquationReading) -> String {
        Double(reading.confidence).formatted(.percent.precision(.fractionLength(0)))
    }

    private func row(_ title: String, _ reading: EquationReading) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            LabeledContent(title, value: "\(percent(reading)) confidence")
            Text(reading.latex)
                .font(.caption.monospaced())
                .foregroundStyle(.secondary)
                .textSelection(.enabled)
        }
    }
}
