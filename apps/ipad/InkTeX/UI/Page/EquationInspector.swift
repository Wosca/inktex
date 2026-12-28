import InkTeXCAS
import SwiftUI
import UIKit

/// Details of one equation: rendered maths, what the checker says about it, LaTeX to copy or correct, and what the
/// model read in each phase.
struct EquationInspector: View {
    let equation: PageObject
    /// What the checker found.
    var mark: CheckMark?
    /// Says something about a line without a mark.
    var about: () async -> String? = { nil }
    /// Opens the line with the slip that this one carries on.
    var onShowOrigin: (() -> Void)?
    let onEdit: (String?) -> Void

    @Environment(\.dismiss) private var dismiss
    @Environment(\.colorScheme) private var colorScheme
    @State private var draft = ""
    @State private var copied = false
    @State private var remark: String?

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
                } else if let remark {
                    Section("Check") { MathText(text: remark) }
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

                if let others = equation.refined?.alternatives, !others.isEmpty {
                    Section("Other readings") {
                        ForEach(others, id: \.self) { reading in
                            Button {
                                draft = reading
                                onEdit(reading)
                            } label: {
                                MathText(text: "$\(reading)$")
                            }
                            .accessibilityLabel(SpokenMath.words(reading))
                            .accessibilityHint("Reads the equation this way")
                        }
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
        .task(id: "\(mark == nil) \(equation.isReadWell) \(equation.latex ?? "")") {
            // A first reading may still change.
            let isRead = equation.edit != nil || equation.refined != nil
            remark = mark == nil && isRead ? await about() : nil
        }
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

extension View {
    /// The sheet for a tapped equation.
    /// - Parameters:
    ///   - inspected: A copy, so the sheet survives when the equation changes underneath it.
    ///   - mark: What the sheet may say about the line with this id.
    func equationInspector(_ inspected: Binding<PageObject?>, session: PageSession, mark: @escaping (UInt64) -> CheckMark?) -> some View {
        sheet(item: inspected) { equation in
            let origin = session.review.origins[equation.id].flatMap { id in session.content.objects.first { $0.id == id } }
            let now = session.content.objects.first { $0.id == equation.id } ?? equation
            EquationInspector(
                equation: now, mark: mark(equation.id), about: { await session.remark(on: now) },
                onShowOrigin: origin.map { origin in { inspected.wrappedValue = origin } }
            ) { latex in
                // It gets a new id if it was regrouped while its sheet was open.
                let now = session.content.equations
                let current = now.first { $0.id == equation.id } ?? now.first { $0.strokes.contains(where: equation.strokes.contains) } ?? equation
                session.setEdit(latex, for: current.id)
            }
            .presentationDetents([.medium, .large])
        }
    }
}
