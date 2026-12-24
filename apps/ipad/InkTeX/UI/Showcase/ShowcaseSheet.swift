import SwiftUI

/// A gallery of recorded handwriting. A tap closes it and hands the demo to `onPlay`.
struct ShowcaseSheet: View {
    var onPlay: (InkDemo) -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var demos: [InkDemo] = []
    @State private var error: String?

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    Text("Handwriting, written onto the canvas stroke by stroke and read by the model as if you wrote it.")
                        .foregroundStyle(.secondary)
                    if let error { Text(error).foregroundStyle(.red) }
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 260), spacing: 16, alignment: .top)], spacing: 16) {
                        ForEach(demos) { demo in
                            Button {
                                onPlay(demo)
                                dismiss()
                            } label: {
                                DemoCard(demo: demo)
                            }
                            .buttonStyle(.plain)
                        }
                    }
                    Text(
                        "Licences: MathWriting ink and InkForge ink are under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), DiDi ink under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The examples were picked among samples the app reads correctly, so they do not measure its accuracy."
                    )
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                }
                .padding(20)
            }
            .background(Color(uiColor: .systemGroupedBackground))
            .navigationTitle("Examples")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } }
            }
            .task {
                do {
                    demos = try DemoLibrary.bundledFolder.map(DemoLibrary.load) ?? []
                } catch {
                    self.error = "The examples could not be read."
                }
            }
        }
    }
}

private struct DemoCard: View {
    let demo: InkDemo

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            InkPreview(demo: demo)
                .frame(height: 150)
                .frame(maxWidth: .infinity)
                .background(Color(uiColor: .systemBackground), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            HStack {
                Text(demo.title).font(.headline)
                Spacer()
                Text(demo.mode == .page ? "Full page" : "Equation").font(.caption).foregroundStyle(.secondary)
            }
            Text(demo.subtitle).font(.subheadline).foregroundStyle(.secondary)
            Text(demo.attribution).font(.caption2).foregroundStyle(.secondary)
        }
        .padding(12)
        .background(
            Color(uiColor: .secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        .contentShape(Rectangle())
        .accessibilityElement(children: .combine)
        .accessibilityAddTraits(.isButton)
    }
}

private struct InkPreview: View {
    let demo: InkDemo

    var body: some View {
        Canvas { context, size in
            let scale = min((size.width - 20) / demo.width, (size.height - 20) / demo.height)
            context.translateBy(x: (size.width - demo.width * scale) / 2, y: (size.height - demo.height * scale) / 2)
            var path = Path()
            for stroke in demo.strokes {
                path.addLines(stroke.map { CGPoint(x: $0[0] * scale, y: $0[1] * scale) })
            }
            let width = max(1, PencilCanvasController.penWidth * scale)
            context.stroke(path, with: .color(.primary), style: StrokeStyle(lineWidth: width, lineCap: .round, lineJoin: .round))
        }
        .accessibilityHidden(true)
    }
}
