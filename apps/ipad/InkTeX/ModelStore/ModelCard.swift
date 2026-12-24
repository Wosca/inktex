import SwiftUI
import UniformTypeIdentifiers

/// One catalogue model with its numbers, its state and the one action that makes sense now.
struct ModelCard: View {
    @ObservedObject var store: ModelStore
    let model: CatalogModel
    var isInUse = false
    var measuredRAM: Double?
    var onUse: (URL) -> Void
    /// Without it the card offers no removal.
    var onRemove: ((URL) -> Void)?

    @State private var asksToRemove = false

    private var state: ModelStore.State { store.state(of: model) }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 8) {
                        Text(model.title).font(.headline)
                        PrecisionBadge(title: model.precision.title)
                        if isInUse {
                            Label("In use", systemImage: "checkmark.circle.fill").font(.caption).foregroundStyle(.green)
                        }
                    }
                    Text(model.detail).font(.subheadline).foregroundStyle(.secondary)
                    Text(numbers).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                }
                Spacer(minLength: 12)
                action
            }
            progress
            if let error = store.errors[model.id] {
                Text(error).font(.caption).foregroundStyle(.red)
            }
        }
        .multilineTextAlignment(.leading)
        // Lists align the separator with the last label, here "In use".
        .alignmentGuide(.listRowSeparatorLeading) { $0[.leading] }
        .confirmationDialog("Remove \(model.title) \(model.precision.title)?", isPresented: $asksToRemove, titleVisibility: .visible) {
            if case .installed(let folder) = state {
                Button("Remove", role: .destructive) { onRemove?(folder) }
            }
        }
    }

    private var numbers: String {
        let size = model.download.map { "Download \($0.bytes.formatted(.byteCount(style: .file)))" }
        let ram = measuredRAM.map { String(format: "%.0f MB RAM measured", $0) } ?? "About \(model.estimatedRAM) MB RAM"
        return [size, ram].compactMap { $0 }.joined(separator: " · ")
    }

    @ViewBuilder private var action: some View {
        Group {
            switch state {
            case .notInstalled:
                if model.download != nil {
                    Button("Download") { store.download(model) }.buttonStyle(.borderedProminent)
                } else {
                    ImportModelButton(store: store, title: "Import")
                }
            case .paused:
                Button("Resume") { store.download(model) }.buttonStyle(.borderedProminent)
            case .downloading, .installing:
                Button("Cancel") { store.cancelDownload(model) }
            case .installed(let folder):
                if model.kind == .recognizer && !isInUse {
                    Button("Use") { onUse(folder) }.buttonStyle(.borderedProminent)
                        .contextMenu {
                            if onRemove != nil { Button("Remove", role: .destructive) { asksToRemove = true } }
                        }
                } else if onRemove != nil {
                    Button("Remove", role: .destructive) { asksToRemove = true }
                }
            }
        }
        .buttonStyle(.bordered)
        .controlSize(.small)
    }

    @ViewBuilder private var progress: some View {
        switch state {
        case .downloading(let fraction):
            ProgressView(value: fraction) {
                Text("\(Int(fraction * 100))% downloaded").font(.caption.monospacedDigit())
            }
        case .paused(let fraction):
            Text("Stopped at \(Int(fraction * 100))%").font(.caption).foregroundStyle(.secondary)
        case .installing:
            HStack(spacing: 8) {
                ProgressView().controlSize(.small)
                Text("Checking and unpacking").font(.caption)
            }
        case .notInstalled where model.download == nil:
            Text("Not available for download yet. You can import it from Files.").font(.caption).foregroundStyle(.secondary)
        case .notInstalled, .installed:
            EmptyView()
        }
    }
}

struct PrecisionBadge: View {
    let title: String

    var body: some View {
        Text(title)
            .font(.caption2.weight(.semibold))
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(Color.accentColor.opacity(0.15), in: Capsule())
    }
}

/// Picks a zip or a folder in Files. AirDrop puts what it receives there too.
struct ImportModelButton: View {
    @ObservedObject var store: ModelStore
    var title = "Import from Files…"
    @State private var isPicking = false

    var body: some View {
        Button {
            isPicking = true
        } label: {
            if store.isImporting {
                HStack(spacing: 6) {
                    ProgressView().controlSize(.small)
                    Text("Importing")
                }
            } else {
                Text(title)
            }
        }
        .disabled(store.isImporting)
        .fileImporter(isPresented: $isPicking, allowedContentTypes: [.zip, .folder]) { result in
            switch result {
            case .success(let url): Task { await store.importModel(from: url) }
            case .failure(let error): store.message = error.localizedDescription
            }
        }
    }
}
