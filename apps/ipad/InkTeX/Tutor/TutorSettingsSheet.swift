import SwiftUI
import UniformTypeIdentifiers

/// Tutor settings: Gemini key (Keychain), model, auto-check, and the on-device InkForge handwriting bundle.
struct TutorSettingsSheet: View {
    @ObservedObject var tutor: TutorCoordinator
    @ObservedObject var inkforge: InkForgeEngine
    @Environment(\.dismiss) private var dismiss

    @AppStorage("tutor.autoCheck") private var autoCheck: Bool = false
    @State private var keyField: String = ""
    @State private var hasKey: Bool = TutorKeychain.hasKey
    @State private var model: String = ""
    @State private var showImporter = false
    @State private var importError: String?

    init(tutor: TutorCoordinator) {
        self.tutor = tutor
        self.inkforge = tutor.inkforge
        _model = State(initialValue: tutor.model)
    }

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    if hasKey {
                        HStack {
                            Label("API key saved on this iPad", systemImage: "key.fill")
                            Spacer()
                            Button("Remove", role: .destructive) {
                                TutorKeychain.delete()
                                hasKey = false
                            }
                        }
                    } else {
                        SecureField("Paste Gemini API key", text: $keyField)
                            .textInputAutocapitalization(.never)
                            .autocorrectionDisabled()
                        Button("Save key") {
                            if TutorKeychain.save(keyField) { hasKey = true }
                            keyField = ""
                        }
                        .disabled(keyField.trimmingCharacters(in: .whitespaces).isEmpty)
                    }
                    Picker("Model", selection: $model) {
                        ForEach(GeminiTutorClient.modelChoices, id: \.self) { Text($0).tag($0) }
                    }
                    .onChange(of: model) { _, new in tutor.model = new }
                } header: {
                    Text("Gemini")
                } footer: {
                    Text("Stored in the Keychain on this device only. If a model is rate-limited the tutor falls back to the next one.")
                }

                Section {
                    Toggle("Check automatically after a pause", isOn: $autoCheck)
                } footer: {
                    Text("Checks your working 2 s after you stop writing. Touching the page with the pen un-writes the tutor's ink.")
                }

                Section {
                    HStack {
                        Text("Status")
                        Spacer()
                        statusView
                    }
                    if let dir = inkforge.bundleDirectory {
                        Text(dir.lastPathComponent).font(.caption.monospaced()).foregroundStyle(.secondary)
                    }
                    Button("Import InkForge bundle folder…") { showImporter = true }
                    if let importError {
                        Text(importError).font(.caption).foregroundStyle(.red)
                    }
                    Text(tutor.wordCache.map { "\($0.words.count) pre-written words bundled" } ?? "No pre-written words bundled")
                        .font(.caption).foregroundStyle(.secondary)
                } header: {
                    Text("Handwriting model (InkForge)")
                } footer: {
                    Text("Copy the `inkforge-ipad-bundle` folder to the iPad (Files or AirDrop), then import it here. Without it the tutor still works, but it can only write words it has pre-written and won't write maths.")
                }

                if !tutor.timingsMs.isEmpty || !tutor.lineLatex.isEmpty {
                    Section("Last check") {
                        ForEach(Array(tutor.lineLatex.enumerated()), id: \.offset) { i, tex in
                            Text("\(i + 1): \(tex)").font(.caption.monospaced())
                        }
                        if let v = tutor.verdict {
                            Text("\(v.status.rawValue) · line \(v.errorLine) · \(v.hintMath) · \(v.hintWords)")
                                .font(.caption.monospaced())
                            if !v.explanation.isEmpty {
                                Text(v.explanation).font(.caption).foregroundStyle(.secondary)
                            }
                        }
                        if let m = tutor.modelUsed { Text("Model: \(m)").font(.caption) }
                        ForEach(Array(tutor.timingsMs.enumerated()), id: \.offset) { _, t in
                            HStack {
                                Text(t.0).font(.caption)
                                Spacer()
                                Text(String(format: "%.0f ms", t.1)).font(.caption.monospacedDigit())
                            }
                        }
                        ForEach(tutor.notes, id: \.self) { Text($0).font(.caption2).foregroundStyle(.secondary) }
                    }
                }
            }
            .navigationTitle("Tutor")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } }
            }
            .fileImporter(isPresented: $showImporter, allowedContentTypes: [.folder]) { result in
                switch result {
                case .success(let url):
                    do {
                        try inkforge.importBundle(from: url)
                        importError = nil
                    } catch {
                        importError = error.localizedDescription
                    }
                case .failure(let error):
                    importError = error.localizedDescription
                }
            }
            .onAppear {
                model = tutor.model
                hasKey = TutorKeychain.hasKey
                inkforge.load()
            }
        }
    }

    @ViewBuilder private var statusView: some View {
        switch inkforge.status {
        case .missing: Text("Not installed").foregroundStyle(.orange)
        case .loading: ProgressView().controlSize(.small)
        case .ready(let name): Text(name).foregroundStyle(.green)
        case .failed(let msg): Text(msg).font(.caption).foregroundStyle(.red).lineLimit(3)
        }
    }
}
