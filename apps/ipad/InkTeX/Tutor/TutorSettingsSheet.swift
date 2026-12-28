import SwiftUI
import UniformTypeIdentifiers

/// Tutor settings: the checker on the iPad, Gemini key (Keychain), model, auto-check, and the on-device InkForge handwriting bundle.
struct TutorSettingsSheet: View {
    @ObservedObject var tutor: TutorCoordinator
    @ObservedObject var inkforge: InkForgeEngine
    @Environment(\.dismiss) private var dismiss

    @AppStorage(TutorPreferences.autoCheckKey) private var autoCheck: Bool = false
    @AppStorage(TutorPreferences.autoCheckPaceKey) private var autoCheckPace = TutorPreferences.autoCheckPaceDefault
    @AppStorage(TutorPreferences.casFirstKey) private var casFirst = TutorPreferences.casFirstDefault
    @AppStorage(TutorPreferences.playbackModeKey) private var playbackMode = TutorPreferences.playbackModeDefault
    @AppStorage(TutorPreferences.handwrittenKey) private var handwritten = false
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
                    Toggle("Check on this iPad first", isOn: $casFirst)
                } header: {
                    Text("Checking")
                } footer: {
                    Text("InkTeX's own maths checker follows your working line by line, offline and without a Gemini key. It covers algebra, equations, derivatives, integrals, limits, matrices and more. If it can't judge a line, it says so and shows how the line was read. With a Gemini key, Single equation then asks Gemini. The Notebook and Full page never do.")
                }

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
                    Picker("Auto-check sensitivity", selection: $autoCheckPace) {
                        ForEach(TutorAutoCheckPace.allCases, id: \.self) { pace in
                            Text(pace.label).tag(pace)
                        }
                    }
                    .pickerStyle(.segmented)
                    .disabled(!autoCheck)
                } footer: {
                    Text("For Single equation. Checks when your work looks ready. Choose how long the tutor waits after you lift the pen. Full page and the Notebook always check by themselves.")
                }

                Section("Writing playback") {
                    Picker("Writing playback", selection: $playbackMode) {
                        ForEach(TutorPlaybackMode.allCases, id: \.self) { mode in
                            Text(mode.label).tag(mode)
                        }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                }

                Section {
                    Toggle("Handwritten explanations", isOn: $handwritten)
                        .disabled(!inkforge.isInstalled)
                        .onChange(of: handwritten) { inkforge.prepare() }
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
                    Text("Copy the `inkforge-ipad-bundle` folder to the iPad (Files or AirDrop), then import it here. It writes hints by hand, which takes memory and a few seconds. Without it, or with the switch off, explanations are typeset at once.")
                }

                if !tutor.timingsMs.isEmpty || !tutor.lineLatex.isEmpty || tutor.casReason != nil {
                    Section("Last check") {
                        ForEach(Array(tutor.lineLatex.enumerated()), id: \.offset) { i, tex in
                            Text("\(i + 1): \(tex)").font(.caption.monospaced())
                        }
                        if let v = tutor.verdict {
                            Text("\(v.status.rawValue) · line \(v.errorLine) · \(v.hintMath) · \(v.hintWords)")
                                .font(.caption.monospaced())
                            if !v.explanation.isEmpty {
                                MathText(text: v.explanation)
                            }
                        }
                        if let m = tutor.modelUsed { Text("Model: \(m)").font(.caption) }
                        if let src = tutor.verdictSource { Text("Source: \(src)").font(.caption.monospacedDigit()) }
                        if let reason = tutor.casReason {
                            LabeledContent("Checker") {
                                Text(reason)
                                    .font(.caption.monospaced())
                                    .textSelection(.enabled)
                            }
                        }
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
                inkforge.prepare()
            }
        }
    }

    @ViewBuilder private var statusView: some View {
        switch inkforge.status {
        case .missing: Text("Not installed").foregroundStyle(.orange)
        case .installed: Text("Installed, not loaded").foregroundStyle(.secondary)
        case .loading: ProgressView().controlSize(.small)
        case .ready(let name): Text(name).foregroundStyle(.green)
        case .failed(let msg): Text(msg).font(.caption).foregroundStyle(.red).lineLimit(3)
        }
    }
}
