import SwiftUI
import UIKit

struct ContentView: View {
    private enum Mode: String, CaseIterable, Identifiable {
        case equation = "Single equation"
        case page = "Full page"
        var id: String { rawValue }
    }

    // Owned by AppRootView and shared with the Notebook page, so the models load once.
    @ObservedObject private var engine: InkTeXEngine
    @ObservedObject private var personalization: PersonalizationStore
    @ObservedObject private var tutor: TutorCoordinator
    @Binding private var page: AppPage
    @StateObject private var pageSession: PageSession
    @StateObject private var store = ModelStore()
    @StateObject private var reader = EquationReader()
    @StateObject private var player = DemoPlayer()
    /// Not observed here: each new value would rebuild the toolbar and close an open submenu.
    @State private var meter = RAMMeter()
    // One canvas per mode, so switching keeps the ink of both.
    @StateObject private var equationCanvas = PencilCanvasController()
    @StateObject private var pageCanvas = PencilCanvasController()
    @Environment(\.colorScheme) private var colorScheme

    @State private var mode = Mode.equation
    @State private var isPageLoaded = false
    /// The model changed while page mode was open.
    @State private var isEquationStale = false
    /// RAM growth while the coordinator loaded.
    @State private var coordinatorRAM: Double?

    @State private var modality: ModalityMode = .bimodal
    @State private var decodingMode: DecodingMode = .beamR2L
    @State private var pencilOnly: Bool = false
    @State private var autoRecognize: Bool = true
    @State private var expandPreview: Bool = false
    @State private var stripColorMode: StripColorMode = .confidence
    @State private var showInspectorSheet: Bool = false
    @State private var showModelSheet: Bool = false
    @State private var showPersonalizationSheet: Bool = false
    @State private var showOnboardingCover: Bool = false
    @AppStorage("inktex.dismissedOnboardingBanner") private var dismissedOnboardingBanner: Bool = false
    @State private var dismissedWelcome = false
    @State private var showCorrectionSheet: Bool = false
    @State private var savedCorrectionFeedback: Bool = false
    @State private var copiedFeedback: Bool = false
    @State private var isPerfOpen = false

    @State private var showShowcase = false
    @State private var chosenDemo: InkDemo?
    @State private var asksToReplaceInk = false

    // The tutor checks the single equation canvas. Full page mode has its own live marks.
    @AppStorage(TutorPreferences.autoCheckKey) private var tutorAutoCheck = false
    @State private var showTutorSheet = false
    @State private var explainsMistake = false
    @State private var tutorPenIsDown = false
    @State private var tutorDrawingChangedDuringStroke = false
    @State private var tutorPenLiftedAt: ContinuousClock.Instant?
    @State private var canvasSize = CGSize.zero
    /// Page names, mode picker and memory reading do not fit side by side.
    @State private var isNarrow = true

    init(engine: InkTeXEngine, personalization: PersonalizationStore, tutor: TutorCoordinator, page: Binding<AppPage>) {
        self.engine = engine
        self.personalization = personalization
        self.tutor = tutor
        _page = page
        _pageSession = StateObject(wrappedValue: PageSession(recognizer: { engine.equationRecognizer }))
    }

    var body: some View {
        NavigationStack {
            Group {
                if showsWelcome {
                    WelcomeView(store: store, onUse: use, onSkip: { dismissedWelcome = true })
                } else {
                    workspace
                }
            }
            .background(Color(uiColor: .systemGroupedBackground))
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { toolbar }
            .sheet(isPresented: $showModelSheet) {
                ModelSetupSheet(
                    engine: engine, store: store, coordinatorRAM: coordinatorRAM, onUse: use, onRemove: remove)
                    .pageSizedSheet()
            }
            .sheet(isPresented: $showTutorSheet) { TutorSettingsSheet(tutor: tutor) }
            .onChange(of: tutorAutoCheck) { _, isOn in
                if !isOn { tutor.cancelAutoCheck() }
            }
            .onChange(of: tutor.isShowingFeedback) { _, isShowing in
                if !isShowing { explainsMistake = false }
            }
            .sheet(isPresented: $showPersonalizationSheet) {
                PersonalizationSheet(store: personalization, engine: engine)
            }
            .fullScreenCover(isPresented: $showOnboardingCover) {
                PersonalizationOnboardingView(store: personalization, engine: engine)
            }
            .sheet(isPresented: $showShowcase, onDismiss: startChosenDemo) {
                ShowcaseSheet { chosenDemo = $0 }.pageSizedSheet()
            }
            .alert("Replace your ink?", isPresented: $asksToReplaceInk, presenting: chosenDemo) { demo in
                Button("Replace", role: .destructive) { play(demo) }
                Button("Cancel", role: .cancel) { chosenDemo = nil }
            } message: { demo in
                Text("\u{201C}\(demo.title)\u{201D} clears what you wrote in \(Self.mode(of: demo).rawValue.lowercased()) mode.")
            }
            .sheet(isPresented: $showCorrectionSheet) { correctionSheet }
            .sheet(isPresented: $showInspectorSheet) {
                if let result = reader.result {
                    InspectorSheet(
                        result: result,
                        memorySnapshot: engine.memorySnapshot,
                        stripColorMode: $stripColorMode,
                        onRefreshMemory: { engine.refreshMemory() }
                    )
                    .presentationDetents([.medium, .large])
                }
            }
            .onAppear(perform: connect)
            .onGeometryChange(for: Bool.self) { $0.size.width < 1000 } action: { isNarrow = $0 }
            .onChange(of: mode) { _, mode in
                if let demo = player.demo, Self.mode(of: demo) != mode { player.stop() }
                if mode == .page { tutor.clearPage() }
                if mode == .page { openPage() } else if isEquationStale { rereadEquation() }
            }
            .onChange(of: engine.status) { _, status in
                // Another model reads differently, so everything on screen is read again.
                guard status == .ready else { return }
                pageSession.invalidateReadings()
                rereadEquation()
            }
            .onReceive(NotificationCenter.default.publisher(for: UIApplication.didReceiveMemoryWarningNotification)) { _ in
                if mode == .equation { unloadPage() }
            }
        }
    }

    // MARK: - Layout

    private var showsWelcome: Bool { engine.status == .missingModel && !dismissedWelcome }

    private var workspace: some View {
        VStack(spacing: 0) {
            if mode == .equation { banner }
            if isPerfOpen && engine.showLiveRamInBar {
                PerfDrawer(snapshot: perf, meter: meter)
                    .padding(.horizontal, 16)
                    .padding(.top, 10)
            }
            switch mode {
            case .equation:
                previewPanel
                    // On top of the preview: a message must not move the canvas while someone writes.
                    .overlay(alignment: .top) {
                        if let message = reader.errorMessage {
                            errorBanner(message) { reader.errorMessage = nil }
                                .background(.regularMaterial)
                                .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                        }
                    }
                    .padding(.horizontal, 16)
                    .padding(.vertical, 10)
                equationCanvasView
                    .padding(.horizontal, 16)
                playbackBar
                canvasActionBar
                    .padding(.horizontal, 16)
                    .padding(.vertical, 10)
            case .page:
                PageWorkspaceView(
                    session: pageSession, canvas: pageCanvas, pencilOnly: pencilOnly,
                    onClear: { if let demo = player.demo, Self.mode(of: demo) == .page { player.stop() } },
                    onOpenModels: { showModelSheet = true })
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                playbackBar
            }
        }
        .frame(maxHeight: .infinity, alignment: .top)
    }

    @ViewBuilder private var playbackBar: some View {
        if player.state != .idle {
            PlaybackBar(player: player) { demo in
                chosenDemo = demo
                startChosenDemo()
            }
                .padding(.horizontal, 16)
                .padding(.top, 10)
        }
    }

    @ToolbarContentBuilder private var toolbar: some ToolbarContent {
        ToolbarItem(placement: .topBarLeading) { AppPageSwitcher(page: $page, isTight: isNarrow) }

        ToolbarItemGroup(placement: .topBarLeading) {
            Button {
                showModelSheet = true
            } label: {
                Label("Models and settings", systemImage: settingsIconName)
                    .foregroundStyle(settingsIconColor)
            }

            Button {
                showPersonalizationSheet = true
            } label: {
                Label(
                    "Handwriting personalization",
                    systemImage: personalization.isAnyPersonalizationActive
                        ? "person.crop.circle.badge.checkmark"
                        : "person.crop.circle"
                )
                .foregroundStyle(personalization.isAnyPersonalizationActive ? Color.accentColor : Color.primary)
            }
        }

        if !showsWelcome {
            ToolbarItem(placement: .principal) {
                Picker("Mode", selection: $mode) {
                    ForEach(Mode.allCases) { Text($0.rawValue).tag($0) }
                }
                .pickerStyle(.segmented)
                .frame(width: 260)
            }
        }

        ToolbarItemGroup(placement: .topBarTrailing) {
            if engine.showLiveRamInBar {
                PerfPill(snapshot: perf, meter: meter, isOpen: $isPerfOpen)
            }
            Button {
                showShowcase = true
            } label: {
                Label("Examples", systemImage: "play.rectangle")
            }
            optionsMenu
        }
    }

    private var optionsMenu: some View {
        Menu {
            Toggle("Apple Pencil only", systemImage: "applepencil.tip", isOn: $pencilOnly)
            if mode == .equation {
                Toggle("Recognize automatically", systemImage: "bolt", isOn: $autoRecognize)
                Picker("Model input", selection: $modality) {
                    ForEach(ModalityMode.allCases) { Text($0.title).tag($0) }
                }
                .pickerStyle(.menu)
                Picker("Decoding", selection: $decodingMode) {
                    Text("Greedy").tag(DecodingMode.greedy)
                    Text("Beam").tag(DecodingMode.beam)
                    Text("Beam and R2L").tag(DecodingMode.beamR2L)
                }
                .pickerStyle(.menu)
                Button("Inspect result", systemImage: "eye") { showInspectorSheet = true }
                    .disabled(reader.result == nil)
            }
        } label: {
            Label("Options", systemImage: "ellipsis.circle")
        }
        .onChange(of: modality) { readEquation(immediate: true) }
        .onChange(of: decodingMode) { readEquation(immediate: true) }
    }

    private var settingsIconName: String {
        switch engine.status {
        case .missingModel, .failed: return "exclamationmark.circle"
        default: return "gearshape"
        }
    }

    private var settingsIconColor: Color {
        switch engine.status {
        case .missingModel: return .orange
        case .failed: return .red
        default: return .primary
        }
    }

    @ViewBuilder private var banner: some View {
        if case .missingModel = engine.status {
            modelBanner("No model installed yet, so handwriting is not read.")
        } else if case .failed(let message) = engine.status {
            errorBanner("Model load failed: \(message)")
        } else if engine.isV2Model && personalization.needsOnboardingSuggestion && !dismissedOnboardingBanner {
            onboardingNudgeBanner
        }
    }

    private var equationCanvasView: some View {
            ZStack {
                DotGridBackground()
                    .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 18, style: .continuous)
                            .strokeBorder(Color.secondary.opacity(0.22), lineWidth: 1)
                    )

                PencilCanvasView(
                    controller: equationCanvas,
                    pencilOnly: pencilOnly,
                    isDark: colorScheme == .dark,
                    onDrawingChanged: handleDrawingChanged,
                    onBeginStroke: handleBeginStroke,
                    onEndStroke: handleEndStroke
                )
                .background(
                    GeometryReader { geo in
                        Color.clear
                            .onAppear { canvasSize = geo.size }
                            .onChange(of: geo.size) { _, new in canvasSize = new }
                    }
                )
                .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))

                TutorOverlayView(ink: tutor.canvasInk)
                    .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))

                tutorNote

                if equationCanvas.strokeCount == 0 && player.state == .idle {
                    VStack(spacing: 8) {
                        Image(systemName: "pencil.tip.crop.circle")
                            .font(.system(size: 38))
                            .foregroundStyle(.tertiary)
                        Text("Draw an equation with Apple Pencil")
                            .font(.headline)
                            .foregroundStyle(.secondary)
                        Text(pencilOnly ? "Apple Pencil only (palm rejection active)" : "Apple Pencil or finger")
                            .font(.caption)
                            .foregroundStyle(.tertiary)
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .allowsHitTesting(false)
                }
            }
    }

    private var canvasActionBar: some View {
        HStack(spacing: 10) {
            if let result = reader.result {
                HStack(spacing: 6) {
                    Text(String(format: "%.0f%% confident", result.overallConfidence * 100))
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)

                    if reader.isRefining {
                        ProgressView()
                            .controlSize(.mini)
                    } else if result.matchedCorrectionCache {
                        Text("Saved")
                            .font(.caption2.weight(.semibold))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(Color.blue.opacity(0.18))
                            .foregroundStyle(.blue)
                            .clipShape(Capsule())
                    } else if result.r2lChangedWinner {
                        Text("R2L Pick")
                            .font(.caption2.weight(.semibold))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(Color.purple.opacity(0.22))
                            .foregroundStyle(.purple)
                            .clipShape(Capsule())
                    } else if result.prefixVerifiedCount > 0 {
                        Text("\(result.prefixVerifiedCount) cached")
                            .font(.caption2.weight(.medium))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(Color.green.opacity(0.18))
                            .foregroundStyle(.green)
                            .clipShape(Capsule())
                    }

                    if result.usedWriterStyle || result.usedLoRAAdapter {
                        Text(
                            result.usedWriterStyle && result.usedLoRAAdapter
                                ? "Style+LoRA"
                                : (result.usedLoRAAdapter ? "LoRA" : "Style")
                        )
                            .font(.caption2.weight(.semibold))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(Color.teal.opacity(0.18))
                            .foregroundStyle(.teal)
                            .clipShape(Capsule())
                    }
                }
            }

            Spacer()

            tutorStatusChip

            Button {
                runTutorCheck(strokes: equationCanvas.extractRawStrokes())
            } label: {
                Label("Check", systemImage: "checkmark.bubble")
                    .font(.subheadline.weight(.semibold))
            }
            .buttonStyle(.bordered)
            .tint(Self.tutorTint)
            .disabled(equationCanvas.strokeCount == 0 || engine.status != .ready)

            Button {
                showTutorSheet = true
            } label: {
                Image(systemName: "graduationcap")
                    .font(.body.weight(.medium))
            }
            .buttonStyle(.bordered)
            .accessibilityLabel("Tutor settings")

            if !autoRecognize {
                Button {
                    readEquation(immediate: true)
                } label: {
                    Label("Recognize", systemImage: "sparkles")
                        .font(.subheadline.weight(.semibold))
                }
                .buttonStyle(.borderedProminent)
                .disabled(equationCanvas.strokeCount == 0 || engine.status != .ready)
            }

            Button {
                tutorPenLiftedAt = nil
                equationCanvas.undo()
            } label: {
                Image(systemName: "arrow.uturn.backward")
                    .font(.body.weight(.medium))
            }
            .buttonStyle(.bordered)
            .disabled(!equationCanvas.canUndo)

            Button {
                tutorPenLiftedAt = nil
                equationCanvas.redo()
            } label: {
                Image(systemName: "arrow.uturn.forward")
                    .font(.body.weight(.medium))
            }
            .buttonStyle(.bordered)
            .disabled(!equationCanvas.canRedo)

            Button(role: .destructive) {
                clearEquation()
            } label: {
                Label("Clear", systemImage: "trash")
                    .font(.subheadline.weight(.medium))
            }
            .buttonStyle(.bordered)
            .disabled(equationCanvas.strokeCount == 0 && reader.result == nil)
        }
    }

    private var previewPanel: some View {
        VStack(spacing: 8) {
            ZStack(alignment: .topTrailing) {
                KaTeXWebView(
                    latex: reader.result?.latex ?? "",
                    isDark: colorScheme == .dark
                )
                .frame(height: expandPreview ? 240 : 124)
                .overlay(alignment: .bottomLeading) {
                    if let change = reader.change { RefinementRow(change: change) }
                }

                HStack(spacing: 6) {
                    if engine.isRecognizing && !reader.isRefining {
                        ProgressView()
                            .controlSize(.small)
                    }
                    Button {
                        withAnimation(.easeInOut(duration: 0.2)) {
                            expandPreview.toggle()
                        }
                    } label: {
                        Image(systemName: expandPreview ? "arrow.down.right.and.arrow.up.left" : "arrow.up.left.and.arrow.down.right")
                            .font(.caption.weight(.semibold))
                            .padding(6)
                            .background(.ultraThinMaterial, in: Circle())
                    }
                    .buttonStyle(.plain)
                    .help(expandPreview ? "Compact Preview" : "Expand Preview for Multi-line Math")
                }
                .padding(6)
            }

            Divider()

            HStack(alignment: .center, spacing: 10) {
                if expandPreview {
                    ScrollView(.vertical, showsIndicators: true) {
                        Text(reader.result?.latex.isEmpty == false ? reader.result!.latex : "LaTeX output appears here")
                            .font(.system(.callout, design: .monospaced))
                            .foregroundStyle(reader.result?.latex.isEmpty == false ? .primary : .tertiary)
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .frame(maxHeight: 84)
                } else {
                    ScrollView(.horizontal, showsIndicators: true) {
                        Text(reader.result?.latex.isEmpty == false ? reader.result!.latex : "LaTeX output appears here")
                            .font(.system(.callout, design: .monospaced))
                            .foregroundStyle(reader.result?.latex.isEmpty == false ? .primary : .tertiary)
                            .textSelection(.enabled)
                            .lineLimit(1)
                    }
                }

                Button {
                    showCorrectionSheet = true
                } label: {
                    Label(
                        savedCorrectionFeedback ? "Saved" : "Correct",
                        systemImage: savedCorrectionFeedback ? "checkmark.circle" : "pencil.line"
                    )
                    .font(.caption.weight(.semibold))
                }
                .buttonStyle(.bordered)
                .disabled(equationCanvas.strokeCount == 0)

                Button {
                    guard let tex = reader.result?.latex, !tex.isEmpty else { return }
                    UIPasteboard.general.string = tex
                    copiedFeedback = true
                    DispatchQueue.main.asyncAfter(deadline: .now() + 1.4) {
                        copiedFeedback = false
                    }
                } label: {
                    Label(copiedFeedback ? "Copied" : "Copy", systemImage: copiedFeedback ? "checkmark" : "doc.on.doc")
                        .font(.caption.weight(.semibold))
                }
                .buttonStyle(.bordered)
                .disabled(reader.result?.latex.isEmpty != false)
            }
        }
        .padding(12)
        .background(Color(uiColor: .secondarySystemGroupedBackground))
        .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .strokeBorder(Color.secondary.opacity(0.15), lineWidth: 1)
        )
    }

    private var correctionSheet: some View {
        let strokes = equationCanvas.extractRawStrokes()
        let predicted = reader.result?.latex ?? ""
        return CorrectionEditorSheet(
            strokes: strokes, predictedLatex: predicted, isDark: colorScheme == .dark
        ) { corrected in
            personalization.saveCorrection(strokes: strokes, predictedLatex: predicted, correctedLatex: corrected)
            savedCorrectionFeedback = true
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.6) {
                savedCorrectionFeedback = false
            }
        }
        .presentationDetents([.medium, .large])
    }

    private var onboardingNudgeBanner: some View {
        HStack(spacing: 10) {
            Image(systemName: "wand.and.stars")
                .foregroundStyle(Color.accentColor)
            Text("Personalize InkTeX to your handwriting (~2 min guided session for FiLM + LoRA).")
                .font(.subheadline)
            Spacer()
            Button("Start") {
                showOnboardingCover = true
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.small)
            Button {
                dismissedOnboardingBanner = true
            } label: {
                Image(systemName: "xmark")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
            }
            .buttonStyle(.plain)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 9)
        .background(Color.accentColor.opacity(0.11))
    }

    private func modelBanner(_ message: String) -> some View {
        HStack {
            Image(systemName: "tray.and.arrow.down.fill")
                .foregroundStyle(.orange)
            Text(message)
                .font(.subheadline)
            Spacer()
            Button("Open models") { showModelSheet = true }
                .buttonStyle(.borderedProminent)
                .controlSize(.small)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .background(Color.orange.opacity(0.14))
    }

    private func errorBanner(_ message: String, onDismiss: (() -> Void)? = nil) -> some View {
        HStack {
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundStyle(.red)
            Text(message)
                .font(.caption)
                .lineLimit(2)
            Spacer()
            if let onDismiss {
                Button("Dismiss", action: onDismiss)
                    .font(.caption.weight(.semibold))
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 8)
        .background(Color.red.opacity(0.14))
    }

    // MARK: - Models

    private func connect() {
        tutor.prepare()
        reader.recognize = { [weak engine] strokes, modality, decoding in
            guard let engine else { throw CancellationError() }
            return try await engine.recognize(strokes: strokes, modality: modality, decodingMode: decoding)
        }
        equationCanvas.onPenDown = { [weak reader] in reader?.penDown() }
        equationCanvas.onPenUp = { [weak reader] in reader?.penUp() }
        personalization.onStateChanged = { state in
            engine.applyPersonalization(state)
            rereadEquation()
        }
        engine.applyPersonalization(personalization.currentState())
        store.onInstalled = { installed, wasImported in
            switch installed.kind {
            case .recognizer:
                // A finished download must not swap the model someone is working with.
                let loaded = engine.loadedBundle?.directory.standardizedFileURL
                if wasImported || loaded == nil || loaded == installed.directory.standardizedFileURL {
                    use(installed.directory)
                }
            case .coordinator:
                unloadPage()
                if mode == .page { openPage() }
            }
        }
    }

    private func use(_ folder: URL) {
        let source = "Imported (\(folder.lastPathComponent))"
        if let bundle = ModelBundleLocator.validateBundle(at: folder, sourceDescription: source) {
            engine.selectBundle(bundle)
        } else {
            store.message = "This model could not be opened. Remove it and install it again."
        }
    }

    private func remove(_ folder: URL) {
        let isLoaded = engine.loadedBundle?.directory.standardizedFileURL == folder.standardizedFileURL
        let isCoordinator = CoordinatorBundle.locate()?.standardizedFileURL == folder.standardizedFileURL
        if isLoaded { engine.unloadModel() }
        if isCoordinator { unloadPage() }
        store.remove(folder)
        if isLoaded { engine.reloadModel() }
        if isCoordinator && mode == .page { openPage() }
    }

    private func openPage() {
        guard !isPageLoaded else { return }
        isPageLoaded = true
        Task {
            // Meaningless while the recogniser loads at the same time.
            let before = engine.status == .loading ? nil : MemoryMonitor.trim()
            await pageSession.load()
            if let before, pageSession.status == .ready, engine.status != .loading {
                coordinatorRAM = max(0, MemoryMonitor.trim() - before)
            }
        }
    }

    /// The next switch to page mode loads it again.
    private func unloadPage() {
        pageSession.unload()
        isPageLoaded = false
        coordinatorRAM = nil
    }

    private var perf: PerfSnapshot {
        var perf: PerfSnapshot
        switch mode {
        case .equation:
            perf = PerfSnapshot(result: reader.result, change: reader.change, recognizer: engine.recognizerInfo)
        case .page:
            perf = pageSession.perf
            perf.recognizer = engine.recognizerInfo
        }
        if engine.status == .ready { perf.memory.baselineMB = engine.memorySnapshot.baselineMB }
        perf.memory.components = engine.memoryComponents.map { .init(name: $0.name, megabytes: $0.ramMB) }
        if let coordinatorRAM, pageSession.isLoaded {
            perf.memory.components.append(.init(name: "Page coordinator", megabytes: coordinatorRAM + pageSession.coreMLMegabytes))
        }
        return perf
    }

    // MARK: - Demos

    private static func mode(of demo: InkDemo) -> Mode { demo.mode == .page ? .page : .equation }

    private func startChosenDemo() {
        guard let demo = chosenDemo else { return }
        if canvas(for: demo).hasUserInk { asksToReplaceInk = true } else { play(demo) }
    }

    private func canvas(for demo: InkDemo) -> PencilCanvasController {
        Self.mode(of: demo) == .page ? pageCanvas : equationCanvas
    }

    private func play(_ demo: InkDemo) {
        chosenDemo = nil
        dismissedWelcome = true
        mode = Self.mode(of: demo)
        // The page view may not be on screen to notice that its canvas is cleared.
        if mode == .equation { clearEquation() } else { pageSession.strokesChanged([]) }
        player.play(demo, on: canvas(for: demo))
    }

    // MARK: - Reading one equation

    private func clearEquation() {
        if let demo = player.demo, Self.mode(of: demo) == .equation { player.stop() }
        equationCanvas.clear()
        engine.clearCaches()
        reader.clear()
        tutorPenLiftedAt = nil
        tutor.clearPage()
    }

    private func handleDrawingChanged(_ strokes: [RawStroke]) {
        if strokes.isEmpty {
            engine.clearCaches()
            reader.clear()
            tutor.clearPage()
            return
        }
        if autoRecognize { readEquation(strokes) } else { reader.stop() }
        if tutorPenIsDown {
            tutorDrawingChangedDuringStroke = true
        } else {
            scheduleTutorAutoCheck(strokes, liftedAt: tutorPenLiftedAt ?? .now)
        }
    }

    /// The image the loaded model would see.
    private static func strip(_ strokes: [RawStroke], for bundle: LocatedModelBundle) -> (height: Int, width: Int, lumBytes: [UInt8], orderBytes: [UInt8]) {
        if let v3 = bundle.v3 {
            let strip = StripRasterizerV3(config: v3.manifest.vision).render(strokes)
            return (strip.height, strip.width, Array(strip.ink), Array(strip.order))
        }
        let config = bundle.manifest.vision
        let strip = bundle.isV2
            ? StripRasterizer.renderV2(strokes: strokes, config: config) : StripRasterizer.render(strokes: strokes, config: config)
        return (strip.height, strip.width, strip.lumBytes, strip.orderBytes)
    }

    /// For ink that is already there, after the model or its settings changed.
    private func rereadEquation() {
        isEquationStale = mode != .equation
        if autoRecognize && !isEquationStale { readEquation(immediate: true) }
    }

    private func readEquation(_ newStrokes: [RawStroke]? = nil, immediate: Bool = false) {
        let strokes = newStrokes ?? equationCanvas.extractRawStrokes()
        guard !strokes.isEmpty, engine.status == .ready else { return reader.stop() }

        // Optional Tier 3a: instant exact-geometry personal correction cache (<0.1 ms, opt-in)
        if let bundle = engine.loadedBundle,
           let cached = personalization.lookupCachedCorrection(for: strokes) {
            let strip = Self.strip(strokes, for: bundle)
            reader.show(RecognitionResult(
                latex: cached.correctedLatex,
                decodedTokens: [],
                overallConfidence: 1.0,
                totalMs: 0.1,
                encodeMs: 0,
                decodeMs: 0,
                r2lMs: 0,
                strokeCount: strokes.count,
                pointCount: strokes.reduce(0) { $0 + $1.points.count },
                stripHeight: strip.height,
                stripWidth: strip.width,
                visionGridW: 0,
                visionGridH: 0,
                stripLumBytes: strip.lumBytes,
                stripOrderBytes: strip.orderBytes,
                modality: modality,
                decodingMode: decodingMode,
                r2lUsed: false,
                r2lChangedWinner: false,
                prefixVerifiedCount: 0,
                encoderCacheHit: true,
                beams: [],
                truncated: false,
                isV2Model: engine.isV2Model,
                chunkBucket: nil,
                activeProfileName: personalization.activeProfile?.name,
                usedWriterStyle: false,
                usedLoRAAdapter: false,
                matchedCorrectionCache: true
            ))
            return
        }

        let isV3 = engine.equationRecognizer != nil
        reader.read(EquationReader.Request(
            strokes: strokes, modality: modality, decoding: decodingMode, timing: isV3 ? .v3 : .legacy,
            twoPhase: engine.liveTwoPhase && decodingMode != .greedy && (isV3 || !immediate), immediate: immediate))
    }

    // MARK: - Tutor

    private static let tutorTint = Color(red: 0.722, green: 0.353, blue: 0.204)

    @ViewBuilder private var tutorStatusChip: some View {
        switch tutor.phase {
        case .reading, .asking, .writing:
            HStack(spacing: 6) {
                ProgressView().controlSize(.mini)
                Text(tutor.phase.label).font(.caption).foregroundStyle(.secondary)
            }
        case .failed(let message):
            Button { showTutorSheet = true } label: {
                Text(message)
                    .font(.caption)
                    .lineLimit(1)
                    .foregroundStyle(.red)
                    .frame(maxWidth: 260)
            }
            .buttonStyle(.plain)
            if tutor.verdict?.status == .error { explainButton }
        case .showing, .nothingFound:
            HStack(spacing: 6) {
                switch tutor.verdict?.status {
                case .correct: Text("Looks right").foregroundStyle(Color(red: 0.369, green: 0.604, blue: 0.471))
                case .incomplete: Text("Keep going").foregroundStyle(Color(red: 0.369, green: 0.604, blue: 0.471))
                case .error: explainButton
                case nil: Text(tutor.phase.label).foregroundStyle(.secondary)
                }
                if let source = tutor.verdictSource {
                    Text(source).font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
                }
            }
            .font(.caption.weight(.semibold))
            .lineLimit(1)
        case .idle:
            EmptyView()
        }
    }

    private var explainButton: some View {
        Button(explainsMistake ? "Hide" : "Explain", systemImage: explainsMistake ? "eye.slash" : "lightbulb") {
            withAnimation { explainsMistake.toggle() }
        }
        .font(.caption.weight(.semibold))
        .tint(Self.tutorTint)
    }

    /// What is missing, or on request the explanation of a mistake. Stands on the paper below the ink.
    @ViewBuilder private var tutorNote: some View {
        if tutor.isShowingFeedback, let verdict = tutor.verdict, verdict.status == .incomplete || explainsMistake,
           let text = verdict.note(withCorrection: explainsMistake) {
            VStack {
                Spacer(minLength: 0)
                TutorNote(text: text)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 10)
                    .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                    .padding(14)
            }
            .allowsHitTesting(false)
            .transition(.opacity)
        }
    }

    private func handleBeginStroke() {
        tutorPenIsDown = true
        tutorDrawingChangedDuringStroke = false
        tutorPenLiftedAt = nil
        tutor.dismiss()
    }

    private func handleEndStroke(at liftedAt: ContinuousClock.Instant) {
        tutorPenIsDown = false
        tutorPenLiftedAt = liftedAt
        // If the stroke has yet to be committed, handleDrawingChanged will schedule it.
        if tutorDrawingChangedDuringStroke {
            scheduleTutorAutoCheck(equationCanvas.extractRawStrokes(), liftedAt: liftedAt)
        }
    }

    private func runTutorCheck(strokes: [RawStroke], automatic: TutorAutoCheckSchedule? = nil) {
        guard !strokes.isEmpty, engine.status == .ready else { return }
        let modality = modality
        let decoding = decodingMode == .greedy ? DecodingMode.beam : decodingMode
        tutor.check(page: strokes, canvasSize: canvasSize, apiKey: TutorKeychain.read, automatic: automatic) { [engine] line in
            try await TutorReading(engine.recognize(
                strokes: line, modality: modality, decodingMode: decoding, reportsProgress: automatic == nil))
        }
    }

    private func scheduleTutorAutoCheck(_ strokes: [RawStroke], liftedAt: ContinuousClock.Instant) {
        guard tutorAutoCheck else { return }
        runTutorCheck(strokes: strokes, automatic: TutorAutoCheckSchedule(liftedAt: liftedAt, pace: TutorPreferences.autoCheckPace()))
    }
}

private extension View {
    /// The usual sheet leaves half of a large iPad's screen unused.
    @ViewBuilder func pageSizedSheet() -> some View {
        if #available(iOS 18, *) { presentationSizing(.page) } else { self }
    }
}

/// Greedy and refined text side by side, highlighted for a moment when they start to differ.
private struct RefinementRow: View {
    let change: EquationReader.TextChange
    @State private var isHighlighted = true

    var body: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                Label("Refined", systemImage: "sparkles").foregroundStyle(.purple)
                reading(change.greedy, change.greedyConfidence).foregroundStyle(.secondary)
                Image(systemName: "arrow.right").foregroundStyle(.secondary)
                reading(change.refined, change.refinedConfidence)
            }
            .font(.caption)
            .lineLimit(1)
            .padding(.horizontal, 8)
            .padding(.vertical, 5)
        }
        .background(Color.purple.opacity(isHighlighted ? 0.25 : 0.06))
        .background(.regularMaterial)
        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        .task(id: change) {
            isHighlighted = true
            try? await Task.sleep(for: .seconds(1))
            withAnimation(.easeOut(duration: 0.6)) { isHighlighted = false }
        }
    }

    private func reading(_ latex: String, _ confidence: Float?) -> some View {
        HStack(spacing: 4) {
            Text(latex).font(.caption.monospaced())
            if let confidence { Text(String(format: "%.0f%%", confidence * 100)).monospacedDigit().bold() }
        }
    }
}

private struct DotGridBackground: View {
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        Canvas { context, size in
            let bg = colorScheme == .dark ? Color(white: 0.11) : Color.white
            context.fill(Path(CGRect(origin: .zero, size: size)), with: .color(bg))

            let spacing: CGFloat = 24
            let dotColor = colorScheme == .dark ? Color.white.opacity(0.11) : Color.black.opacity(0.09)
            var y: CGFloat = spacing
            while y < size.height {
                var x: CGFloat = spacing
                while x < size.width {
                    let rect = CGRect(x: x - 1, y: y - 1, width: 2, height: 2)
                    context.fill(Path(ellipseIn: rect), with: .color(dotColor))
                    x += spacing
                }
                y += spacing
            }
        }
    }
}
