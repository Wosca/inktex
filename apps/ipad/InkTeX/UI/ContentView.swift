import SwiftUI
import UIKit

struct ContentView: View {
    @StateObject private var engine = InkTeXEngine()
    @StateObject private var personalization = PersonalizationStore()
    @StateObject private var canvasController = PencilCanvasController()
    @StateObject private var tutor = TutorCoordinator()
    @Environment(\.colorScheme) private var colorScheme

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
    @State private var showCorrectionSheet: Bool = false
    @State private var savedCorrectionFeedback: Bool = false

    @State private var latestResult: RecognitionResult?
    @State private var isRefiningBeam: Bool = false
    @State private var errorMessage: String?
    @State private var copiedFeedback: Bool = false
    @State private var recognitionTask: Task<Void, Never>?
    @State private var requestGeneration: Int = 0

    // AI tutor (Gemini check + InkForge handwriting feedback)
    @AppStorage("tutor.autoCheck") private var tutorAutoCheck: Bool = false
    @State private var showTutorSheet: Bool = false
    @State private var tutorAutoCheckTask: Task<Void, Never>?
    @State private var canvasSize: CGSize = .zero

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                if case .missingModel = engine.status {
                    missingModelBanner
                } else if case .failed(let msg) = engine.status {
                    errorBanner("Model load failed: \(msg)")
                } else if let errorMessage {
                    errorBanner(errorMessage)
                } else if engine.status == .ready && personalization.needsOnboardingSuggestion && !dismissedOnboardingBanner {
                    onboardingNudgeBanner
                }

                // Scrollable Rendered LaTeX + Raw LaTeX Card
                previewPanel
                    .padding(.horizontal, 16)
                    .padding(.top, 10)
                    .padding(.bottom, 10)

                // Main Apple Pencil Drawing Canvas
                ZStack {
                    DotGridBackground()
                        .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: 18, style: .continuous)
                                .strokeBorder(Color.secondary.opacity(0.22), lineWidth: 1)
                        )

                    PencilCanvasView(
                        controller: canvasController,
                        pencilOnly: pencilOnly,
                        isDark: colorScheme == .dark,
                        onDrawingChanged: handleDrawingChanged,
                        onBeginStroke: handleBeginStroke
                    )
                    .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
                    .background(
                        GeometryReader { geo in
                            Color.clear
                                .onAppear { canvasSize = geo.size }
                                .onChange(of: geo.size) { _, new in canvasSize = new }
                        }
                    )

                    TutorOverlayView(tutor: tutor)
                        .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))

                    if canvasController.strokeCount == 0 {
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
                .padding(.horizontal, 16)

                // Dedicated Bottom Action Bar (instant Clear/Undo + Decoding Switcher)
                canvasActionBar
                    .padding(.horizontal, 16)
                    .padding(.vertical, 10)
            }
            .background(Color(uiColor: .systemGroupedBackground))
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                // Clean Settings + Personalization icons on top-left
                ToolbarItemGroup(placement: .topBarLeading) {
                    Button {
                        showModelSheet = true
                    } label: {
                        Image(systemName: settingsIconName)
                            .foregroundStyle(settingsIconColor)
                    }
                    .help("Model & Settings")

                    Button {
                        showPersonalizationSheet = true
                    } label: {
                        Image(
                            systemName: personalization.isAnyPersonalizationActive
                                ? "person.crop.circle.badge.checkmark"
                                : "person.crop.circle"
                        )
                        .foregroundStyle(personalization.isAnyPersonalizationActive ? Color.accentColor : Color.primary)
                    }
                    .help("Handwriting Personalization")

                    Button {
                        showTutorSheet = true
                    } label: {
                        Image(systemName: "graduationcap")
                    }
                    .help("Tutor settings")
                }

                ToolbarItem(placement: .principal) {
                    Picker("Modality", selection: $modality) {
                        ForEach(ModalityMode.allCases) { mode in
                            Text(mode.title).tag(mode)
                        }
                    }
                    .pickerStyle(.segmented)
                    .frame(width: 240)
                    .onChange(of: modality) { _, _ in
                        let strokes = canvasController.extractRawStrokes()
                        if !strokes.isEmpty {
                            triggerRecognition(strokes, immediate: true)
                        }
                    }
                }

                ToolbarItemGroup(placement: .topBarTrailing) {
                    Button {
                        pencilOnly.toggle()
                    } label: {
                        Image(systemName: pencilOnly ? "applepencil.tip" : "hand.draw")
                    }
                    .help(pencilOnly ? "Pencil Only" : "Pencil + Touch")

                    Button {
                        autoRecognize.toggle()
                    } label: {
                        Image(systemName: autoRecognize ? "bolt.fill" : "bolt.slash")
                    }
                    .help(autoRecognize ? "Auto-recognize ON" : "Manual recognize")

                    Button {
                        showInspectorSheet = true
                    } label: {
                        Image(systemName: "eye")
                    }
                    .disabled(latestResult == nil)
                    .help("Inspect Vision Strip, Confidence & Beams")
                }
            }
            .sheet(isPresented: $showModelSheet) {
                ModelSetupSheet(engine: engine)
            }
            .sheet(isPresented: $showTutorSheet) {
                TutorSettingsSheet(tutor: tutor)
            }
            .sheet(isPresented: $showPersonalizationSheet) {
                PersonalizationSheet(store: personalization, engine: engine)
            }
            .fullScreenCover(isPresented: $showOnboardingCover) {
                PersonalizationOnboardingView(store: personalization, engine: engine)
            }
            .sheet(isPresented: $showCorrectionSheet) {
                let strokes = canvasController.extractRawStrokes()
                CorrectionEditorSheet(
                    strokes: strokes,
                    predictedLatex: latestResult?.latex ?? "",
                    isDark: colorScheme == .dark
                ) { corrected in
                    personalization.saveCorrection(
                        strokes: strokes,
                        predictedLatex: latestResult?.latex ?? "",
                        correctedLatex: corrected
                    )
                    savedCorrectionFeedback = true
                    DispatchQueue.main.asyncAfter(deadline: .now() + 1.6) {
                        savedCorrectionFeedback = false
                    }
                }
                .presentationDetents([.medium, .large])
            }
            .sheet(isPresented: $showInspectorSheet) {
                if let result = latestResult {
                    InspectorSheet(
                        result: result,
                        memorySnapshot: engine.memorySnapshot,
                        stripColorMode: $stripColorMode,
                        onRefreshMemory: { engine.refreshMemory() }
                    )
                    .presentationDetents([.medium, .large])
                }
            }
            .onAppear {
                personalization.onStateChanged = { state in
                    engine.applyPersonalization(state)
                    let strokes = canvasController.extractRawStrokes()
                    if !strokes.isEmpty && autoRecognize {
                        triggerRecognition(strokes, immediate: true)
                    }
                }
                engine.applyPersonalization(personalization.currentState())
                tutor.prepare()
            }
        }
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

    private var canvasActionBar: some View {
        HStack(spacing: 10) {
            Picker("Decoding", selection: $decodingMode) {
                Text("Greedy").tag(DecodingMode.greedy)
                Text("Beam \(engine.beamWidth)").tag(DecodingMode.beam)
                Text(engine.hasR2LScorer ? "Beam+R2L" : "Beam+R2L*").tag(DecodingMode.beamR2L)
            }
            .pickerStyle(.segmented)
            .frame(width: 245)
            .controlSize(.small)
            .onChange(of: decodingMode) { _, _ in
                let strokes = canvasController.extractRawStrokes()
                if !strokes.isEmpty {
                    triggerRecognition(strokes, immediate: true)
                }
            }

            if let result = latestResult {
                HStack(spacing: 6) {
                    Text(String(format: "%.0f%% · %.0f ms", result.overallConfidence * 100, result.totalMs))
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)

                    if isRefiningBeam {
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

            if engine.showLiveRamInBar && engine.memorySnapshot.currentFootprintMB > 0 {
                Button {
                    engine.refreshMemory()
                    showModelSheet = true
                } label: {
                    Label(String(format: "%.0f MB", engine.memorySnapshot.currentFootprintMB), systemImage: "memorychip")
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)
                        .padding(.horizontal, 7)
                        .padding(.vertical, 3)
                        .background(Color.secondary.opacity(0.12))
                        .clipShape(Capsule())
                }
                .buttonStyle(.plain)
            }

            Spacer()

            tutorStatusChip

            Button {
                runTutorCheck()
            } label: {
                Label("Check", systemImage: "checkmark.bubble")
                    .font(.subheadline.weight(.semibold))
            }
            .buttonStyle(.bordered)
            .tint(Color(red: 0.722, green: 0.353, blue: 0.204))
            .disabled(canvasController.strokeCount == 0 || engine.status != .ready || tutor.phase.isBusy)

            if !autoRecognize {
                Button {
                    triggerRecognition(canvasController.extractRawStrokes(), immediate: true)
                } label: {
                    Label("Recognize", systemImage: "sparkles")
                        .font(.subheadline.weight(.semibold))
                }
                .buttonStyle(.borderedProminent)
                .disabled(canvasController.strokeCount == 0 || engine.status != .ready)
            }

            Button {
                canvasController.undo()
            } label: {
                Image(systemName: "arrow.uturn.backward")
                    .font(.body.weight(.medium))
            }
            .buttonStyle(.bordered)
            .disabled(!canvasController.canUndo)

            Button {
                canvasController.redo()
            } label: {
                Image(systemName: "arrow.uturn.forward")
                    .font(.body.weight(.medium))
            }
            .buttonStyle(.bordered)
            .disabled(!canvasController.canRedo)

            Button(role: .destructive) {
                clearAll()
            } label: {
                Label("Clear", systemImage: "trash")
                    .font(.subheadline.weight(.medium))
            }
            .buttonStyle(.bordered)
            .disabled(canvasController.strokeCount == 0 && latestResult == nil)
        }
    }

    private func clearAll() {
        requestGeneration += 1
        recognitionTask?.cancel()
        recognitionTask = nil
        isRefiningBeam = false
        canvasController.clear()
        engine.clearCaches()
        latestResult = nil
        errorMessage = nil
        tutorAutoCheckTask?.cancel()
        tutor.reset()
    }

    @ViewBuilder
    private var tutorStatusChip: some View {
        switch tutor.phase {
        case .reading, .asking, .writing:
            HStack(spacing: 6) {
                ProgressView().controlSize(.mini)
                Text(tutor.phase.label).font(.caption).foregroundStyle(.secondary)
            }
        case .failed(let message):
            Button {
                showTutorSheet = true
            } label: {
                Text(message)
                    .font(.caption)
                    .lineLimit(1)
                    .foregroundStyle(.red)
                    .frame(maxWidth: 260)
            }
            .buttonStyle(.plain)
        case .showing:
            if let v = tutor.verdict, v.status != .error {
                Text(v.status == .correct ? "Looks right" : "Keep going")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(Color(red: 0.369, green: 0.604, blue: 0.471))
            }
        case .idle:
            EmptyView()
        }
    }

    private func handleBeginStroke() {
        tutorAutoCheckTask?.cancel()
        if tutor.phase.isBusy {
            tutor.reset()
        } else {
            tutor.dismiss()
        }
    }

    private func runTutorCheck() {
        tutorAutoCheckTask?.cancel()
        let strokes = canvasController.extractRawStrokes()
        guard !strokes.isEmpty, engine.status == .ready else { return }
        let selectedModality = modality
        let selectedDecoding = decodingMode == .greedy ? DecodingMode.beam : decodingMode
        tutor.check(page: strokes, canvasSize: canvasSize, apiKey: TutorKeychain.read()) { lineStrokes in
            try await engine.recognize(strokes: lineStrokes, modality: selectedModality,
                                       decodingMode: selectedDecoding).latex
        }
    }

    private func scheduleTutorAutoCheck() {
        tutorAutoCheckTask?.cancel()
        guard tutorAutoCheck else { return }
        tutorAutoCheckTask = Task {
            try? await Task.sleep(nanoseconds: 2_000_000_000)
            guard !Task.isCancelled, !tutor.phase.isBusy, !tutor.hasInk else { return }
            runTutorCheck()
        }
    }

    private var previewPanel: some View {
        VStack(spacing: 8) {
            ZStack(alignment: .topTrailing) {
                KaTeXWebView(
                    latex: latestResult?.latex ?? "",
                    isDark: colorScheme == .dark
                )
                .frame(height: expandPreview ? 240 : 124)

                HStack(spacing: 6) {
                    if engine.isRecognizing && !isRefiningBeam {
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
                        Text(latestResult?.latex.isEmpty == false ? latestResult!.latex : "LaTeX output appears here")
                            .font(.system(.callout, design: .monospaced))
                            .foregroundStyle(latestResult?.latex.isEmpty == false ? .primary : .tertiary)
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .frame(maxHeight: 84)
                } else {
                    ScrollView(.horizontal, showsIndicators: true) {
                        Text(latestResult?.latex.isEmpty == false ? latestResult!.latex : "LaTeX output appears here")
                            .font(.system(.callout, design: .monospaced))
                            .foregroundStyle(latestResult?.latex.isEmpty == false ? .primary : .tertiary)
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
                .disabled(canvasController.strokeCount == 0)

                Button {
                    guard let tex = latestResult?.latex, !tex.isEmpty else { return }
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
                .disabled(latestResult?.latex.isEmpty != false)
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

    private var missingModelBanner: some View {
        HStack {
            Image(systemName: "tray.and.arrow.down.fill")
                .foregroundStyle(.orange)
            Text("No model bundle found. Tap to import your exported `model-bundle` folder from Files / AirDrop.")
                .font(.subheadline)
            Spacer()
            Button("Import…") {
                showModelSheet = true
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.small)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .background(Color.orange.opacity(0.14))
    }

    private func errorBanner(_ message: String) -> some View {
        HStack {
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundStyle(.red)
            Text(message)
                .font(.caption)
                .lineLimit(2)
            Spacer()
            Button("Dismiss") { errorMessage = nil }
                .font(.caption.weight(.semibold))
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 8)
        .background(Color.red.opacity(0.14))
    }

    private func handleDrawingChanged(_ strokes: [RawStroke]) {
        if strokes.isEmpty {
            requestGeneration += 1
            recognitionTask?.cancel()
            isRefiningBeam = false
            engine.clearCaches()
            latestResult = nil
            errorMessage = nil
            tutorAutoCheckTask?.cancel()
            tutor.reset()
            return
        }
        scheduleTutorAutoCheck()
        guard autoRecognize else { return }
        triggerRecognition(strokes, immediate: false)
    }

    private func triggerRecognition(_ strokes: [RawStroke], immediate: Bool) {
        requestGeneration += 1
        let myGen = requestGeneration
        recognitionTask?.cancel()
        isRefiningBeam = false
        guard engine.status == .ready else { return }

        let selectedModality = modality
        let selectedDecoding = decodingMode
        let useTwoPhase = !immediate && engine.liveTwoPhase && selectedDecoding != .greedy

        // Optional Tier 3a: instant exact-geometry personal correction cache (<0.1 ms, opt-in)
        if let bundle = engine.loadedBundle,
           let cached = personalization.lookupCachedCorrection(for: strokes) {
            let strip = engine.isV2Model
                ? StripRasterizer.renderV2(strokes: strokes, config: bundle.manifest.vision)
                : StripRasterizer.render(strokes: strokes, config: bundle.manifest.vision)
            latestResult = RecognitionResult(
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
                modality: selectedModality,
                decodingMode: selectedDecoding,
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
            )
            errorMessage = nil
            return
        }

        recognitionTask = Task {
            if !immediate {
                try? await Task.sleep(nanoseconds: 240_000_000)
            }
            if Task.isCancelled || myGen != requestGeneration { return }

            if useTwoPhase {
                // Phase 1: Instant Prefix-Verified Greedy preview (~100-180ms!)
                do {
                    let fastResult = try await engine.recognize(
                        strokes: strokes,
                        modality: selectedModality,
                        decodingMode: .greedy
                    )
                    if !Task.isCancelled && myGen == requestGeneration {
                        latestResult = fastResult
                        errorMessage = nil
                    }
                } catch {
                    if !Task.isCancelled && myGen == requestGeneration {
                        errorMessage = error.localizedDescription
                    }
                    return
                }

                // Wait briefly for user to finish writing before running Beam + R2L polish
                try? await Task.sleep(nanoseconds: 550_000_000)
                if Task.isCancelled || myGen != requestGeneration { return }

                // Phase 2: Batched Beam + R2L polish (reuses cached encoder memory = 0ms encode!)
                isRefiningBeam = true
                defer {
                    if myGen == requestGeneration {
                        isRefiningBeam = false
                    }
                }
                do {
                    let refined = try await engine.recognize(
                        strokes: strokes,
                        modality: selectedModality,
                        decodingMode: selectedDecoding
                    )
                    if !Task.isCancelled && myGen == requestGeneration {
                        latestResult = refined
                        errorMessage = nil
                    }
                } catch {
                    if !Task.isCancelled && myGen == requestGeneration {
                        errorMessage = error.localizedDescription
                    }
                }
            } else {
                do {
                    let result = try await engine.recognize(
                        strokes: strokes,
                        modality: selectedModality,
                        decodingMode: selectedDecoding
                    )
                    if !Task.isCancelled && myGen == requestGeneration {
                        latestResult = result
                        errorMessage = nil
                    }
                } catch {
                    if !Task.isCancelled && myGen == requestGeneration {
                        errorMessage = error.localizedDescription
                    }
                }
            }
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
