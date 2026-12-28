import PencilKit
import SwiftUI
import UIKit

/// The Notebook demo page: full-bleed dotted paper, a stationery top bar, and the tutor's feedback as a calm
/// escalation ladder (Underline → Visual → Nudge → Explain) that only climbs when the student asks. No LaTeX
/// preview on the page; recognition and tutor diagnostics live in a slim footer.
struct NotebookDemoView: View {
    @ObservedObject var engine: InkTeXEngine
    @ObservedObject var tutor: TutorCoordinator
    @Binding var page: AppPage
    var isActive: Bool

    @StateObject private var canvasController = PencilCanvasController()
    @State private var ladder = TutorEscalationController()

    @AppStorage(TutorPreferences.autoCheckKey) private var tutorAutoCheck = false
    @AppStorage(TutorPreferences.playbackModeKey) private var playbackModeRaw = TutorPreferences.playbackModeDefault.rawValue
    @State private var tool: NotebookTool = .pen
    @State private var fingerDraws = NotebookDemoView.fingerDrawsByDefault
    @State private var showTutorSheet = false
    @State private var showInspector = false
    @State private var canvasSize: CGSize = .zero
    @Environment(\.horizontalSizeClass) private var sizeClass

    @State private var penIsDown = false
    @State private var drawingChangedDuringStroke = false
    @State private var penLiftedAt: ContinuousClock.Instant?

    @State private var recognition: NotebookRecognition?
    @State private var recognitionTask: Task<Void, Never>?
    @State private var recognitionGeneration = 0
    @State private var isRecognizing = false

    /// Fingers tap the hint and Apple Pencil writes. Fingers draw too when there's no pencil (Simulator, or a device
    /// without "Only Draw with Apple Pencil").
    private static var fingerDrawsByDefault: Bool {
        #if targetEnvironment(simulator)
        true
        #else
        !UIPencilInteraction.prefersPencilOnlyDrawing
        #endif
    }

    var body: some View {
        VStack(spacing: 0) {
            topBar
            canvasArea
            diagnosticsBar
        }
        .background(NotebookPaper().ignoresSafeArea())
        .environment(\.colorScheme, .light)
        .sheet(isPresented: $showTutorSheet) {
            TutorSettingsSheet(tutor: tutor)
        }
        .onReceive(tutor.canvasInk.$playback) { playback in
            guard isActive else { return }
            ladder.sync(playback, pace: escalationPace)
        }
        .modifier(PencilSqueezeEscalation(enabled: isActive) { escalateHint() })
        .onChange(of: tutorAutoCheck) { _, enabled in
            if !enabled { tutor.cancelAutoCheck() }
        }
        .onChange(of: tool) { _, _ in applyTool() }
        .onChange(of: isActive) { _, active in
            if active {
                ladder.sync(tutor.canvasInk.playback, pace: escalationPace)
            } else {
                ladder.reset(animated: false)
            }
        }
        .onChange(of: canvasSize) { _, size in ladder.canvas = CGRect(origin: .zero, size: size) }
        .onAppear {
            ladder.canvas = CGRect(origin: .zero, size: canvasSize)
            applyTool()
        }
    }

    // MARK: - Top bar

    private var topBar: some View {
        ZStack {
            if sizeClass != .compact {
                titleBlock
            }

            HStack(spacing: 10) {
                AppPageSwitcher(page: $page)
                Spacer(minLength: 8)
                // Narrow windows (Split View, iPhone) get an icon-only Check rather than widening the page.
                ViewThatFits(in: .horizontal) {
                    trailingTools(compact: false)
                    trailingTools(compact: true)
                }
            }
        }
        .padding(.horizontal, sizeClass == .compact ? 10 : 18)
        .frame(height: 56)
        .background(NotebookPalette.paper.opacity(0.88))
        .overlay(alignment: .bottom) {
            Rectangle().fill(NotebookPalette.hairline).frame(height: 0.5)
        }
    }

    private var titleBlock: some View {
        VStack(spacing: 1) {
            Text("Notebook")
                .font(.system(.headline, design: .serif))
                .foregroundStyle(NotebookPalette.ink)
            Text(Date.now.formatted(.dateTime.weekday(.wide).day().month(.wide)))
                .font(.caption2)
                .foregroundStyle(NotebookPalette.secondaryInk)
        }
        .accessibilityElement(children: .combine)
    }

    private var toolCluster: some View {
        HStack(spacing: 2) {
            toolButton(.pen)
                .contextMenu {
                    Toggle(isOn: $fingerDraws) {
                        Label("Draw with finger", systemImage: "hand.draw")
                    }
                }
            toolButton(.eraser)
            Rectangle().fill(NotebookPalette.hairline).frame(width: 0.5, height: 20).padding(.horizontal, 4)
            barIconButton("arrow.uturn.backward", help: "Undo", enabled: canvasController.canUndo) {
                penLiftedAt = nil
                canvasController.undo()
            }
            barIconButton("trash", help: "Clear page",
                          enabled: canvasController.strokeCount > 0 || tutor.canvasInk.hasInk) {
                clearAll()
            }
        }
        .padding(.horizontal, 4)
        .padding(.vertical, 3)
        .background(Capsule().fill(NotebookPalette.chip))
    }

    private func toolButton(_ item: NotebookTool) -> some View {
        Button {
            tool = item
        } label: {
            Image(systemName: item.icon)
                .font(.system(size: 15, weight: .medium))
                .frame(width: 34, height: 30)
                .foregroundStyle(tool == item ? NotebookPalette.terracotta : NotebookPalette.secondaryInk)
                .background {
                    if tool == item {
                        Capsule().fill(Color.white).shadow(color: .black.opacity(0.08), radius: 1.5, x: 0, y: 1)
                    }
                }
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(item.title)
        .accessibilityLabel(item.title)
        .accessibilityAddTraits(tool == item ? .isSelected : [])
    }

    private func barIconButton(_ icon: String, help: String, enabled: Bool = true,
                               action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: icon)
                .font(.system(size: 15, weight: .medium))
                .frame(width: 34, height: 30)
                .foregroundStyle(enabled ? NotebookPalette.ink : NotebookPalette.tertiaryInk)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(!enabled)
        .help(help)
        .accessibilityLabel(help)
    }

    private func trailingTools(compact: Bool) -> some View {
        HStack(spacing: compact ? 4 : 10) {
            toolCluster
            checkButton(compact: compact)
            barIconButton("graduationcap", help: "Tutor settings") { showTutorSheet = true }
        }
    }

    private func checkButton(compact: Bool) -> some View {
        Button {
            runTutorCheck(strokes: canvasController.extractRawStrokes())
        } label: {
            Label("Check", systemImage: "checkmark")
                .labelStyle(CheckLabelStyle(iconOnly: compact))
                .font(.subheadline.weight(.semibold))
                .lineLimit(1)
                .fixedSize()
                .padding(.horizontal, 14)
                .padding(.vertical, 7)
                .foregroundStyle(Color.white)
                .background(Capsule().fill(NotebookPalette.terracotta.opacity(canCheck ? 1 : 0.35)))
        }
        .buttonStyle(.plain)
        .disabled(!canCheck)
        .help("Check my work")
    }

    private var canCheck: Bool { canvasController.strokeCount > 0 && engine.status == .ready }

    // MARK: - Canvas

    private var canvasArea: some View {
        ZStack {
            PencilCanvasView(
                controller: canvasController,
                pencilOnly: !fingerDraws,
                isDark: false,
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

            // Only what the current rung allows is drawn; the handwritten nudge is generated in the background
            // but stays hidden until the student asks for it.
            EscalationInkOverlay(ink: tutor.canvasInk, controller: ladder, isActive: isActive)

            whisper

            // Native UIKit tap target above the canvas: claims finger taps on the underline and its pip only, and
            // passes Apple Pencil (and fingers anywhere else) straight through to the PKCanvasView.
            EscalationTapOverlay(target: ladder.hitRect, onTap: escalateHint, onPencilDown: pencilTouchedHint)

            if canvasController.strokeCount == 0 {
                VStack(spacing: 6) {
                    Text("Write some maths with Apple Pencil")
                        .font(.system(.title3, design: .serif))
                        .foregroundStyle(NotebookPalette.tertiaryInk)
                    Text("Slips get a quiet underline. Tap it, or squeeze Apple Pencil Pro, when you want a hint.")
                        .font(.callout)
                        .foregroundStyle(NotebookPalette.tertiaryInk.opacity(0.85))
                }
                .multilineTextAlignment(.center)
                .padding(40)
                .allowsHitTesting(false)
            }
        }
    }

    /// Level 3's explanation with the corrected line, or level 2's typed nudge when the hint could not be handwritten.
    /// Working that is right but not finished has no ladder; what is missing is said at once. Sits on the paper just
    /// above the footer, with no card around it.
    @ViewBuilder
    private var whisper: some View {
        let text: String? = {
            guard tutor.isShowingFeedback, let verdict = tutor.verdict else { return nil }
            if verdict.status == .incomplete { return verdict.note(withCorrection: false) }
            guard verdict.status == .error, let level = ladder.level, level >= .nudge else { return nil }
            if level == .explain { return verdict.note(withCorrection: true) }
            return hasHintInk || tutor.phase == .writing ? nil : fallbackHintText
        }()
        VStack {
            Spacer(minLength: 0)
            if let text {
                TutorNote(text: text)
                    .padding(.horizontal, 28)
                    .padding(.bottom, 12)
                    .frame(maxWidth: .infinity)
                    .transition(.opacity)
                    .id(text)
            }
        }
        .animation(.easeInOut(duration: 0.45), value: text)
        .allowsHitTesting(false)
    }

    private var hasHintInk: Bool {
        tutor.canvasInk.playback.strokes.contains { $0.role == .hintMath || $0.role == .hintWords }
    }

    private var escalationPace: TutorEscalationPace { playbackMode == .streamHuman ? .human : .fast }

    /// Tap on the underline or pip, an Apple Pencil Pro squeeze, or the footer pill: one rung up.
    private func escalateHint() {
        guard isActive else { return }
        EscalationHaptics.play(ladder.escalate(tutor.canvasInk.playback, focus: tutor.canvasInk.hintFocus))
    }

    /// Text for level 2 when the hint could not be handwritten (no InkForge bundle and uncached words).
    private var fallbackHintText: String? {
        guard let v = tutor.verdict, v.status == .error else { return nil }
        let parts = [v.hintMath.isEmpty ? "" : "$\(v.hintMath)$", v.hintWords].filter { !$0.isEmpty }
        return parts.isEmpty ? nil : parts.joined(separator: "  ")
    }

    // MARK: - Diagnostics footer

    private var diagnosticsBar: some View {
        HStack(spacing: 10) {
            Button {
                showInspector = true
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: "function")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(NotebookPalette.terracotta)
                    Text(latexSummary.isEmpty ? "—" : latexSummary)
                        .font(.system(size: 11.5, design: .monospaced))
                        .foregroundStyle(latexSummary.isEmpty ? NotebookPalette.tertiaryInk : NotebookPalette.ink)
                        .lineLimit(1)
                        .truncationMode(.middle)
                    if isRecognizing {
                        ProgressView().controlSize(.mini)
                    }
                }
                .frame(minWidth: 110, maxWidth: 380, alignment: .leading)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help("Inspect recognition and tutor details")
            .popover(isPresented: $showInspector, arrowEdge: .bottom) {
                NotebookInspector(tutor: tutor, ladder: ladder, recognition: recognition)
                    .frame(width: 440)
                    .frame(maxHeight: 520)
                    .environment(\.colorScheme, .light)
            }

            // Chips scroll rather than widen the page when they don't fit (narrow windows, long messages).
            ScrollView(.horizontal, showsIndicators: false) {
                diagnosticChips
            }
            .frame(maxWidth: .infinity)
            .defaultScrollAnchor(.trailing)
            .scrollBounceBehavior(.basedOnSize)
        }
        .padding(.horizontal, 16)
        .frame(height: 34)
        .background(NotebookPalette.footer.opacity(0.92))
        .overlay(alignment: .top) {
            Rectangle().fill(NotebookPalette.hairline).frame(height: 0.5)
        }
    }

    private var diagnosticChips: some View {
        HStack(spacing: 8) {
            if let recognition {
                diagChip("InkTeX · \(Self.formatMs(recognition.totalMs))")
            }
            tierReadout
            HintLevelPill(controller: ladder, action: escalateHint)
            Button {
                tutorAutoCheck.toggle()
            } label: {
                diagChip(tutorAutoCheck ? "Auto-check" : "Manual",
                         icon: tutorAutoCheck ? "bolt.fill" : "hand.tap",
                         tint: tutorAutoCheck ? NotebookPalette.terracotta : nil)
            }
            .buttonStyle(.plain)
            .help("Toggle auto-check after pen lift")
            Button {
                playbackModeRaw = playbackMode == .streamHuman ? TutorPlaybackMode.streamMaxSpeed.rawValue
                    : TutorPlaybackMode.streamHuman.rawValue
            } label: {
                diagChip(playbackMode == .streamHuman ? "Human" : "Fast", icon: "hare")
            }
            .buttonStyle(.plain)
            .help("Hint playback pace")
            engineStatus
        }
    }

    private var playbackMode: TutorPlaybackMode {
        TutorPlaybackMode(rawValue: playbackModeRaw) ?? TutorPreferences.playbackModeDefault
    }

    @ViewBuilder
    private var tierReadout: some View {
        switch tutor.phase {
        case .writing where (ladder.level ?? .underline) < .nudge:
            // The nudge is pre-warmed silently; don't hint that it exists until it's asked for.
            tierChip
        case .failed(let message) where message.hasPrefix("Hint: ") && (ladder.level ?? .underline) < .nudge:
            tierChip
        case .reading, .asking, .writing:
            HStack(spacing: 5) {
                ProgressView().controlSize(.mini)
                Text(tutor.phase.label)
                    .font(.system(size: 11))
                    .foregroundStyle(NotebookPalette.secondaryInk)
            }
        case .failed(let message):
            Button {
                showTutorSheet = true
            } label: {
                diagChip(message.count > 44 ? String(message.prefix(43)) + "…" : message,
                         icon: "exclamationmark.circle", tint: NotebookPalette.terracotta)
            }
            .buttonStyle(.plain)
        case .nothingFound:
            diagChip(tutor.phase.label)
            tierChip
        case .showing, .idle:
            tierChip
        }
    }

    @ViewBuilder
    private var tierChip: some View {
        if let source = tierSource {
            let tint = tutor.verdict?.status == .correct ? NotebookPalette.sage
                : tutor.verdict?.status == .error ? NotebookPalette.terracotta : nil
            diagChip(source, tint: tint)
        }
    }

    /// `CAS · 2 ms`, `Gemini · 1.9 s`.
    private var tierSource: String? {
        guard let source = tutor.verdictSource else { return nil }
        if source == "Gemini", let ms = tutor.timingsMs.first(where: { $0.0 == "gemini" })?.1 {
            return "Gemini · \(Self.formatMs(ms))"
        }
        return source
    }

    @ViewBuilder
    private var engineStatus: some View {
        switch engine.status {
        case .ready:
            EmptyView()
        case .missingModel:
            Button {
                withAnimation(.easeInOut(duration: 0.22)) { page = .inktex }
            } label: {
                diagChip("No model · import on InkTeX page", icon: "tray.and.arrow.down", tint: .orange)
            }
            .buttonStyle(.plain)
        case .failed:
            diagChip("Model failed", icon: "exclamationmark.triangle", tint: .red)
        default:
            HStack(spacing: 4) {
                ProgressView().controlSize(.mini)
                Text("Loading model").font(.system(size: 11)).foregroundStyle(NotebookPalette.secondaryInk)
                    .lineLimit(1)
            }
            .fixedSize()
        }
    }

    private func diagChip(_ text: String, icon: String? = nil, tint: Color? = nil) -> some View {
        HStack(spacing: 4) {
            if let icon {
                Image(systemName: icon).font(.system(size: 9.5, weight: .semibold))
            }
            Text(text)
                .font(.system(size: 11, weight: .medium).monospacedDigit())
                .lineLimit(1)
        }
        .foregroundStyle(tint ?? NotebookPalette.secondaryInk)
        .padding(.horizontal, 8)
        .padding(.vertical, 3)
        .background(Capsule().fill((tint ?? NotebookPalette.secondaryInk).opacity(0.10)))
        .fixedSize()
    }

    private var latexSummary: String {
        if let recognition, !recognition.lines.isEmpty {
            return recognition.lines.map(\.latex).joined(separator: "  ⏎  ")
        }
        return tutor.lineLatex.joined(separator: "  ⏎  ")
    }

    static func formatMs(_ ms: Double) -> String {
        ms >= 1000 ? String(format: "%.1f s", ms / 1000) : String(format: "%.0f ms", ms)
    }

    // MARK: - Tools

    private func applyTool() {
        let canvas = canvasController.canvas()
        switch tool {
        case .pen:
            canvas.tool = PKInkingTool(.pen, color: UIColor(red: 0.17, green: 0.155, blue: 0.14, alpha: 1), width: 3.2)
        case .eraser:
            canvas.tool = PKEraserTool(.vector)
        }
    }

    private func clearAll() {
        recognitionGeneration += 1
        recognitionTask?.cancel()
        recognitionTask = nil
        isRecognizing = false
        penLiftedAt = nil
        ladder.reset(animated: true)
        tutor.clearPage()
        canvasController.clear()
        recognition = nil
    }

    // MARK: - Pen and tutor (same flow as the InkTeX page)

    private func handleBeginStroke() {
        // Finger taps on the underline never reach the canvas (EscalationTapOverlay claims them), so this is real
        // pen contact.
        penIsDown = true
        drawingChangedDuringStroke = false
        penLiftedAt = nil
        // Pen on the paper: the ladder resets and every mark un-writes.
        ladder.reset(animated: true)
        tutor.dismiss()
    }

    /// Apple Pencil landed on the tap target before UIKit knew it was a pencil: hand the page back to writing.
    private func pencilTouchedHint() {
        ladder.reset(animated: true)
        tutor.dismiss()
    }

    private func handleEndStroke(at liftedAt: ContinuousClock.Instant) {
        penIsDown = false
        penLiftedAt = liftedAt
        if drawingChangedDuringStroke {
            scheduleTutorAutoCheck(canvasController.extractRawStrokes(), liftedAt: liftedAt)
        }
    }

    private func handleDrawingChanged(_ strokes: [RawStroke]) {
        if strokes.isEmpty {
            recognitionGeneration += 1
            recognitionTask?.cancel()
            isRecognizing = false
            recognition = nil
            ladder.reset(animated: true)
            tutor.clearPage()
            return
        }
        if penIsDown {
            drawingChangedDuringStroke = true
        } else {
            scheduleTutorAutoCheck(strokes, liftedAt: penLiftedAt ?? .now)
        }
        scheduleRecognition(strokes)
    }

    private func runTutorCheck(strokes: [RawStroke], automatic: TutorAutoCheckSchedule? = nil) {
        guard !strokes.isEmpty, engine.status == .ready else { return }
        tutor.check(page: strokes, canvasSize: canvasSize, apiKey: TutorKeychain.read, automatic: automatic) { [engine] line in
            try await TutorReading(engine.recognize(strokes: line, modality: .bimodal, decodingMode: .beamR2L,
                                                    reportsProgress: automatic == nil))
        }
    }

    private func scheduleTutorAutoCheck(_ strokes: [RawStroke], liftedAt: ContinuousClock.Instant) {
        guard tutorAutoCheck else { return }
        let schedule = TutorAutoCheckSchedule(liftedAt: liftedAt, pace: TutorPreferences.autoCheckPace())
        runTutorCheck(strokes: strokes, automatic: schedule)
    }

    /// Live per-line greedy recognition for the footer (debounced; the tutor does its own beam pass).
    private func scheduleRecognition(_ strokes: [RawStroke]) {
        recognitionGeneration += 1
        let myGen = recognitionGeneration
        recognitionTask?.cancel()
        guard engine.status == .ready else { return }
        recognitionTask = Task {
            try? await Task.sleep(for: .milliseconds(300))
            guard !Task.isCancelled, myGen == recognitionGeneration else { return }
            isRecognizing = true
            defer { if myGen == recognitionGeneration { isRecognizing = false } }
            let page: [TStroke] = strokes.map { $0.points.map { TPoint($0.x, $0.y) } }
            var lines: [NotebookRecognition.Line] = []
            var total = 0.0
            for group in LineSegmenter.segment(page) {
                do {
                    let result = try await engine.recognize(strokes: group.map { strokes[$0] }, modality: .bimodal,
                                                            decodingMode: .greedy, reportsProgress: false)
                    guard !Task.isCancelled, myGen == recognitionGeneration else { return }
                    lines.append(.init(latex: result.latex, confidence: Double(result.overallConfidence), ms: result.totalMs))
                    total += result.totalMs
                } catch {
                    return
                }
            }
            guard myGen == recognitionGeneration else { return }
            recognition = NotebookRecognition(lines: lines, totalMs: total)
        }
    }
}

// MARK: - Supporting types

private struct CheckLabelStyle: LabelStyle {
    var iconOnly: Bool

    func makeBody(configuration: Configuration) -> some View {
        if iconOnly {
            configuration.icon
        } else {
            HStack(spacing: 6) {
                configuration.icon
                configuration.title
            }
        }
    }
}

enum NotebookTool: String {
    case pen, eraser

    var title: String { self == .pen ? "Pen" : "Eraser" }
    var icon: String { self == .pen ? "pencil.tip" : "eraser" }
}

struct NotebookRecognition: Equatable {
    struct Line: Equatable {
        var latex: String
        var confidence: Double
        var ms: Double
    }

    var lines: [Line]
    var totalMs: Double
}

enum NotebookPalette {
    static let paper = Color(red: 0.980, green: 0.973, blue: 0.949)       // #FAF8F2
    static let dots = Color(red: 0.847, green: 0.831, blue: 0.792)        // #D8D4CA
    static let footer = Color(red: 0.957, green: 0.945, blue: 0.914)
    static let chip = Color(red: 0.937, green: 0.922, blue: 0.882)
    static let hairline = Color(red: 0.882, green: 0.867, blue: 0.827)
    static let ink = Color(red: 0.169, green: 0.153, blue: 0.133)
    static let secondaryInk = Color(red: 0.471, green: 0.443, blue: 0.400)
    static let tertiaryInk = Color(red: 0.663, green: 0.635, blue: 0.576)
    static let terracotta = Color(red: 0.722, green: 0.353, blue: 0.204)
    static let sage = Color(red: 0.369, green: 0.604, blue: 0.471)
}

/// Warm off-white paper with a 36 pt dot grid and a faint edge vignette.
struct NotebookPaper: View {
    var body: some View {
        ZStack {
            NotebookPalette.paper
            Canvas { gc, size in
                let spacing: CGFloat = 36
                let r: CGFloat = 1.1
                let ox = (size.width.truncatingRemainder(dividingBy: spacing)) / 2
                var path = Path()
                var y = spacing / 2
                while y < size.height {
                    var x = ox
                    while x < size.width {
                        path.addEllipse(in: CGRect(x: x - r, y: y - r, width: 2 * r, height: 2 * r))
                        x += spacing
                    }
                    y += spacing
                }
                gc.fill(path, with: .color(NotebookPalette.dots))
            }
            RadialGradient(colors: [.clear, Color(red: 0.45, green: 0.38, blue: 0.26).opacity(0.07)],
                           center: .center, startRadius: 380, endRadius: 1100)
                .allowsHitTesting(false)
        }
        .drawingGroup()
    }
}

/// Multi-line inspector behind the footer's LaTeX summary.
private struct NotebookInspector: View {
    @ObservedObject var tutor: TutorCoordinator
    let ladder: TutorEscalationController
    var recognition: NotebookRecognition?

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                section("Recognised lines (live, greedy)") {
                    if let recognition, !recognition.lines.isEmpty {
                        ForEach(Array(recognition.lines.enumerated()), id: \.offset) { i, line in
                            HStack(alignment: .firstTextBaseline) {
                                Text("\(i + 1)").foregroundStyle(NotebookPalette.tertiaryInk)
                                Text(line.latex).textSelection(.enabled)
                                Spacer()
                                Text("\(Int(line.confidence * 100))% · \(NotebookDemoView.formatMs(line.ms))")
                                    .foregroundStyle(NotebookPalette.secondaryInk)
                            }
                            .font(.system(size: 12, design: .monospaced))
                        }
                    } else {
                        placeholder("Nothing recognised yet")
                    }
                }
                section("Tutor") {
                    if !tutor.lineLatex.isEmpty {
                        ForEach(Array(tutor.lineLatex.enumerated()), id: \.offset) { i, latex in
                            Text("\(i + 1)  \(latex)").font(.system(size: 12, design: .monospaced)).textSelection(.enabled)
                        }
                    }
                    if let v = tutor.verdict {
                        row("Verdict", "\(v.status.rawValue) · line \(v.errorLine) · \(v.errorRegion.rawValue)")
                        if !v.hintMath.isEmpty { row("Hint math", v.hintMath) }
                        if !v.hintWords.isEmpty { row("Hint words", v.hintWords) }
                        if !v.explanation.isEmpty { MathText(text: v.explanation) }
                    } else {
                        placeholder("No check yet")
                    }
                    if let source = tutor.verdictSource { row("Tier", source) }
                    if let model = tutor.modelUsed { row("Model", model) }
                    if let reason = tutor.casReason { row("CAS", reason) }
                    if !tutor.timingsMs.isEmpty {
                        row("Timings", tutor.timingsMs.map { "\($0.0) \(NotebookDemoView.formatMs($0.1))" }.joined(separator: " · "))
                    }
                    ForEach(tutor.notes, id: \.self) { note in
                        Text(note).font(.caption).foregroundStyle(NotebookPalette.secondaryInk)
                    }
                }
                section("Hint ladder") {
                    row("Rung", ladder.level.map { "\($0.rawValue)/3 · \($0.title)" } ?? "No slip on the page")
                    if ladder.level != nil {
                        row("Pips", String(repeating: "● ", count: ladder.machine.filledPips)
                            + String(repeating: "○ ", count: 3 - ladder.machine.filledPips))
                        if let r = ladder.hitRect {
                            row("Tap target", String(format: "%.0f, %.0f · %.0f × %.0f pt", r.minX, r.minY, r.width, r.height))
                        }
                        row("Visual", "\(ladder.machine.spatialMarks.count) marks")
                        let hint = tutor.canvasInk.playback.strokes.filter { $0.role == .hintMath || $0.role == .hintWords }
                        row("Nudge ink", "\(hint.count) strokes" + ((ladder.level ?? .underline) < .nudge ? " (pre-warmed, hidden)" : ""))
                    }
                }
            }
            .padding(18)
        }
        .background(NotebookPalette.paper)
    }

    private func section<Content: View>(_ title: String, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title.uppercased())
                .font(.caption2.weight(.semibold))
                .foregroundStyle(NotebookPalette.tertiaryInk)
            content()
        }
    }

    private func row(_ label: String, _ value: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text(label)
                .font(.caption.weight(.medium))
                .foregroundStyle(NotebookPalette.secondaryInk)
                .frame(width: 78, alignment: .leading)
            Text(value)
                .font(.system(size: 12, design: .monospaced))
                .foregroundStyle(NotebookPalette.ink)
                .textSelection(.enabled)
        }
    }

    private func placeholder(_ text: String) -> some View {
        Text(text).font(.caption).foregroundStyle(NotebookPalette.tertiaryInk)
    }
}
