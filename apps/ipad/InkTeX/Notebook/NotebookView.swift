import InkTeXCAS
import PencilKit
import SwiftUI
import UIKit

/// Paper that checks itself. The page model finds the equations, boxes and arrows, the equation model reads each one, and
/// the checker marks the working shortly after the pen rests. A tap on a mark asks for help, a little more each time.
struct NotebookView: View {
    @ObservedObject private var desk: ModelDesk
    @ObservedObject private var engine: InkTeXEngine
    @ObservedObject private var session: PageSession
    @ObservedObject private var tutor: TutorCoordinator
    @ObservedObject private var inkforge: InkForgeEngine
    @Binding private var page: AppPage
    private let isActive: Bool

    @StateObject private var canvas = PencilCanvasController()
    @StateObject private var player = DemoPlayer()
    @State private var ladder = TutorEscalationController()

    @AppStorage(TutorPreferences.handwrittenKey) private var isHandwritten = false
    @AppStorage(TutorPreferences.playbackModeKey) private var playbackMode = TutorPreferences.playbackModeDefault
    @AppStorage("notebook.showsReadings") private var showsReadings = true
    @AppStorage("notebook.showsStructure") private var showsStructure = true
    @AppStorage("notebook.hidesPageModelOffer") private var hidesPageModelOffer = false
    @State private var fingerDraws = NotebookView.fingerDrawsByDefault
    @State private var tool = NotebookTool.pen

    @State private var paper = CGSize.zero
    @State private var signs: [NotebookSign] = []
    @State private var slips: [UInt64: NotebookSlip] = [:]
    @State private var asked: Asked?
    /// Check was tapped, and the ink is still the same.
    @State private var isChecked = false
    /// What Check says about lines without a mark.
    @State private var remarks: [UInt64: String] = [:]
    @State private var chipSizes: [UInt64: CGSize] = [:]
    @State private var chipFrames: [UInt64: CGRect] = [:]
    @State private var inspected: PageObject?

    @State private var width = BarWidth.medium
    @State private var isPerfOpen = false
    @State private var sheet: Sheet?
    @State private var chosenDemo: InkDemo?
    @State private var asksToReplaceInk = false
    @State private var asksToClear = false
    @State private var offersImport = false

    /// The line whose mark was tapped, and how often. For a slip the hint ladder counts.
    private struct Asked: Equatable {
        let line: UInt64
        let mark: CheckMark
        var taps = 0
    }

    private enum Sheet: String, Identifiable {
        case examples, tutor
        var id: String { rawValue }
    }

    init(desk: ModelDesk, tutor: TutorCoordinator, page: Binding<AppPage>, isActive: Bool) {
        self.desk = desk
        engine = desk.engine
        session = desk.notebook
        self.tutor = tutor
        inkforge = tutor.inkforge
        _page = page
        self.isActive = isActive
    }

    /// Fingers tap and Apple Pencil writes. Fingers draw too when there is no pencil (Simulator, or a device without
    /// "Only Draw with Apple Pencil").
    private static var fingerDrawsByDefault: Bool {
        #if targetEnvironment(simulator)
        true
        #else
        !UIPencilInteraction.prefersPencilOnlyDrawing
        #endif
    }

    var body: some View {
        NavigationStack {
            Group {
                if desk.showsWelcome { WelcomeView(desk: desk) } else { workspace }
            }
            // VoiceOver looks into a navigation stack even if that is hidden.
            .accessibilityHidden(!isActive)
            .background(NotebookPalette.footer.ignoresSafeArea())
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { toolbar }
            .toolbarBackground(NotebookPalette.footer, for: .navigationBar)
            .toolbarBackground(.visible, for: .navigationBar)
            .onGeometryChange(for: BarWidth.self) { BarWidth($0.size.width) } action: { width = $0 }
        }
        .environment(\.colorScheme, .light)
        .sheet(item: $sheet, onDismiss: startChosenDemo) { sheet in
            switch sheet {
            case .examples: ShowcaseSheet { chosenDemo = $0 }.pageSizedSheet()
            case .tutor: TutorSettingsSheet(tutor: tutor)
            }
        }
        .equationInspector($inspected, session: session, mark: detail)
        .modifier(PencilSqueezeEscalation(enabled: isActive, action: hintByButton))
        .modifier(HandwritingImport(inkforge: inkforge, isHandwritten: $isHandwritten, isOffered: $offersImport))
        .alert("Replace your ink?", isPresented: $asksToReplaceInk, presenting: chosenDemo) { demo in
            Button("Replace", role: .destructive) { play(demo) }
            Button("Cancel", role: .cancel) { chosenDemo = nil }
        } message: { demo in
            Text("\u{201C}\(demo.title)\u{201D} clears what you wrote in the Notebook.")
        }
        .alert("Clear the whole page?", isPresented: $asksToClear) {
            Button("Clear page", role: .destructive, action: clear)
            Button("Cancel", role: .cancel) {}
        }
        .onAppear(perform: connect)
        .onChange(of: tool) { applyTool() }
        .onChange(of: isActive) { _, isActive in
            closeHint(animated: false)
            if !isActive, player.state == .playing { player.togglePause() }
        }
        .onChange(of: isHandwritten) { closeHint() }
        // Clearing the canvas and playing an example change the drawing without a pen.
        .onChange(of: canvas.strokeCount) { inkChanged(canvas.extractRawStrokes()) }
        .onChange(of: session.review) { showReview() }
        .onChange(of: session.content) { showReview() }
        .onChange(of: paper) { _, paper in
            ladder.canvas = CGRect(origin: .zero, size: paper)
            closeHint(animated: false)
            showReview()
        }
        .onChange(of: chipSizes) { placeChips() }
        .onChange(of: session.freshInk) { _, ink in if ChipLayout.covers(chipFrames, ink) { placeChips() } }
        .onChange(of: ladder.level) { placeChips() }
        .task(id: Remarks(isWanted: isChecked && session.isSettled, lines: session.review.unjudged)) { await findRemarks() }
        .sensoryFeedback(trigger: session.review.mistakes) { old, new in new > old && isActive ? .warning : nil }
    }

    // MARK: - Bars

    private var toolbar: some ToolbarContent {
        AppToolbar(
            page: $page, desk: desk, perf: desk.perf(session), showsPerf: engine.showLiveRamInBar && !desk.showsWelcome,
            isPerfOpen: $isPerfOpen, width: width
        ) {
            if width == .wide {
                VStack(spacing: 1) {
                    Text("Notebook").font(.system(.headline, design: .serif)).foregroundStyle(NotebookPalette.ink)
                    Text(Date.now.formatted(.dateTime.weekday(.wide).day().month(.wide)))
                        .font(.caption2).foregroundStyle(NotebookPalette.secondaryInk)
                }
                .accessibilityElement(children: .combine)
            }
        } actions: {
            if !desk.showsWelcome {
                if width == .wide { examplesButton }
                // As a label it would be reduced to its icon here.
                Button(action: check) { Text("Check").fontWeight(.semibold).padding(.horizontal, 4) }
                    .buttonStyle(.borderedProminent)
                    .tint(NotebookPalette.terracotta)
                    .disabled(canvas.strokeCount == 0)
            }
            optionsMenu
        }
    }

    private var examplesButton: some View {
        Button("Examples", systemImage: "play.rectangle") { sheet = .examples }
    }

    private var optionsMenu: some View {
        Menu {
            if width != .wide { examplesButton }
            Section {
                Toggle(isOn: Binding(
                    get: { isHandwritten && inkforge.isInstalled },
                    set: { isOn in
                        guard inkforge.isInstalled || !isOn else { return offersImport = true }
                        isHandwritten = isOn
                        inkforge.prepare(isWanted: isOn)
                    })
                ) {
                    Text("Handwritten explanations")
                    if !inkforge.isInstalled { Text("InkForge is not installed") }
                    Image(systemName: "scribble.variable")
                }
                Toggle("Show readings", systemImage: "function", isOn: $showsReadings)
                Toggle("Show boxes and arrows", systemImage: "square.dashed", isOn: $showsStructure)
                Toggle("Draw with finger", systemImage: "hand.draw", isOn: $fingerDraws)
            }
            Button("Tutor settings", systemImage: "graduationcap") { sheet = .tutor }
        } label: {
            Label("Options", systemImage: "ellipsis.circle")
        }
    }

    private var bottomBar: some View {
        HStack(spacing: 12) {
            HStack(spacing: 2) {
                ForEach(NotebookTool.allCases, id: \.self, content: toolButton)
            }
            .padding(3)
            .background(NotebookPalette.chip, in: Capsule())

            status
            Spacer(minLength: 0)
            HintLevelPill(controller: ladder, action: hintByButton)
            if session.isWorking && canvas.strokeCount > 0 { ProgressView().controlSize(.small) }
            HStack(spacing: 4) {
                barButton("Undo", "arrow.uturn.backward", isOn: canvas.canUndo, action: canvas.undo)
                barButton("Redo", "arrow.uturn.forward", isOn: canvas.canRedo, action: canvas.redo)
                barButton("Clear page", "trash", isOn: canvas.strokeCount > 0) { asksToClear = true }
            }
        }
        .padding(.horizontal, 16)
        .frame(height: 50)
        .background(NotebookPalette.footer)
        .overlay(alignment: .top) { Rectangle().fill(NotebookPalette.hairline).frame(height: 0.5) }
    }

    private func toolButton(_ item: NotebookTool) -> some View {
        Button { tool = item } label: {
            Image(systemName: item.icon)
                .font(.system(size: 15, weight: .medium))
                .frame(width: 38, height: 30)
                .foregroundStyle(tool == item ? NotebookPalette.terracotta : NotebookPalette.secondaryInk)
                .background {
                    if tool == item { Capsule().fill(.white).shadow(color: .black.opacity(0.08), radius: 1.5, y: 1) }
                }
                .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(item.title)
        .accessibilityAddTraits(tool == item ? .isSelected : [])
    }

    private func barButton(_ title: String, _ icon: String, isOn: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: icon)
                .font(.system(size: 16, weight: .medium))
                .frame(width: 38, height: 34)
                .foregroundStyle(isOn ? NotebookPalette.ink : NotebookPalette.tertiaryInk)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(!isOn)
        .accessibilityLabel(title)
    }

    /// The result for the whole page, or the answer to a tap on Check.
    @ViewBuilder private var status: some View {
        if let problem = session.problem {
            Label(problem, systemImage: "exclamationmark.triangle").font(.footnote).foregroundStyle(NotebookPalette.terracotta).lineLimit(2)
        } else if canvas.strokeCount > 0 {
            let verdict = PageVerdict(session.review)
            HStack(spacing: 7) {
                if let verdict { Image(systemName: verdict.icon).foregroundStyle(verdict.inkColor) }
                if isChecked {
                    Text(report).font(.system(.footnote, design: .serif)).foregroundStyle(NotebookPalette.ink).lineLimit(2).minimumScaleFactor(0.85)
                } else if let verdict {
                    Text(verdict.title).font(.footnote.weight(.semibold)).foregroundStyle(verdict.inkColor).lineLimit(1)
                }
            }
            .accessibilityElement(children: .combine)
        }
    }

    private var report: String {
        if engine.status != .ready { return "There is no model to read your work with yet." }
        return session.isSettled ? NotebookHint.report(session.review) : "Reading and checking\u{2026}"
    }

    /// Offers what is missing, between the bars so that it never covers ink.
    @ViewBuilder private var offer: some View {
        if engine.status == .missingModel {
            OfferBar(icon: "tray.and.arrow.down", text: "Without a model nothing is read or checked.") {
                Button("Get a model") { desk.showsManager = true }
            }
        } else if case .failed(let message) = session.status {
            OfferBar(icon: "exclamationmark.triangle", text: "The page model did not load. \(message)") {
                Button("Open models") { desk.showsManager = true }
            }
        } else if !desk.hasCoordinator, !hidesPageModelOffer {
            PageModelOffer(store: desk.store) { hidesPageModelOffer = true }
        }
    }

    // MARK: - Page

    private var workspace: some View {
        VStack(spacing: 0) {
            if isPerfOpen && engine.showLiveRamInBar {
                PerfDrawer(snapshot: desk.perf(session), meter: desk.meter).padding(.horizontal, 16).padding(.vertical, 10)
            }
            offer
            FittedPaper(canvas: canvas, size: $paper) { layers }.clipped()
            if player.state != .idle {
                PlaybackBar(player: player, onReplay: choose).padding(.horizontal, 16).padding(.vertical, 6)
            }
            bottomBar
        }
    }

    private var layers: some View {
        Group {
            NotebookPaper()
            NotebookMarks(
                content: session.content, review: session.review, signs: signs, slips: slips, opened: asked?.line, paper: paper,
                showsStructure: showsStructure)
            ForEach(session.review.ghosts) { GhostCurve(ghost: $0) }
            PencilCanvasView(
                controller: canvas, pencilOnly: !fingerDraws, isDark: false,
                onDrawingChanged: inkChanged, onBeginStroke: penDown)
            // Its web view takes memory, which the other page may need.
            if isActive {
                ChipBoard(chips: chips, frames: chipFrames, isDark: false, look: .paper) { chipSizes = $0 }
                    .allowsHitTesting(false)
            }
            EscalationInkOverlay(ink: tutor.canvasInk, controller: ladder, isActive: isActive)
            ChipTapCatcher(canvas: canvas, targets: targets, onTap: tapped)
                .allowsHitTesting(false)
            labels
            if canvas.strokeCount == 0 && player.state == .idle { emptyHint }
        }
    }

    private var emptyHint: some View {
        VStack(spacing: 8) {
            Text("Write some maths with Apple Pencil")
                .font(.system(.title2, design: .serif)).foregroundStyle(NotebookPalette.secondaryInk)
            Text("Right steps get a tick when you pause, and slips a quiet underline.\nTap a mark when you want a hint.")
                .font(.callout).foregroundStyle(NotebookPalette.secondaryInk.opacity(0.85))
            Button("Watch an example", systemImage: "play.circle", action: playExample)
                .buttonStyle(.bordered).tint(NotebookPalette.terracotta).padding(.top, 10)
        }
        .multilineTextAlignment(.center)
        .padding(40)
    }

    // MARK: - Readings and cards

    private var equations: [PageObject] {
        var seen = Set<UInt64>()
        return session.content.equations.filter { seen.insert($0.id).inserted }
    }

    /// The readings, and cards beside them. A card has the inverted id of its line.
    private var chips: [EquationChip] {
        let marks = session.review.marks
        var chips: [EquationChip] = []
        for equation in equations {
            let mark = marks[equation.id].flatMap { $0.level == .correct ? $0 : nil }
            if showsReadings {
                guard var chip = EquationChip(equation, isReading: false, mark: mark) else { continue }
                // The rest is only told when someone asks.
                chip.note = remarks[equation.id] ?? (mark?.follows == nil ? "" : "Right, but it carries on the slip above.")
                chips.append(chip)
            } else if let remark = remarks[equation.id], asked?.line != equation.id {
                chips.append(EquationChip(card: ~equation.id, note: (equation.latex.map { "Read as $\($0)$. " } ?? "") + remark))
            }
        }
        if let asked, let hint { chips.append(EquationChip(card: ~asked.line, note: hint)) }
        return chips
    }

    private func placeChips() {
        let objects = session.content.objects
        let bounds = Dictionary(objects.map { ($0.id, $0.bounds) }, uniquingKeysWith: { a, _ in a })
        let order = PageExport.readingOrder(objects).map { objects[$0].id }
        // Cards come last: the readings stay where they are.
        let items = (order + order.map(~)).compactMap { id in
            (bounds[id] ?? bounds[~id]).flatMap { line in
                chipSizes[id].map { ChipLayout.Item(id: id, equation: line, size: $0, isBeside: bounds[id] != nil) }
            }
        }
        var marks = session.freshInk + signs.map(\.frame) + slips.values.map { $0.frame.insetBy(dx: 0, dy: -3) }
        marks += slips.values.map { TutorEscalationTarget.pipRect(underline: $0.frame, canvas: CGRect(origin: .zero, size: paper)) }
        for stroke in ladder.machine.spatialMarks {
            marks += zip(stroke.points, stroke.points.dropFirst()).map { CGRect(x: $0.x, y: $0.y, width: 0, height: 0).union(CGRect(x: $1.x, y: $1.y, width: 0, height: 0)) }
        }
        if let note = tutor.canvasInk.hintNote { marks.append(TutorEscalationController.rect(note)) }
        chipFrames = ChipLayout.place(items, around: objects, and: marks, in: paper)
    }

    /// Signs, underlines and cards ask for a hint, readings and equations for how they were read.
    private var targets: [(id: UInt64, frame: CGRect)] {
        let canvas = CGRect(origin: .zero, size: paper)
        var targets = slips.map { (id: ~$0.key, frame: TutorEscalationTarget.hitRect(underline: $0.value.frame, canvas: canvas)) }
        targets += signs.map { (id: ~$0.id, frame: $0.frame.insetBy(dx: -12, dy: -12)) }
        targets += chipFrames.map { (id: $0.key, frame: $0.value) }
        // Where a finger writes, a tap on an equation may be a dot.
        if !fingerDraws || !showsReadings { targets += equations.map { (id: $0.id, frame: $0.outline) } }
        return targets
    }

    /// VoiceOver sees neither the web view nor the drawn marks, so each gets an invisible stand-in.
    private var labels: some View {
        let marks = session.review.marks
        return ZStack {
            ForEach(chips) { chip in
                if let frame = chipFrames[chip.id] {
                    standIn(chip.state == .card ? "Hint" : "Equation", chip.spoken, frame) { tapped(chip.id) }
                }
            }
            ForEach(equations.filter { marks[$0.id].map { $0.level != .correct } ?? false }) { equation in
                let level = marks[equation.id]?.level
                standIn(level == .wrong ? "Slip" : level == .incomplete ? "Not finished" : "Maybe misread", "Shows a hint", equation.bounds) {
                    tapped(~equation.id)
                }
            }
        }
        .allowsHitTesting(false)
    }

    private func standIn(_ label: String, _ value: String, _ frame: CGRect, action: @escaping () -> Void) -> some View {
        Color.clear
            .frame(width: frame.width, height: frame.height)
            .accessibilityElement()
            .accessibilityLabel(label)
            .accessibilityValue(value)
            .accessibilityAddTraits(.isButton)
            .accessibilityAction(.default, action)
            .position(x: frame.midX, y: frame.midY)
    }

    // MARK: - Hints

    private func tapped(_ target: UInt64) {
        if let equation = equations.first(where: { $0.id == target }) {
            inspected = equation
        } else {
            askForHint(~target)
        }
    }

    /// Each call tells a little more about the line.
    private func askForHint(_ line: UInt64) {
        guard let equation = equations.first(where: { $0.id == line }) else { return }
        guard let mark = session.review.marks[line], mark.level != .correct else { return inspected = equation }
        if asked?.line != line {
            closeHint()
            asked = Asked(line: line, mark: mark)
            if let slip = slips[line] {
                tutor.present(slip.verdict, slip.opening, isHandwritten: isHandwritten && inkforge.isInstalled)
                ladder.sync(tutor.canvasInk.playback, pace: playbackMode == .streamHuman ? .human : .fast)
            }
        }
        if mark.level == .wrong {
            EscalationHaptics.play(ladder.escalate(tutor.canvasInk.playback, focus: tutor.canvasInk.hintFocus))
        } else if mark.level == .misread, asked?.taps == 1 {
            // The sheet can take over the other reading.
            inspected = equation
        } else {
            asked?.taps += 1
            EscalationHaptics.play(.advanced(.underline))
        }
        placeChips()
    }

    /// A squeeze of the Pencil or a tap on the pill: goes on with the open hint, or starts with the first slip.
    private func hintByButton() {
        let slip = session.review.columns.joined().first { slips[$0] != nil } ?? slips.keys.min()
        if let line = asked?.line ?? slip { askForHint(line) }
    }

    private func closeHint(animated: Bool = true) {
        guard asked != nil else { return }
        ladder.sync(tutor.canvasInk.playback, pace: ladder.machine.pace)
        ladder.reset(animated: animated)
        tutor.dismiss()
        asked = nil
        placeChips()
    }

    /// What the open card says.
    private var hint: String? {
        guard let asked else { return nil }
        guard asked.mark.level == .wrong else { return asked.taps > 0 ? NotebookHint.text(asked.mark, tap: asked.taps) : nil }
        guard let slip = slips[asked.line], let level = ladder.level else { return nil }
        switch level {
        case .underline, .spatial: return nil
        case .nudge:
            // The handwriting model may fail to write it.
            let ink = tutor.canvasInk.playback.strokes
            let isWritten = tutor.phase == .writing || ink.contains { $0.role == .hintMath || $0.role == .hintWords }
            return isWritten ? nil : NotebookHint.question(asked.mark.kind, about: slip.verdict.hintMath)
        case .explain: return slip.verdict.note(withCorrection: true) ?? NotebookHint.question(asked.mark.kind)
        }
    }

    /// The sheet of an equation says no more about a mistake than the hints did.
    private func detail(_ line: UInt64) -> CheckMark? {
        guard let mark = session.review.marks[line] else { return nil }
        let isTold = asked?.line == line && (ladder.level == .explain || (asked?.taps ?? 0) > 2)
        switch mark.level {
        case .correct, .misread: return mark
        case .wrong: return isTold ? mark : CheckMark(level: .wrong, hint: "Tap the underline on the page for a hint.")
        case .incomplete: return isTold ? mark : CheckMark(level: .incomplete, hint: "Tap the dots on the page for a hint.")
        }
    }

    // MARK: - Check

    private func check() {
        closeHint()
        isChecked = true
        session.checkNow()
        UIImpactFeedbackGenerator(style: .light).impactOccurred()
    }

    private struct Remarks: Equatable {
        let isWanted: Bool
        let lines: Set<UInt64>
    }

    private func findRemarks() async {
        guard isChecked, session.isSettled else { return remarks = [:] }
        var found: [UInt64: String] = [:]
        for equation in equations where session.review.unjudged.contains(equation.id) {
            found[equation.id] = await session.remark(on: equation)
            guard !Task.isCancelled else { return }
        }
        remarks = found
    }

    private func showReview() {
        slips = NotebookSlip.all(
            session.content, session.review, paper: paper, vocabulary: Set(tutor.wordCache?.vocabulary ?? []), mode: playbackMode)
        signs = NotebookSign.all(session.content, session.review, paper: paper)
        if let asked, session.review.marks[asked.line] != asked.mark { closeHint() }
        placeChips()
    }

    // MARK: - Ink

    private func connect() {
        canvas.penColor = UIColor(NotebookPalette.ink)
        applyTool()
    }

    private func applyTool() {
        canvas.canvas().tool = tool == .pen
            ? PKInkingTool(.pen, color: canvas.penColor, width: PencilCanvasController.penWidth) : PKEraserTool(.vector)
    }

    private func penDown() {
        guard !canvas.isTapLikely else { return }
        closeHint()
        isChecked = false
    }

    private func inkChanged(_ strokes: [RawStroke]) {
        guard !session.shows(strokes) else { return }
        closeHint()
        isChecked = false
        session.strokesChanged(strokes)
    }

    private func clear() {
        closeHint()
        player.stop()
        canvas.clear()
        session.strokesChanged([])
    }

    // MARK: - Examples

    private func playExample() {
        guard let folder = DemoLibrary.bundledFolder, let demos = try? DemoLibrary.load(from: folder) else { return sheet = .examples }
        if let demo = demos.first(where: { $0.id == "notebook-exercises" }) { play(demo) } else { sheet = .examples }
    }

    private func choose(_ demo: InkDemo) {
        chosenDemo = demo
        startChosenDemo()
    }

    private func startChosenDemo() {
        guard let demo = chosenDemo else { return }
        if canvas.hasUserInk { asksToReplaceInk = true } else { play(demo) }
    }

    private func play(_ demo: InkDemo) {
        chosenDemo = nil
        clear()
        player.play(demo, on: canvas)
    }
}

enum NotebookTool: String, CaseIterable {
    case pen, eraser

    var title: String { self == .pen ? "Pen" : "Eraser" }
    var icon: String { self == .pen ? "pencil.tip" : "eraser" }
}

private extension PageVerdict {
    /// The colours of the marks on the paper.
    var inkColor: Color {
        switch tone {
        case .good: NotebookPalette.sage
        case .slip: NotebookPalette.terracotta
        case .open: NotebookPalette.amber
        case .unknown: NotebookPalette.secondaryInk
        }
    }
}

// MARK: - Offers

private struct OfferBar<Actions: View>: View {
    let icon: String
    let text: String
    @ViewBuilder let actions: Actions

    var body: some View {
        HStack(spacing: 12) {
            Image(systemName: icon).foregroundStyle(NotebookPalette.terracotta).accessibilityHidden(true)
            Text(text).font(.footnote).foregroundStyle(NotebookPalette.ink).lineLimit(3).frame(maxWidth: .infinity, alignment: .leading)
            actions.buttonStyle(.bordered).controlSize(.small).tint(NotebookPalette.terracotta)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 8)
        .background(NotebookPalette.chip)
    }
}

/// The Notebook works without the page model, only not as well.
private struct PageModelOffer: View {
    @ObservedObject var store: ModelStore
    let onHide: () -> Void

    private let model = ModelCatalog.coordinator
    private var size: String { ByteCountFormatStyle(style: .file).format(model.download?.bytes ?? 0) }

    var body: some View {
        switch store.state(of: model) {
        case .downloading(let fraction):
            OfferBar(icon: "arrow.down.circle", text: "Getting the page model") {
                ProgressView(value: fraction).frame(width: 140)
                Button("Stop") { store.cancelDownload(model) }
            }
        case .installing:
            OfferBar(icon: "shippingbox", text: "Installing the page model") { ProgressView().controlSize(.small) }
        case .notInstalled, .paused, .installed:
            OfferBar(
                icon: "rectangle.split.2x1",
                text: store.errors[model.id] ?? "Reading line by line. The page model also understands exercises side by side, boxes and arrows."
            ) {
                Button("Download, \(size)") { store.download(model) }
                Button("Not now", action: onHide)
            }
        }
    }
}

/// Handwritten explanations need InkForge, which has to be copied to the iPad by hand.
private struct HandwritingImport: ViewModifier {
    @ObservedObject var inkforge: InkForgeEngine
    @Binding var isHandwritten: Bool
    @Binding var isOffered: Bool
    @State private var isImporting = false
    @State private var error: String?

    func body(content: Content) -> some View {
        content
            .alert("InkForge is not installed", isPresented: $isOffered) {
                Button("Import\u{2026}") { isImporting = true }
                Button("Not now", role: .cancel) {}
            } message: {
                Text("InkForge writes explanations by hand on this iPad. Copy its folder, inkforge-ipad-bundle, to the iPad with AirDrop or Files, then import it. Until then explanations are typeset.")
            }
            .alert("InkForge was not imported", isPresented: Binding(get: { error != nil }, set: { if !$0 { error = nil } })) {
                Button("OK", role: .cancel) {}
            } message: {
                Text(error ?? "")
            }
            .fileImporter(isPresented: $isImporting, allowedContentTypes: [.folder]) { result in
                do {
                    try inkforge.importBundle(from: result.get())
                    isHandwritten = true
                } catch {
                    self.error = error.localizedDescription
                }
            }
    }
}
