import CoreTransferable
import InkTeXCAS
import SwiftUI
import UIKit
import UniformTypeIdentifiers

/// Full Page mode: the canvas with its overlay, page tools and export. The top bar belongs to `ContentView`.
struct PageWorkspaceView: View {
    @ObservedObject var session: PageSession
    @ObservedObject var canvas: PencilCanvasController
    var pencilOnly: Bool
    /// The page is on screen.
    var isActive = true
    /// Runs before the page is cleared.
    var onClear: () -> Void = {}
    var onOpenModels: () -> Void = {}

    @Environment(\.colorScheme) private var colorScheme
    /// Chips grow with the text size of the system, as far as the page has room for them.
    @ScaledMetric(relativeTo: .callout) private var chipFontSize: CGFloat = 16
    @AppStorage("inktex.page.showsOutlines") private var showsOutlines = true
    @AppStorage("inktex.page.showsReadings") private var showsReadings = true
    @AppStorage("inktex.page.showsMistakes") private var showsMistakes = true
    @State private var paper = CGSize.zero
    @State private var chipSizes: [UInt64: CGSize] = [:]
    @State private var chipFrames: [UInt64: CGRect] = [:]
    /// A copy, so the sheet survives when the equation changes underneath it.
    @State private var inspected: PageObject?
    @State private var copied: PageExport.Format?
    @State private var confirmsClear = false

    var body: some View {
        VStack(spacing: 10) {
            page
                // On top of the page, so that a notice never moves the paper under the Pencil.
                .overlay(alignment: .bottom) {
                    if let notice { NoticeBar(notice: notice, onOpenModels: onOpenModels).padding(12) }
                }
            toolbar
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .background(Color(uiColor: .systemGroupedBackground))
        .equationInspector($inspected, session: session) { review.marks[$0] }
        // Clearing the canvas and playing a demo change the drawing without a pen.
        .onChange(of: canvas.strokeCount) { session.strokesChanged(canvas.extractRawStrokes()) }
        .onChange(of: session.content) { placeChips() }
        .onChange(of: session.freshInk) { _, ink in if ChipLayout.covers(chipFrames, ink) { placeChips() } }
        .sensoryFeedback(trigger: review.mistakes) { old, new in new > old ? .warning : nil }
        .onChange(of: paper) { placeChips() }
        .onChange(of: chipSizes) { placeChips() }
        .alert("Clear the whole page?", isPresented: $confirmsClear) {
            Button("Clear page", role: .destructive) {
                onClear()
                canvas.clear()
                session.strokesChanged([])
            }
            Button("Cancel", role: .cancel) {}
        }
    }

    // MARK: Page

    private var page: some View {
        FittedPaper(canvas: canvas, size: $paper) { layers }
            .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
            .overlay {
                RoundedRectangle(cornerRadius: 18, style: .continuous).strokeBorder(.secondary.opacity(0.22), lineWidth: 1)
            }
    }

    private var layers: some View {
        Group {
            PageBackground()
            PageOverlay(content: session.content, review: review, showsOutlines: showsOutlines).equatable()
            ForEach(review.ghosts) { GhostCurve(ghost: $0) }
            PencilCanvasView(
                controller: canvas, pencilOnly: pencilOnly, isDark: colorScheme == .dark,
                onDrawingChanged: session.strokesChanged)
            // Its web view takes memory, which the other page may need.
            if showsReadings && isActive {
                ChipBoard(chips: chips, frames: chipFrames, isDark: colorScheme == .dark, textScale: min(chipFontSize / 16, 1.5)) { chipSizes = $0 }
                    .allowsHitTesting(false)
            }
            ChipTapCatcher(canvas: canvas, targets: targets, onTap: inspect)
                .allowsHitTesting(false)
            chipLabels
            if canvas.strokeCount == 0 { emptyHint }
        }
    }

    private var emptyHint: some View {
        VStack(spacing: 8) {
            Image(systemName: "doc.text.image").font(.system(size: 38)).foregroundStyle(.tertiary)
            Text("Write some working or sketch a graph").font(.headline).foregroundStyle(.secondary)
            Text("Each step and each graph label is checked when you pause").font(.caption).foregroundStyle(.tertiary)
        }
        .allowsHitTesting(false)
    }

    private var review: PageReview { showsMistakes ? session.review : PageReview() }

    private var chips: [EquationChip] {
        let marks = review.marks
        let isReading = session.isWorking && session.hasRecognizer
        var seen = Set<UInt64>()
        return session.content.equations.filter { seen.insert($0.id).inserted }
            .compactMap { EquationChip($0, isReading: isReading, mark: marks[$0.id]) }
    }

    /// Chips can be tapped, and marked lines themselves if there are no chips or if a finger does not write there.
    private var targets: [(id: UInt64, frame: CGRect)] {
        let chips = showsReadings ? chipFrames.map { (id: $0.key, frame: $0.value) } : []
        guard pencilOnly || !showsReadings else { return chips }
        let marks = review.marks
        return chips + session.content.equations.filter { marks[$0.id] != nil }.map { (id: $0.id, frame: $0.outline) }
    }

    /// VoiceOver cannot look into the web view, so each chip gets an invisible stand-in. Without chips, each marked line does.
    private var chipLabels: some View {
        let outlines = showsReadings ? [:] : Dictionary(
            session.content.equations.filter { review.marks[$0.id] != nil }.map { ($0.id, $0.outline) }, uniquingKeysWith: { a, _ in a })
        return ForEach(chips) { chip in
            if let frame = showsReadings ? chipFrames[chip.id] : outlines[chip.id] {
                Color.clear
                    .frame(width: frame.width, height: frame.height)
                    .accessibilityElement()
                    .accessibilityLabel("Equation")
                    .accessibilityValue(chip.spoken)
                    .accessibilityAddTraits(.isButton)
                    .accessibilityAction { inspect(chip.id) }
                    .position(x: frame.midX, y: frame.midY)
            }
        }
        .allowsHitTesting(false)
    }

    private func inspect(_ id: UInt64) { inspected = session.content.objects.first { $0.id == id } }

    private func placeChips() {
        let objects = session.content.objects
        let items = PageExport.readingOrder(objects).map { objects[$0] }.compactMap { object in
            chipSizes[object.id].map { ChipLayout.Item(id: object.id, equation: object.bounds, size: $0) }
        }
        chipFrames = ChipLayout.place(items, around: objects, and: session.freshInk, in: paper)
    }

    // MARK: Tools

    /// The widest version that fits.
    private var toolbar: some View {
        ViewThatFits(in: .horizontal) {
            tools(legendNames: true)
            tools(legendNames: false)
            tools(legendNames: nil)
            tools(legendNames: nil, isCompact: true)
        }
        .toggleStyle(.button)
        .buttonStyle(.bordered)
        .labelStyle(.iconOnly)
        .frame(minHeight: 36)
    }

    /// - Parameter legendNames: `nil` leaves the legend out.
    private func tools(legendNames: Bool?, isCompact: Bool = false) -> some View {
        HStack(spacing: isCompact ? 4 : 10) {
            Toggle("Outlines", systemImage: "square.dashed", isOn: $showsOutlines)
            Toggle("Readings", systemImage: "function", isOn: $showsReadings)
            Toggle("Check my work", systemImage: "checkmark.seal", isOn: $showsMistakes)
            verdict(isCompact: isCompact)
            if showsOutlines, let legendNames { legend(showsNames: legendNames) }
            Spacer(minLength: 0)
            if session.isWorking { ProgressView().controlSize(.small) }
            Button("Undo", systemImage: "arrow.uturn.backward", action: canvas.undo).disabled(!canvas.canUndo)
            Button("Redo", systemImage: "arrow.uturn.forward", action: canvas.redo).disabled(!canvas.canRedo)
            Button("Clear page", systemImage: "trash", role: .destructive) { confirmsClear = true }
                .disabled(canvas.strokeCount == 0)
            exportMenu(isCompact: isCompact)
        }
        .controlSize(isCompact ? .small : .regular)
    }

    /// The result for the whole page. Nothing is praised before every line is read and checked.
    @ViewBuilder private func verdict(isCompact: Bool) -> some View {
        if let verdict = PageVerdict(review) {
            let label = Label(verdict.title, systemImage: verdict.icon)
            Group {
                if isCompact { label.labelStyle(.iconOnly) } else { label.labelStyle(.titleAndIcon) }
            }
            .font(.subheadline.weight(.semibold))
            .foregroundStyle(verdict.color)
            .fixedSize()
        }
    }

    private func legend(showsNames: Bool) -> some View {
        let counts = Dictionary(grouping: session.content.objects, by: \.kind).mapValues(\.count)
        let kinds = PageObjectKind.allCases.filter { counts[$0] != nil }
        return HStack(spacing: 12) {
            ForEach(kinds, id: \.self) { kind in
                HStack(spacing: 4) {
                    Circle().fill(kind.color).frame(width: 8, height: 8)
                    if showsNames { Text(kind.title) }
                    Text("\(counts[kind] ?? 0)").monospacedDigit()
                }
                .accessibilityElement()
                .accessibilityLabel("\(kind.title): \(counts[kind] ?? 0)")
            }
        }
        .font(.caption)
        .foregroundStyle(.secondary)
        .fixedSize()
    }

    private func exportMenu(isCompact: Bool) -> some View {
        Menu {
            ForEach(PageExport.Format.allCases, id: \.self) { format in
                Section(format.title) {
                    Button("Copy \(format.title)", systemImage: "doc.on.doc") { copy(format) }
                    ShareLink(item: PageFile(content: session.content, format: format),
                              preview: SharePreview("Page.\(format.fileExtension)")) {
                        Label("Share as .\(format.fileExtension)", systemImage: "square.and.arrow.up")
                    }
                }
            }
        } label: {
            let label = Label(copied.map { "\($0.title) copied" } ?? "Export",
                              systemImage: copied == nil ? "square.and.arrow.up" : "checkmark")
            if isCompact { label.labelStyle(.iconOnly) } else { label.labelStyle(.titleAndIcon) }
        }
        .buttonStyle(.borderedProminent)
        .disabled(session.content.objects.isEmpty)
    }

    private func copy(_ format: PageExport.Format) {
        UIPasteboard.general.string = PageExport.text(session.content, as: format)
        copied = format
        Task {
            try? await Task.sleep(for: .seconds(1.6))
            copied = nil
        }
    }

    // MARK: Notices

    private var notice: Notice? {
        switch session.status {
        case .loading:
            return nil
        case .missingModel:
            return Notice(icon: "tray.and.arrow.down", title: "No page model installed",
                          text: "Full page mode needs the page coordinator.", offersModels: true)
        case .failed(let message):
            return Notice(icon: "exclamationmark.triangle", title: "The page coordinator did not load",
                          text: message, offersModels: true)
        case .ready:
            if let problem = session.problem {
                return Notice(icon: "exclamationmark.triangle", title: "This page could not be analysed", text: problem)
            }
            if !session.hasRecognizer, !session.content.equations.isEmpty {
                return Notice(icon: "function", title: "No equation model loaded",
                              text: "Equations are found but not read.", offersModels: true)
            }
            return nil
        }
    }
}

private struct Notice {
    let icon: String
    let title: String
    let text: String
    var offersModels = false
}

private struct NoticeBar: View {
    let notice: Notice
    let onOpenModels: () -> Void

    var body: some View {
        HStack(spacing: 12) {
            HStack(spacing: 12) {
                Image(systemName: notice.icon).font(.title3).foregroundStyle(.secondary)
                VStack(alignment: .leading, spacing: 2) {
                    Text(notice.title).font(.subheadline.weight(.semibold))
                    Text(notice.text).font(.caption).foregroundStyle(.secondary)
                }
            }
            .accessibilityElement(children: .combine)
            Spacer(minLength: 0)
            if notice.offersModels {
                Button("Open models", action: onOpenModels).buttonStyle(.borderedProminent).controlSize(.small)
            }
        }
        .padding(12)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
    }
}

/// The exported page as a file for the share sheet.
private struct PageFile: Transferable {
    let content: PageContent
    let format: PageExport.Format

    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(exportedContentType: .plainText) { file in
            let url = FileManager.default.temporaryDirectory.appendingPathComponent("Page.\(file.format.fileExtension)")
            let text = file.format == .latex
                ? PageExport.latexDocument(file.content) : PageExport.text(file.content, as: .markdown)
            try text.write(to: url, atomically: true, encoding: .utf8)
            return SentTransferredFile(url)
        }
    }
}
