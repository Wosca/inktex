import CoreTransferable
import SwiftUI
import UIKit
import UniformTypeIdentifiers

/// Full Page mode: the canvas with its overlay, page tools and export. The top bar belongs to `ContentView`.
struct PageWorkspaceView: View {
    @ObservedObject var session: PageSession
    @ObservedObject var canvas: PencilCanvasController
    var pencilOnly: Bool

    @Environment(\.colorScheme) private var colorScheme
    @AppStorage("inktex.page.showsOutlines") private var showsOutlines = true
    @AppStorage("inktex.page.showsReadings") private var showsReadings = true
    @State private var pageSize = CGSize.zero
    @State private var chipSizes: [UInt64: CGSize] = [:]
    @State private var chipFrames: [UInt64: CGRect] = [:]
    /// A copy, so the sheet survives when the equation changes underneath it.
    @State private var inspected: PageObject?
    @State private var copied: PageExport.Format?
    @State private var confirmsClear = false

    var body: some View {
        VStack(spacing: 10) {
            page
            // Below the page, so that a notice never moves the paper under the Pencil.
            if let notice { NoticeBar(notice: notice) }
            toolbar
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .background(Color(uiColor: .systemGroupedBackground))
        .sheet(item: $inspected) { equation in
            EquationInspector(equation: session.content.objects.first { $0.id == equation.id } ?? equation) {
                session.setEdit($0, for: equation.id)
            }
            .presentationDetents([.medium, .large])
        }
        // Clearing the canvas and playing a demo change the drawing without a pen.
        .onChange(of: canvas.strokeCount) { session.strokesChanged(canvas.extractRawStrokes()) }
        .onChange(of: session.content) { placeChips() }
        .onChange(of: pageSize) { placeChips() }
        .onChange(of: chipSizes) { placeChips() }
    }

    // MARK: Page

    private var page: some View {
        ZStack {
            PageBackground()
            if showsOutlines { PageOverlay(content: session.content).equatable() }
            PencilCanvasView(
                controller: canvas, pencilOnly: pencilOnly, isDark: colorScheme == .dark,
                onDrawingChanged: session.strokesChanged)
            if showsReadings {
                ChipBoard(chips: chips, frames: chipFrames, isDark: colorScheme == .dark) { chipSizes = $0 }
                    .allowsHitTesting(false)
                ChipTapCatcher(canvas: canvas, frames: chipFrames, onTap: inspect)
                    .allowsHitTesting(false)
                chipLabels
            }
            if canvas.strokeCount == 0 { emptyHint }
        }
        .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: 18, style: .continuous).strokeBorder(.secondary.opacity(0.22), lineWidth: 1)
        }
        .background {
            GeometryReader { geometry in
                Color.clear
                    .onAppear { pageSize = geometry.size }
                    .onChange(of: geometry.size) { _, size in pageSize = size }
            }
        }
    }

    private var emptyHint: some View {
        VStack(spacing: 8) {
            Image(systemName: "doc.text.image").font(.system(size: 38)).foregroundStyle(.tertiary)
            Text("Write a page of notes").font(.headline).foregroundStyle(.secondary)
            Text("Equations, boxes and arrows are found as you write").font(.caption).foregroundStyle(.tertiary)
        }
        .allowsHitTesting(false)
    }

    private var chips: [EquationChip] {
        let isReading = session.isWorking && session.hasRecognizer
        var seen = Set<UInt64>()
        return session.content.equations.filter { seen.insert($0.id).inserted }
            .compactMap { EquationChip($0, isReading: isReading) }
    }

    /// VoiceOver cannot look into the web view, so each chip gets an invisible stand-in.
    private var chipLabels: some View {
        ForEach(chips) { chip in
            if let frame = chipFrames[chip.id] {
                Color.clear
                    .frame(width: frame.width, height: frame.height)
                    .accessibilityElement()
                    .accessibilityLabel("Equation")
                    .accessibilityValue(chip.latex)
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
        chipFrames = ChipLayout.place(items, around: objects, in: pageSize)
    }

    // MARK: Tools

    private var toolbar: some View {
        HStack(spacing: 10) {
            Toggle("Outlines", systemImage: "square.dashed", isOn: $showsOutlines)
            Toggle("Readings", systemImage: "function", isOn: $showsReadings)
            legend
            Spacer(minLength: 0)
            if session.isWorking { ProgressView().controlSize(.small) }
            Button("Undo", systemImage: "arrow.uturn.backward", action: canvas.undo).disabled(!canvas.canUndo)
            Button("Redo", systemImage: "arrow.uturn.forward", action: canvas.redo).disabled(!canvas.canRedo)
            Button("Clear page", systemImage: "trash", role: .destructive) { confirmsClear = true }
                .disabled(canvas.strokeCount == 0)
                .confirmationDialog("Clear the whole page?", isPresented: $confirmsClear, titleVisibility: .visible) {
                    Button("Clear page", role: .destructive) {
                        canvas.clear()
                        session.strokesChanged([])
                    }
                }
            exportMenu
        }
        .toggleStyle(.button)
        .buttonStyle(.bordered)
        .labelStyle(.iconOnly)
        .frame(minHeight: 36)
    }

    @ViewBuilder private var legend: some View {
        if showsOutlines {
            let counts = Dictionary(grouping: session.content.objects, by: \.kind).mapValues(\.count)
            let kinds = PageObjectKind.allCases.filter { counts[$0] != nil }
            ViewThatFits(in: .horizontal) {
                legendRow(kinds, counts, showsNames: true)
                legendRow(kinds, counts, showsNames: false)
                EmptyView()
            }
        }
    }

    private func legendRow(_ kinds: [PageObjectKind], _ counts: [PageObjectKind: Int], showsNames: Bool) -> some View {
        HStack(spacing: 12) {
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

    private var exportMenu: some View {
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
            Label(copied.map { "\($0.title) copied" } ?? "Export",
                  systemImage: copied == nil ? "square.and.arrow.up" : "checkmark")
                .labelStyle(.titleAndIcon)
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
        case .missingModel:
            return Notice(icon: "square.stack.3d.up", title: "Page model not installed",
                          text: "You can write now. Add the page model in the model settings to find equations, boxes and arrows.")
        case .failed(let message):
            return Notice(icon: "exclamationmark.triangle", title: "The page model did not load", text: message)
        case .loading:
            return nil
        case .ready:
            if let problem = session.problem {
                return Notice(icon: "exclamationmark.triangle", title: "This page could not be analysed", text: problem)
            }
            if !session.hasRecognizer, !session.content.equations.isEmpty {
                return Notice(icon: "function", title: "No equation model loaded",
                              text: "Equations are found but not read. Choose a model in the model settings.")
            }
            return nil
        }
    }
}

private struct Notice {
    let icon: String
    let title: String
    let text: String
}

private struct NoticeBar: View {
    let notice: Notice

    var body: some View {
        HStack(spacing: 12) {
            Image(systemName: notice.icon).font(.title3).foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 2) {
                Text(notice.title).font(.subheadline.weight(.semibold))
                Text(notice.text).font(.caption).foregroundStyle(.secondary)
            }
            Spacer(minLength: 0)
        }
        .padding(12)
        .background(Color(uiColor: .secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
        .accessibilityElement(children: .combine)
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
