import SwiftUI

/// The numbers behind the pill and the drawer, as text. Anything not measured is a dash.
struct PerfText {
    static let none = "–"

    let snapshot: PerfSnapshot

    private var timings: RecognitionTimings? { snapshot.timings }

    /// 0 means the stage did not run.
    private static func ms(_ value: Double?) -> String {
        guard let value, value > 0 else { return none }
        return String(format: value < 10 ? "%.1f ms" : "%.0f ms", value)
    }

    private static func mb(_ value: Double?) -> String { (value ?? 0) > 0 ? String(format: "%.0f MB", value ?? 0) : none }

    private static func percent(_ value: Float?) -> String { value.map { String(format: "%.0f%%", $0 * 100) } ?? none }

    /// Coordinator and recogniser together.
    var total: String {
        let parts = [snapshot.coordinatorMs, timings?.totalMs].compactMap { $0 }
        return Self.ms(parts.isEmpty ? nil : parts.reduce(0, +))
    }
    var ram: String { Self.mb(snapshot.footprintMB) }

    var confidence: String {
        guard snapshot.refinedConfidence != nil else { return Self.percent(snapshot.greedyConfidence) }
        return "\(Self.percent(snapshot.greedyConfidence)) → \(Self.percent(snapshot.refinedConfidence))"
    }

    /// The checker, for the whole page. It runs on the CPU after each refined reading.
    var check: String {
        guard let ms = snapshot.checkMs, let lines = snapshot.checkedLines, lines > 0 else { return Self.none }
        return (ms < 0.95 ? String(format: "%.2f ms", ms) : Self.ms(ms)) + ", \(lines) line\(lines == 1 ? "" : "s")"
    }

    var cache: String {
        guard let hits = snapshot.cacheHits else { return Self.none }
        guard let misses = snapshot.cacheMisses else { return "\(hits)" }
        return "\(hits) of \(hits + misses)"
    }

    var textDifference: String {
        guard snapshot.refinedConfidence != nil else { return Self.none }
        return snapshot.changedFromGreedy ? "Changed" : "Same"
    }

    var rows: [(title: String, value: String)] {
        [
            ("Total", total),
            ("Coordinator", Self.ms(snapshot.coordinatorMs)),
            ("Encode", Self.ms(timings?.encodeMs)),
            ("Decode", Self.ms(timings?.decodeMs)),
            ("Per token", Self.ms(timings?.msPerToken)),
            ("R2L", Self.ms(timings?.r2lMs)),
            ("Language model", Self.ms(timings?.lmMs)),
            ("Page check", check),
            ("Cache hits", cache),
            ("RAM now", ram),
            ("RAM peak", Self.mb(snapshot.peakMB)),
            ("RAM before models", Self.mb(snapshot.memory.baselineMB)),
            ("RAM models loaded", Self.mb(snapshot.memory.loadedMB)),
            ("RAM page peak", Self.mb(snapshot.memory.pagePeakMB)),
            ("RAM after trim", Self.mb(snapshot.memory.trimmedMB)),
            ("Model", snapshot.recognizer?.name ?? Self.none),
            ("Precision", snapshot.recognizer?.precision?.title ?? Self.none),
            ("Runs on", snapshot.accelerator?.runsOn ?? snapshot.recognizer?.provider.rawValue ?? Self.none),
            ("Page model on", snapshot.pageAccelerator?.runsOn ?? (snapshot.coordinatorMs == nil ? Self.none : "CPU")),
            ("Greedy → refined", confidence),
            ("Text after refining", textDifference),
        ] + snapshot.memory.components.map { ("RAM " + $0.name, String(format: "%.0f MB", $0.megabytes)) }
    }
}

extension PerfSnapshot {
    /// Single-equation mode. v1 and v2 models report fewer numbers.
    init(result: RecognitionResult?, change: EquationReader.TextChange?, recognizer: RecognizerInfo?) {
        self.init()
        self.recognizer = recognizer
        guard let result, !result.matchedCorrectionCache else { return }
        if let measured = result.timings {
            timings = measured
        } else {
            var legacy = RecognitionTimings()
            legacy.encodeMs = result.encodeMs
            legacy.decodeMs = result.decodeMs
            legacy.r2lMs = result.r2lMs
            legacy.totalMs = result.totalMs
            timings = legacy
        }
        cacheHits = result.encoderCacheHit ? 1 : 0
        cacheMisses = result.encoderCacheHit ? 0 : 1
        if result.decodingMode == .greedy {
            greedyConfidence = result.overallConfidence
        } else {
            phase = .refined
            greedyConfidence = result.greedyConfidence ?? change?.greedyConfidence
            refinedConfidence = result.overallConfidence
            changedFromGreedy = change != nil
        }
    }
}

/// Reads the app's RAM every two seconds, so the pill is right between readings too.
@MainActor
final class RAMMeter: ObservableObject {
    @Published private(set) var footprintMB = 0.0
    @Published private(set) var peakMB = 0.0

    func run() async {
        while !Task.isCancelled {
            footprintMB = MemoryMonitor.physicalFootprintMB()
            peakMB = max(peakMB, footprintMB, MemoryMonitor.peakFootprintMB())
            try? await Task.sleep(for: .seconds(2))
        }
    }

    func fill(_ snapshot: PerfSnapshot) -> PerfSnapshot {
        var filled = snapshot
        if footprintMB > 0 { filled.footprintMB = footprintMB }
        filled.peakMB = max(peakMB, snapshot.peakMB)
        return filled
    }
}

/// Lives in the top bar, away from the ink.
struct PerfPill: View {
    let snapshot: PerfSnapshot
    @ObservedObject var meter: RAMMeter
    @Binding var isOpen: Bool

    var body: some View {
        let text = PerfText(snapshot: meter.fill(snapshot))
        Button {
            withAnimation(.easeInOut(duration: 0.2)) { isOpen.toggle() }
        } label: {
            HStack(spacing: 6) {
                Image(systemName: "gauge.with.dots.needle.33percent")
                Text("\(text.total) · \(text.ram)").lineLimit(1).fixedSize()
                Image(systemName: isOpen ? "chevron.up" : "chevron.down").imageScale(.small)
            }
            .font(.caption.monospacedDigit())
            .foregroundStyle(.secondary)
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background(Color.secondary.opacity(0.12), in: Capsule())
        }
        .buttonStyle(.plain)
        .accessibilityLabel("Performance: \(text.total), \(text.ram)")
        .accessibilityHint(isOpen ? "Hides the details" : "Shows the details")
        .task { await meter.run() }
    }
}

/// Opens between the top bar and the canvas and takes its own space, so it covers no ink.
struct PerfDrawer: View {
    let snapshot: PerfSnapshot
    @ObservedObject var meter: RAMMeter

    var body: some View {
        LazyVGrid(columns: [GridItem(.adaptive(minimum: 128), spacing: 12, alignment: .leading)], spacing: 8) {
            ForEach(PerfText(snapshot: meter.fill(snapshot)).rows, id: \.title) { row in
                VStack(alignment: .leading, spacing: 1) {
                    Text(row.title).font(.caption2).foregroundStyle(.secondary)
                    Text(row.value).font(.caption.weight(.semibold).monospacedDigit()).lineLimit(1).minimumScaleFactor(0.7)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .accessibilityElement(children: .combine)
            }
        }
        .padding(12)
        .background(Color(uiColor: .secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
    }
}
