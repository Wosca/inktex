import SwiftUI

/// How much the top bar can hold.
enum BarWidth {
    /// A window beside another one.
    case small
    /// An upright iPad.
    case medium
    case wide

    init(_ width: CGFloat) { self = width < 700 ? .small : width < 1000 ? .medium : .wide }
}

/// The top bar of every page: pages and model on the left, performance on the right, and what the page adds.
struct AppToolbar<Center: View, Actions: View>: ToolbarContent {
    @Binding var page: AppPage
    let desk: ModelDesk
    let perf: PerfSnapshot
    let showsPerf: Bool
    @Binding var isPerfOpen: Bool
    let width: BarWidth
    @ViewBuilder let center: Center
    @ViewBuilder let actions: Actions

    var body: some ToolbarContent {
        ToolbarItem(placement: .topBarLeading) { AppPageSwitcher(page: $page, isTight: width != .wide) }
        ToolbarItem(placement: .topBarLeading) {
            ModelChip(engine: desk.engine, width: width) { desk.showsManager = true }
        }
        ToolbarItem(placement: .principal) { center }
        ToolbarItemGroup(placement: .topBarTrailing) {
            if showsPerf && width != .small { PerfPill(snapshot: perf, meter: desk.meter, isOpen: $isPerfOpen) }
            actions
        }
    }
}

/// Names the model that reads the ink, and opens the model manager.
struct ModelChip: View {
    @ObservedObject var engine: InkTeXEngine
    var width = BarWidth.wide
    var onOpen: () -> Void

    var body: some View {
        Button(action: onOpen) {
            HStack(spacing: 6) {
                if engine.status == .loading {
                    ProgressView().controlSize(.mini)
                } else {
                    Image(systemName: icon).imageScale(.small)
                }
                if width != .small || engine.status != .ready { Text(title).lineLimit(1).fixedSize() }
            }
            .font(.caption.weight(.semibold))
            .foregroundStyle(color)
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(color.opacity(0.12), in: Capsule())
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .accessibilityLabel("Model: \(title)")
        .accessibilityHint("Opens models and settings")
    }

    private var title: String {
        switch engine.status {
        case .loading: return "Loading model"
        case .missingModel: return "Get a model"
        case .failed: return "Model failed"
        case .ready:
            guard let info = engine.recognizerInfo else { return "Model" }
            // The unit is only named while it does the work.
            let unit = engine.accelerator.flatMap { $0.state == .active ? $0.unit.rawValue : nil }
            let name = width == .wide ? info.name : info.name.replacingOccurrences(of: "InkTeX ", with: "")
            return [name, info.precision?.title, unit].compactMap { $0 }.joined(separator: " · ")
        }
    }

    private var icon: String {
        switch engine.status {
        case .missingModel: "tray.and.arrow.down.fill"
        case .failed: "exclamationmark.triangle.fill"
        case .loading, .ready: "gearshape.fill"
        }
    }

    private var color: Color {
        switch engine.status {
        case .missingModel: .orange
        case .failed: .red
        case .loading, .ready: .accentColor
        }
    }
}
