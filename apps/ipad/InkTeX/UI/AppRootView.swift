import SwiftUI

/// The app's two pages. Both stay alive (so each keeps its drawing) and share one InkTeX engine,
/// personalization store and tutor, so the models load once.
enum AppPage: String, CaseIterable, Identifiable {
    case inktex, notebook

    var id: String { rawValue }

    var title: String {
        switch self {
        case .inktex: "InkTeX"
        case .notebook: "Notebook"
        }
    }

    var icon: String {
        switch self {
        case .inktex: "function"
        case .notebook: "book.closed"
        }
    }
}

struct AppRootView: View {
    @StateObject private var engine = InkTeXEngine()
    @StateObject private var personalization = PersonalizationStore()
    @StateObject private var tutor = TutorCoordinator()
    @AppStorage("inktex.page") private var page: AppPage = .inktex

    var body: some View {
        ZStack {
            ContentView(engine: engine, personalization: personalization, tutor: tutor, page: $page)
                .pageVisible(page == .inktex)
            NotebookDemoView(engine: engine, tutor: tutor, page: $page, isActive: page == .notebook)
                .pageVisible(page == .notebook)
        }
        // The notebook is always light paper; the InkTeX page follows the system.
        .preferredColorScheme(page == .notebook ? .light : nil)
        .onChange(of: page) { _, _ in
            // Feedback belongs to the page it was written on.
            tutor.clearPage()
        }
    }
}

private extension View {
    func pageVisible(_ visible: Bool) -> some View {
        opacity(visible ? 1 : 0)
            .allowsHitTesting(visible)
            .accessibilityHidden(!visible)
            .zIndex(visible ? 1 : 0)
    }
}

/// Segmented pill for switching pages, shown in both pages' top bars.
struct AppPageSwitcher: View {
    @Binding var page: AppPage
    /// Leaves out the names where the bar holds more than the pages, as on an upright iPad.
    var isTight = false
    @Namespace private var selection
    @Environment(\.horizontalSizeClass) private var sizeClass

    var body: some View {
        HStack(spacing: 2) {
            ForEach(AppPage.allCases) { item in
                Button {
                    guard page != item else { return }
                    withAnimation(.easeInOut(duration: 0.22)) { page = item }
                } label: {
                    Label(item.title, systemImage: item.icon)
                        .labelStyle(PageLabelStyle(iconOnly: isTight || sizeClass == .compact))
                        .font(.subheadline.weight(page == item ? .semibold : .medium))
                        .foregroundStyle(page == item ? Color.primary : Color.secondary)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 6)
                        .background {
                            if page == item {
                                Capsule()
                                    .fill(Color(uiColor: .systemBackground))
                                    .shadow(color: .black.opacity(0.10), radius: 2, x: 0, y: 1)
                                    .matchedGeometryEffect(id: "page", in: selection)
                            }
                        }
                        .contentShape(Capsule())
                }
                .buttonStyle(.plain)
                .accessibilityLabel(item.title)
                .accessibilityAddTraits(page == item ? .isSelected : [])
            }
        }
        .padding(3)
        .background(Capsule().fill(Color.primary.opacity(0.07)))
        .fixedSize()
    }
}

private struct PageLabelStyle: LabelStyle {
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
