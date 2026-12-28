import SwiftUI

/// The app's two pages. Both stay alive, so each keeps its drawing, and share the models, the personalization store and
/// the tutor.
enum AppPage: String, CaseIterable, Identifiable {
    case inktex, notebook

    static let key = "inktex.page"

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
    @StateObject private var desk = ModelDesk()
    @StateObject private var personalization = PersonalizationStore()
    @StateObject private var tutor = TutorCoordinator()
    @AppStorage(AppPage.key) private var page: AppPage = .inktex
    @AppStorage(WritingMode.key) private var mode: WritingMode = .page

    private var screen: ModelDesk.Screen { page == .notebook ? .notebook : mode == .page ? .fullPage : .equation }

    var body: some View {
        ZStack {
            ContentView(desk: desk, personalization: personalization, tutor: tutor, page: $page)
                .pageVisible(page == .inktex)
            NotebookView(desk: desk, tutor: tutor, page: $page, isActive: page == .notebook)
                .pageVisible(page == .notebook)
        }
        // The notebook is always light paper; the InkTeX page follows the system.
        .preferredColorScheme(page == .notebook ? .light : nil)
        .sheet(isPresented: $desk.showsManager) {
            ModelSetupSheet(desk: desk, engine: desk.engine, store: desk.store).pageSizedSheet()
        }
        .onChange(of: screen, initial: true) { old, new in
            desk.show(new)
            // Full page never writes by hand.
            tutor.prepare(writesHints: new != .fullPage)
            // Feedback belongs to the drawing it was written on.
            if old != new { tutor.clearPage() }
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

extension View {
    /// The usual sheet leaves half of a large iPad's screen unused.
    @ViewBuilder func pageSizedSheet() -> some View {
        if #available(iOS 18, *) { presentationSizing(.page) } else { self }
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
