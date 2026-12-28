import SwiftUI

/// Shown on every page while no recogniser is installed. Nothing is downloaded before a tap.
struct WelcomeView: View {
    @ObservedObject var desk: ModelDesk
    @ObservedObject private var engine: InkTeXEngine
    @ObservedObject private var store: ModelStore

    init(desk: ModelDesk) { (self.desk, engine, store) = (desk, desk.engine, desk.store) }

    private var introduction: String {
        engine.hasOnlyOlderModels
            ? "The model on this iPad is from an older version of InkTeX. InkTeX v4-Mini reads better, and full pages and the Notebook need it. The old one stays under Models."
            : "InkTeX reads your handwriting on this iPad; your ink never leaves it. It needs a model first."
    }

    var body: some View {
        ScrollView {
            VStack(spacing: 20) {
                Image(systemName: "pencil.and.scribble")
                    .font(.system(size: 56))
                    .foregroundStyle(Color.accentColor)
                    .accessibilityHidden(true)
                Text("Turn handwritten maths into LaTeX")
                    .font(.largeTitle.bold())
                Text(introduction)
                    .foregroundStyle(.secondary)

                VStack(spacing: 14) {
                    ModelCard(store: store, model: ModelCatalog.miniFP16, onUse: desk.use)
                    Divider()
                    ModelCard(store: store, model: ModelCatalog.coordinator, isInUse: desk.hasCoordinator, onUse: desk.use)
                }
                    .padding(16)
                    .background(
                        Color(uiColor: .secondarySystemGroupedBackground),
                        in: RoundedRectangle(cornerRadius: 16, style: .continuous))

                HStack(spacing: 24) {
                    ImportModelButton(store: store)
                    if engine.hasOnlyOlderModels { Button("All models") { desk.showsManager = true } }
                    Button("Not now") { desk.dismissedWelcome = true }
                }
                if let message = store.message {
                    Text(message).font(.callout).foregroundStyle(.red)
                }
                ModelLicenceNote()
            }
            .multilineTextAlignment(.center)
            .frame(maxWidth: 520)
            .padding(24)
            .frame(maxWidth: .infinity)
        }
        .defaultScrollAnchor(.center)
    }
}

struct ModelLicenceNote: View {
    var body: some View {
        Text(
            "The model weights are for non-commercial use only, under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)."
        )
        .font(.footnote)
        .foregroundStyle(.secondary)
    }
}
