import SwiftUI

/// Shown while no recogniser is installed. Nothing is downloaded before a tap.
struct WelcomeView: View {
    @ObservedObject var store: ModelStore
    var onUse: (URL) -> Void
    var onSkip: () -> Void

    var body: some View {
        ScrollView {
            VStack(spacing: 20) {
                Image(systemName: "pencil.and.scribble")
                    .font(.system(size: 56))
                    .foregroundStyle(Color.accentColor)
                    .accessibilityHidden(true)
                Text("Turn handwritten maths into LaTeX")
                    .font(.largeTitle.bold())
                Text("InkTeX reads your handwriting on this iPad; your ink never leaves it. It needs a model first.")
                    .foregroundStyle(.secondary)

                ModelCard(store: store, model: ModelCatalog.miniFP16, onUse: onUse)
                    .padding(16)
                    .background(
                        Color(uiColor: .secondarySystemGroupedBackground),
                        in: RoundedRectangle(cornerRadius: 16, style: .continuous))

                HStack(spacing: 24) {
                    ImportModelButton(store: store)
                    Button("Not now", action: onSkip)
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
