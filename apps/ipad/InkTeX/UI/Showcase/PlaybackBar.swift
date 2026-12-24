import SwiftUI

/// Controls under the canvas while an example plays.
struct PlaybackBar: View {
    @ObservedObject var player: DemoPlayer
    var onReplay: (InkDemo) -> Void

    var body: some View {
        HStack(spacing: 14) {
            if player.state == .finished {
                Button("Replay", systemImage: "arrow.counterclockwise") {
                    if let demo = player.demo { onReplay(demo) }
                }
            } else {
                Button(
                    player.state == .paused ? "Play" : "Pause",
                    systemImage: player.state == .paused ? "play.fill" : "pause.fill"
                ) { player.togglePause() }
                Button("Skip to end", systemImage: "forward.end.fill") { player.skipToEnd() }
                Toggle("2×", isOn: $player.isDoubleSpeed)
                    .toggleStyle(.button)
                    .labelStyle(.titleOnly)
                    .accessibilityLabel("Double speed")
            }
            Text(player.demo?.title ?? "").font(.subheadline).lineLimit(1)
            ProgressView(value: player.progress).accessibilityLabel("Playback")
            Button("Close", systemImage: "xmark") { player.stop() }
        }
        .labelStyle(.iconOnly)
        .buttonStyle(.bordered)
        .controlSize(.small)
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(Color(uiColor: .secondarySystemGroupedBackground), in: Capsule())
    }
}
