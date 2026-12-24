import SwiftUI

// Stub: the page work replaces the body and keeps this initialiser.
/// Full Page mode: the canvas with its overlay, page tools and export. The top bar belongs to `ContentView`.
struct PageWorkspaceView: View {
    @ObservedObject var session: PageSession
    @ObservedObject var canvas: PencilCanvasController
    var pencilOnly: Bool

    var body: some View { EmptyView() }
}
