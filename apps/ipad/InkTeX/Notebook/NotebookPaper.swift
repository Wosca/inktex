import SwiftUI

enum NotebookPalette {
    static let paper = Color(red: 0.980, green: 0.973, blue: 0.949)       // #FAF8F2
    static let dots = Color(red: 0.847, green: 0.831, blue: 0.792)        // #D8D4CA
    static let footer = Color(red: 0.957, green: 0.945, blue: 0.914)
    static let chip = Color(red: 0.937, green: 0.922, blue: 0.882)
    static let hairline = Color(red: 0.882, green: 0.867, blue: 0.827)
    static let ink = Color(red: 0.169, green: 0.153, blue: 0.133)
    static let secondaryInk = Color(red: 0.471, green: 0.443, blue: 0.400)
    static let tertiaryInk = Color(red: 0.663, green: 0.635, blue: 0.576)
    static let terracotta = Color(red: 0.722, green: 0.353, blue: 0.204)
    static let sage = Color(red: 0.369, green: 0.604, blue: 0.471)
    static let amber = Color(red: 0.776, green: 0.522, blue: 0.157)
    static let slate = Color(red: 0.373, green: 0.427, blue: 0.561)
}

/// Warm off-white paper with a 36 pt dot grid and a faint edge vignette.
struct NotebookPaper: View {
    var body: some View {
        ZStack {
            NotebookPalette.paper
            Canvas { gc, size in
                let spacing: CGFloat = 36
                let r: CGFloat = 1.1
                let ox = (size.width.truncatingRemainder(dividingBy: spacing)) / 2
                var path = Path()
                var y = spacing / 2
                while y < size.height {
                    var x = ox
                    while x < size.width {
                        path.addEllipse(in: CGRect(x: x - r, y: y - r, width: 2 * r, height: 2 * r))
                        x += spacing
                    }
                    y += spacing
                }
                gc.fill(path, with: .color(NotebookPalette.dots))
            }
            RadialGradient(colors: [.clear, Color(red: 0.45, green: 0.38, blue: 0.26).opacity(0.07)],
                           center: .center, startRadius: 380, endRadius: 1100)
                .allowsHitTesting(false)
        }
        .drawingGroup()
        .accessibilityHidden(true)
    }
}
