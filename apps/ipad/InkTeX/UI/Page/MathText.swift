import InkTeXCAS
import SwiftUI
import WebKit

/// Sentences with maths between dollar signs, and formulas on lines of their own between double ones. As tall as needed.
struct MathText: View {
    enum Look: String {
        case plain
        /// The tutor's handwriting: its ink on the paper.
        case note
        /// How the ink was read: small, and one line for each.
        case reading
    }

    let text: String
    var look = Look.plain

    @Environment(\.colorScheme) private var colorScheme
    /// Grows with the text size of the system.
    @ScaledMetric(relativeTo: .body) private var fontSize: CGFloat = 17
    @State private var height: CGFloat = 24

    var body: some View {
        MathTextWeb(text: text, look: look, isDark: colorScheme == .dark, fontSize: fontSize * (look == .reading ? 0.82 : 1), height: $height)
            .frame(maxWidth: .infinity)
            .frame(height: height)
            .accessibilityElement()
            .accessibilityLabel(SpokenMath.sentence(text))
    }

    /// Writes such a text into a node of a page that has KaTeX.
    static let script = """
      function writeMath(node, text) {
        const parts = text.split(/(\\$\\$[^$]*\\$\\$|\\$[^$]*\\$|\\n)/).filter(part => part);
        let formula = null;  // the one just before, if it stands in the line
        node.replaceChildren(...parts.map(part => {
          if (part === '\\n') { formula = null; return document.createElement('br'); }
          const span = document.createElement('span'), isDisplay = part.startsWith('$$');
          if (part[0] === '$') {
            katex.render(part.replaceAll('$', ''), span, { displayMode: isDisplay, throwOnError: false, strict: false });
            formula = isDisplay ? null : span;
            return span;
          }
          // A line may break behind a formula, which would leave its full stop alone on the next one. So the last piece of
          // the formula, which stays together, takes it in.
          const stop = part.match(/^[.,;:!?)]+/), pieces = stop && formula ? formula.querySelectorAll('.base') : [];
          if (pieces.length) pieces[pieces.length - 1].append(stop[0]);
          span.textContent = pieces.length ? part.slice(stop[0].length) : part;
          formula = null;
          return span;
        }));
      }
    """
}

private struct MathTextWeb: UIViewRepresentable {
    let text: String
    let look: MathText.Look
    let isDark: Bool
    let fontSize: CGFloat
    @Binding var height: CGFloat

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> WKWebView {
        let webView = SizedWebView(frame: .zero)
        webView.isOpaque = false
        webView.backgroundColor = .clear
        webView.scrollView.backgroundColor = .clear
        webView.scrollView.isScrollEnabled = false
        webView.isUserInteractionEnabled = false
        webView.navigationDelegate = context.coordinator
        // The number of lines depends on the width.
        webView.onWidthChange = { [weak webView, coordinator = context.coordinator] in webView.map(coordinator.render) }
        webView.loadHTMLString(Self.html, baseURL: Bundle.main.url(forResource: "katex", withExtension: nil))
        return webView
    }

    func updateUIView(_ webView: WKWebView, context: Context) {
        let coordinator = context.coordinator
        coordinator.look = look
        coordinator.onHeight = { if abs($0 - height) > 0.5 { height = $0 } }
        guard coordinator.text != text || coordinator.isDark != isDark || coordinator.fontSize != fontSize else { return }
        (coordinator.text, coordinator.isDark, coordinator.fontSize) = (text, isDark, fontSize)
        coordinator.render(in: webView)
    }

    private final class SizedWebView: WKWebView {
        var onWidthChange: () -> Void = {}
        private var lastWidth: CGFloat = 0

        override func layoutSubviews() {
            super.layoutSubviews()
            guard bounds.width != lastWidth else { return }
            lastWidth = bounds.width
            onWidthChange()
        }
    }

    @MainActor
    final class Coordinator: NSObject, WKNavigationDelegate {
        var text = ""
        var look = MathText.Look.plain
        var isDark = false
        var fontSize: CGFloat = 17
        var onHeight: (CGFloat) -> Void = { _ in }
        private var isLoaded = false

        func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
            isLoaded = true
            render(in: webView)
        }

        func render(in webView: WKWebView) {
            guard isLoaded else { return }
            Task { [text, look, isDark, fontSize] in
                let result = try? await webView.callAsyncJavaScript(
                    "return await show(text, look, dark, size)",
                    arguments: ["text": text, "look": look.rawValue, "dark": isDark, "size": Double(fontSize)], contentWorld: .page)
                if let height = result as? Double, self.text == text, self.fontSize == fontSize { onHeight(max(20, height)) }
            }
        }
    }

    private static let html = """
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no">
    <link rel="stylesheet" href="katex.min.css">
    <style>
      html, body { margin: 0; background: transparent; overflow: hidden; }
      /* flow-root: the margins of formulas count as height. */
      #text { display: flow-root; font: 17px/1.5 -apple-system, sans-serif; color: #111827; overflow-wrap: break-word; }
      .dark #text { color: #f3f4f6; }
      .note #text { font-family: ui-serif, serif; color: #9e4a29; }
      .note.dark #text { color: #e38c66; }
      .reading #text { color: #6b7280; }
      .reading.dark #text { color: #a1a7b3; }
      .katex { font-size: 1.08em; }
      .katex-display { margin: 0.35em 0; }
    </style>
    <script src="katex.min.js"></script>
    </head>
    <body>
    <div id="text"></div>
    <script>
      \(MathText.script)
      async function show(text, look, dark, size) {
        document.body.className = dark ? look + ' dark' : look;
        const node = document.getElementById('text');
        node.style.fontSize = size + 'px';
        writeMath(node, text);
        document.body.offsetWidth;  // lays out the maths, which starts loading its fonts
        await document.fonts.ready;
        // A long formula is made smaller, because nothing scrolls here.
        for (const formula of node.querySelectorAll('.katex')) {
          formula.style.fontSize = '';
          // A formula on its own line is a block as wide as the page, whatever sticks out.
          const room = node.clientWidth, width = formula.scrollWidth || formula.getBoundingClientRect().width;
          if (width > room) formula.style.fontSize = Math.max(0.5, room / width) + 'em';
        }
        return Math.ceil(node.getBoundingClientRect().height);
      }
    </script>
    </body>
    </html>
    """
}
