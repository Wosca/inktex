import InkTeXCAS
import PencilKit
import SwiftUI
import WebKit

/// What one chip shows.
struct EquationChip: Equatable, Identifiable {
    enum State: String {
        case reading, failed, greedy, refined, edited
        /// Only the note.
        case card
    }

    let id: UInt64
    let latex: String
    let state: State
    /// What the checker found.
    let mark: CheckMark?
    /// Stands under the reading. Maths stands between dollar signs.
    var note: String

    /// A card that belongs to a line but stands on its own.
    init(card id: UInt64, note: String) { (self.id, latex, state, mark, self.note) = (id, "", .card, nil, note) }

    /// What VoiceOver says.
    var spoken: String {
        [reading, mark?.spoken].compactMap { $0 }.joined(separator: ". ")
    }

    private var reading: String {
        switch state {
        case .reading: return "Reading"
        case .failed: return "Could not read this"
        case .card: return SpokenMath.sentence(note)
        case .greedy, .refined, .edited: return latex.isEmpty ? "Nothing found" : SpokenMath.words(latex)
        }
    }

    /// `nil` while there is nothing to show.
    init?(_ object: PageObject, isReading: Bool, mark: CheckMark? = nil) {
        guard object.kind == .equation else { return nil }
        id = object.id
        self.mark = mark
        note = mark?.remark ?? ""
        if let edit = object.edit {
            (latex, state) = (edit, .edited)
        } else if let reading = object.reading {
            (latex, state) = (reading.latex, object.refined == nil ? .greedy : .refined)
        } else if object.readingFailed {
            (latex, state) = ("", .failed)
        } else if isReading {
            (latex, state) = ("", .reading)
        } else {
            return nil
        }
    }
}

/// Draws all chips in one web view, because a web view per equation costs too much memory. It never takes touches:
/// `ChipTapCatcher` handles taps, so the Pencil can write straight through a chip.
struct ChipBoard: UIViewRepresentable {
    enum Look: String {
        /// Cards with the result in their colour.
        case cards
        /// Pencilled beside the ink of the Notebook, which draws its marks itself.
        case paper
    }

    let chips: [EquationChip]
    let frames: [UInt64: CGRect]
    let isDark: Bool
    /// How much larger than usual the text is.
    var textScale: CGFloat = 1
    var look = Look.cards
    /// Called with the size of every chip once its maths is laid out.
    let onSizes: ([UInt64: CGSize]) -> Void

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> WKWebView {
        let webView = WKWebView(frame: .zero)
        webView.isOpaque = false
        webView.backgroundColor = .clear
        webView.scrollView.backgroundColor = .clear
        webView.scrollView.contentInsetAdjustmentBehavior = .never
        webView.isUserInteractionEnabled = false
        webView.accessibilityElementsHidden = true
        webView.navigationDelegate = context.coordinator
        context.coordinator.loadPage(in: webView)
        return webView
    }

    func updateUIView(_ webView: WKWebView, context: Context) {
        context.coordinator.onSizes = onSizes
        context.coordinator.look = look
        context.coordinator.show(chips, frames, isDark, textScale, in: webView)
    }

    @MainActor
    final class Coordinator: NSObject, WKNavigationDelegate {
        var onSizes: ([UInt64: CGSize]) -> Void = { _ in }
        /// Does not change once chips are shown.
        var look = Look.cards
        private var chips: [EquationChip] = []
        private var frames: [UInt64: CGRect] = [:]
        private var isDark = false
        private var textScale: CGFloat = 1
        private var isLoaded = false

        func loadPage(in webView: WKWebView) {
            isLoaded = false
            webView.loadHTMLString(Self.html, baseURL: Bundle.main.url(forResource: "katex", withExtension: nil))
        }

        func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
            isLoaded = true
            render(in: webView)
            place(in: webView)
        }

        /// The system may stop the web process to save memory.
        func webViewWebContentProcessDidTerminate(_ webView: WKWebView) { loadPage(in: webView) }

        func show(_ chips: [EquationChip], _ frames: [UInt64: CGRect], _ isDark: Bool, _ textScale: CGFloat = 1, in webView: WKWebView) {
            let needsRender = chips != self.chips || isDark != self.isDark || textScale != self.textScale, needsPlacing = frames != self.frames
            (self.chips, self.frames, self.isDark, self.textScale) = (chips, frames, isDark, textScale)
            guard isLoaded else { return }
            if needsRender { render(in: webView) }
            if needsRender || needsPlacing { place(in: webView) }
        }

        private func render(in webView: WKWebView) {
            let sent = chips
            let list = sent.map {
                ["id": String($0.id), "latex": $0.latex, "state": $0.state.rawValue, "mark": $0.mark?.level.rawValue ?? "",
                 "hint": $0.note, "extra": ($0.mark?.style ?? "") + ($0.note.isEmpty ? "" : " told")]
            }
            Task { [weak self, isDark, textScale, look] in
                let result = try? await webView.callAsyncJavaScript(
                    "return await render(chips, dark, scale, look)",
                    arguments: ["chips": list, "dark": isDark, "scale": Double(textScale), "look": look.rawValue], contentWorld: .page)
                guard let self, self.chips == sent, self.textScale == textScale, let sizes = result as? [String: [Double]] else { return }
                onSizes(Dictionary(sizes.compactMap { id, size in
                    UInt64(id).map { ($0, CGSize(width: size[0], height: size[1])) }
                }, uniquingKeysWith: { $1 }))
            }
        }

        private func place(in webView: WKWebView) {
            let positions = Dictionary(uniqueKeysWithValues: frames.map { (String($0.key), [$0.value.minX, $0.value.minY]) })
            webView.callAsyncJavaScript("place(positions)", arguments: ["positions": positions], in: nil, in: .page)
        }

        private static let html = """
        <!DOCTYPE html>
        <html>
        <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no">
        <link rel="stylesheet" href="katex.min.css">
        <style>
          html, body { margin: 0; height: 100%; overflow: hidden; background: transparent; }
          .chip {
            position: absolute; left: 0; top: 0; visibility: hidden; box-sizing: border-box;
            max-width: min(460px * var(--scale, 1), 100vw - 12px); overflow: hidden; white-space: nowrap;
            padding: 6px 10px; border-radius: 10px; border: 1px solid rgba(0, 100, 220, .35);
            background: rgba(248, 251, 255, .96); color: #14213d; font: calc(16px * var(--scale, 1)) -apple-system, sans-serif;
            box-shadow: 0 1px 4px rgba(0, 0, 0, .12);
          }
          .chip .katex { font-size: 1.1em; }
          .chip.reading, .chip.failed { font-size: calc(13px * var(--scale, 1)); color: #6b7280; }
          .chip.reading { border-style: dashed; }
          .chip.greedy { border-style: dashed; }
          .chip.edited { border-color: rgba(120, 80, 200, .7); }
          .chip.correct { border: 1.5px solid rgba(30, 150, 70, .7); }
          .chip.wrong { border: 2px solid rgba(215, 40, 40, .85); background: rgba(255, 246, 245, .97); }
          .chip.incomplete { border: 2px solid rgba(225, 130, 0, .85); background: rgba(255, 250, 240, .97); }
          .chip.misread { border: 2px solid rgba(88, 86, 214, .75); background: rgba(247, 247, 255, .97); }
          .chip.follows { border-style: dashed; }
          .chip.correct::before, .chip.wrong::before, .chip.incomplete::before, .chip.misread::before { font-weight: 700; margin-right: 7px; }
          .chip.correct::before { content: '✓'; color: #1e9646; }
          .chip.wrong::before { content: '✗'; color: #d72828; }
          .chip.incomplete::before { content: '!'; color: #d97a00; }
          .chip.misread::before { content: '?'; color: #5856d6; }
          /* There is more to read about this line. */
          .chip.noted > span::after { content: 'i'; display: inline-block; width: 15px; margin-left: 8px; border-radius: 8px; background: rgba(30, 150, 70, .16); color: #1e9646; font: italic 700 11px/15px Georgia, serif; text-align: center; vertical-align: 2px; }
          .hint { display: none; white-space: normal; width: max-content; max-width: min(300px * var(--scale, 1), 100vw - 36px); margin-top: 5px; font-size: calc(14px * var(--scale, 1)); line-height: 1.45; }
          .hint .katex { font-size: 1em; white-space: nowrap; }
          .hint.long .katex { white-space: normal; }
          .wrong .hint, .incomplete .hint, .misread .hint, .follows .hint { display: block; }
          /* Narrow, so that it fits next to its line. */
          .incomplete .hint { max-width: calc(200px * var(--scale, 1)); }
          .follows .hint { max-width: calc(170px * var(--scale, 1)); font-size: calc(13px * var(--scale, 1)); color: #6b7280; }
          .dark .chip {
            background: rgba(28, 32, 42, .96); color: #f3f4f6; border-color: rgba(120, 180, 255, .45); box-shadow: none;
          }
          .dark .chip.reading, .dark .chip.failed { color: #a1a7b3; }
          .dark .chip .katex-error { color: #ff8a80 !important; }  /* KaTeX sets its own red inline. */
          .dark .chip.edited { border-color: rgba(190, 160, 255, .8); }
          .dark .chip.correct { border-color: rgba(80, 200, 120, .8); }
          .dark .chip.wrong { border-color: rgba(255, 105, 97, .9); background: rgba(52, 28, 30, .97); }
          .dark .chip.incomplete { border-color: rgba(255, 175, 64, .9); background: rgba(50, 40, 24, .97); }
          .dark .chip.misread { border-color: rgba(150, 148, 255, .9); background: rgba(36, 36, 62, .97); }
          .dark .chip.misread::before { color: #a5a3ff; }
          .dark .chip.noted > span::after { background: rgba(95, 211, 138, .2); color: #5fd38a; }
          .dark .follows .hint { color: #a1a7b3; }
          .dark .chip.correct::before { color: #5fd38a; }
          .dark .chip.wrong::before { color: #ff7a72; }
          .dark .chip.incomplete::before { color: #ffb347; }
          .paper .chip, .paper .chip.correct, .paper .chip.wrong, .paper .chip.incomplete, .paper .chip.misread {
            padding: 2px 6px; border: 1px solid transparent; background: transparent; box-shadow: none; color: #8a8272;
            font-size: calc(14px * var(--scale, 1)); transition: transform .28s ease, background .28s ease;
          }
          .paper .chip::before { display: none !important; }
          .paper .chip.reading { color: #b3ab9b; }
          .paper .chip.card {
            padding: 9px 13px; border-color: #e6dfcf; border-radius: 12px; background: rgba(255, 254, 250, .97);
            box-shadow: 0 2px 10px rgba(90, 70, 40, .10); animation: tell .32s ease;
          }
          .paper .hint { display: none; margin-top: 1px; font: calc(13px * var(--scale, 1))/1.4 -apple-system, sans-serif; color: #8a8272; }
          .paper .told .hint { display: block; }
          .paper .card .hint { margin: 0; font: calc(16px * var(--scale, 1))/1.45 ui-serif, serif; color: #9e4a29; }
          .paper .card.quiet .hint { color: #6f6858; }
          .paper .hint .katex-display { margin: .4em 0 .1em; }
          @keyframes tell { from { opacity: 0 } }
          @media (prefers-reduced-motion: reduce) { .paper .chip { transition: none; animation: none !important; } }
        </style>
        <script src="katex.min.js"></script>
        </head>
        <body>
        <script>
          const nodes = new Map();
          let lastPositions = {};
          \(MathText.script)
          async function render(chips, dark, scale, look) {
            document.body.className = (dark ? 'dark ' : '') + look;
            document.body.style.setProperty('--scale', scale);
            const wanted = new Set(chips.map(chip => chip.id));
            for (const [id, node] of nodes) if (!wanted.has(id)) { node.remove(); nodes.delete(id); }
            for (const chip of chips) {
              let node = nodes.get(chip.id);
              if (!node) {
                node = document.createElement('div');
                node.appendChild(document.createElement('span'));
                node.appendChild(document.createElement('div')).className = 'hint';
                document.body.appendChild(node);
                nodes.set(chip.id, node);
              }
              node.className = ['chip', chip.state, chip.mark, chip.extra].join(' ');
              const key = [chip.state, chip.latex, chip.mark, chip.hint, chip.extra].join('\\n');
              if (node.dataset.key === key) continue;
              node.dataset.key = key;
              const text = node.firstChild;
              if (chip.state === 'card') text.textContent = '';
              else if (chip.state === 'reading') text.textContent = 'Reading…';
              else if (chip.state === 'failed') text.textContent = 'Could not read this';
              else if (!chip.latex.trim()) text.textContent = 'Nothing found';
              else katex.render(chip.latex, text, { throwOnError: false, strict: false });
              writeMath(node.lastChild, chip.hint);
            }
            document.body.offsetWidth;  // lays out the maths, which starts loading its fonts
            await document.fonts.ready;
            const sizes = {};
            for (const [id, node] of nodes) {
              const text = node.firstChild, hint = node.lastChild;
              // A formula moves to the next line in one piece, unless it is longer than a line.
              hint.classList.remove('long');
              if (hint.scrollWidth > hint.clientWidth) hint.classList.add('long');
              text.style.fontSize = '';
              const note = /noted/.test(node.className) ? 23 : 0, width = text.getBoundingClientRect().width - note;
              const sign = look !== 'paper' && /correct|wrong|incomplete|misread/.test(node.className) ? 24 : 0;
              const room = node.clientWidth - 20 - sign - note;
              if (width > room) text.style.fontSize = Math.max(0.6, room / width) + 'em';
              const box = node.getBoundingClientRect();
              sizes[id] = [Math.ceil(box.width), Math.ceil(box.height)];
            }
            place(lastPositions);  // The positions may have come before the chips existed.
            return sizes;
          }
          function place(positions) {
            lastPositions = positions;
            for (const [id, node] of nodes) {
              const at = positions[id];
              node.style.visibility = at ? 'visible' : 'hidden';
              if (at) node.style.transform = `translate(${at[0]}px, ${at[1]}px)`;
            }
          }
        </script>
        </body>
        </html>
        """
    }
}

/// Finger taps on chips and marked lines, recognised on the canvas itself. Pencil touches are never looked at, and a
/// finger that starts there and moves still draws.
struct ChipTapCatcher: UIViewRepresentable {
    let canvas: PencilCanvasController
    /// Where each equation can be tapped. The first one that fits counts.
    let targets: [(id: UInt64, frame: CGRect)]
    let onTap: (UInt64) -> Void

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> UIView {
        let view = UIView()
        view.isUserInteractionEnabled = false
        return view
    }

    func updateUIView(_ uiView: UIView, context: Context) {
        context.coordinator.controller = canvas
        context.coordinator.targets = targets
        context.coordinator.onTap = onTap
        if let canvasView = canvas.canvasView { context.coordinator.attach(to: canvasView) }
    }

    static func dismantleUIView(_ uiView: UIView, coordinator: Coordinator) { coordinator.detach() }

    @MainActor
    final class Coordinator: NSObject, UIGestureRecognizerDelegate {
        weak var controller: PencilCanvasController?
        var targets: [(id: UInt64, frame: CGRect)] = []
        var onTap: (UInt64) -> Void = { _ in }
        private lazy var tap: UITapGestureRecognizer = {
            let tap = UITapGestureRecognizer(target: self, action: #selector(tapped))
            tap.allowedTouchTypes = [UITouch.TouchType.direct.rawValue as NSNumber]
            tap.delegate = self
            return tap
        }()

        func attach(to canvasView: PKCanvasView) {
            guard tap.view !== canvasView else { return }
            detach()
            canvasView.addGestureRecognizer(tap)
            // Otherwise the tap would leave a dot.
            canvasView.drawingGestureRecognizer.require(toFail: tap)
        }

        func detach() { tap.view?.removeGestureRecognizer(tap) }

        private func equation(at point: CGPoint) -> UInt64? { targets.first { $0.frame.contains(point) }?.id }

        func gestureRecognizer(_ recognizer: UIGestureRecognizer, shouldReceive touch: UITouch) -> Bool {
            guard equation(at: touch.location(in: recognizer.view)) != nil else { return false }
            controller?.fingerLandedOnTarget()
            return true
        }

        @objc private func tapped() {
            if let id = equation(at: tap.location(in: tap.view)) { onTap(id) }
        }
    }
}
