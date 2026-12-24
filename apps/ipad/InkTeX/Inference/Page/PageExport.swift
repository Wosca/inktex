import Foundation

/// Writes a page as LaTeX or Markdown: its objects from top to bottom and left to right, then how they relate.
enum PageExport {
    enum Format: String, CaseIterable, Sendable {
        case latex, markdown

        var title: String { self == .latex ? "LaTeX" : "Markdown" }
        var fileExtension: String { self == .latex ? "tex" : "md" }
    }

    /// No model here transcribes prose, so it only gets a marker.
    static let textMarker = "[handwritten text]"
    static let unreadMarker = "[equation not read]"
    static let drawingMarker = "[drawing]"

    static func text(_ content: PageContent, as format: Format) -> String {
        guard !content.objects.isEmpty else { return "" }
        let page = Page(content)
        var parts: [String] = []
        for index in page.order where page.parent[index] == nil { parts += page.blocks(index, format) }
        let lines = page.relationLines(format)
        if !lines.isEmpty {
            parts.append(format == .latex ? "\\paragraph{Connections}" : "**Connections**")
            parts.append(format == .latex
                ? (["\\begin{itemize}"] + lines.map { "  \\item \($0)" } + ["\\end{itemize}"]).joined(separator: "\n")
                : lines.map { "- \($0)" }.joined(separator: "\n"))
        }
        return parts.joined(separator: "\n\n") + "\n"
    }

    /// `text(_:as: .latex)` as a file that compiles on its own.
    static func latexDocument(_ content: PageContent) -> String {
        """
        \\documentclass{article}
        \\usepackage{amsmath,amssymb,mathrsfs}
        \\begin{document}

        \(text(content, as: .latex))
        \\end{document}

        """
    }

    /// Reading order: rows from top to bottom, and left to right within a row. Two objects share a row if the
    /// middle of each lies within the height of the other, so a tall drawing does not pull in all lines beside it.
    static func readingOrder(_ objects: [PageObject]) -> [Int] {
        var rest = objects.indices.sorted { objects[$0].bounds.minY < objects[$1].bounds.minY }
        var order: [Int] = []
        while let first = rest.first {
            let a = objects[first].bounds
            let row = rest.filter { index in
                let b = objects[index].bounds
                return index == first || (a.minY...a.maxY).contains(b.midY) && (b.minY...b.maxY).contains(a.midY)
            }
            order += row.sorted { objects[$0].bounds.minX < objects[$1].bounds.minX }
            rest.removeAll(where: row.contains)
        }
        return order
    }
}

private struct Page {
    let content: PageContent
    let order: [Int]
    /// The smallest box around an object.
    private(set) var parent: [Int: Int] = [:]
    /// "Box 1", "Drawing 2": numbers in reading order.
    private var names: [Int: String] = [:]

    init(_ content: PageContent) {
        self.content = content
        order = PageExport.readingOrder(content.objects)
        func area(_ index: Int) -> CGFloat { content.objects[index].bounds.width * content.objects[index].bounds.height }
        // Requiring a larger parent keeps two boxes from containing each other.
        // Only boxes print what they contain, so no other object may be a parent.
        for relation in content.relations where relation.kind == .encloses
            && content.objects[relation.from].kind == .box && area(relation.from) > area(relation.to) {
            if let known = parent[relation.to], area(known) <= area(relation.from) { continue }
            parent[relation.to] = relation.from
        }
        var boxes = 0, drawings = 0
        for index in order {
            switch content.objects[index].kind {
            case .box: boxes += 1; names[index] = "Box \(boxes)"
            case .drawing: drawings += 1; names[index] = "Drawing \(drawings)"
            default: break
            }
        }
    }

    /// The object as paragraphs. Arrows and marks only appear in the relation lines.
    func blocks(_ index: Int, _ format: PageExport.Format) -> [String] {
        let object = content.objects[index]
        switch object.kind {
        case .equation:
            guard let latex = tidy(object.latex) else { return [marker(PageExport.unreadMarker, format)] }
            return [format == .latex ? "\\[\n\(latex)\n\\]" : "$$\n\(latex)\n$$"]
        case .text: return [marker(PageExport.textMarker, format)]
        case .drawing: return ["\(names[index] ?? ""): \(marker(PageExport.drawingMarker, format))"]
        case .box:
            let title = names[index] ?? ""
            return [format == .latex ? "\\paragraph{\(title)}" : "**\(title)**"] + inside(index).flatMap { blocks($0, format) }
        case .arrow, .mark: return []
        }
    }

    func relationLines(_ format: PageExport.Format) -> [String] {
        let arrow = format == .latex ? "$\\rightarrow$" : "->"
        var lines: [String] = []
        for index in order where content.objects[index].kind == .arrow {
            func ends(_ kind: PageRelationKind) -> [String] {
                let found = content.relations.filter { $0.from == index && $0.kind == kind }.map { name($0.to, format) }
                return found.isEmpty ? ["?"] : found
            }
            let sources = ends(.pointsFrom), targets = ends(.pointsTo)
            guard sources != ["?"] || targets != ["?"] else { continue }
            let labels = content.relations.filter { $0.to == index && $0.kind == .labels }.map { name($0.from, format) }
            let suffix = labels.isEmpty ? "" : " (label: \(labels.joined(separator: ", ")))"
            for source in sources { lines += targets.map { "\(source) \(arrow) \($0)\(suffix)" } }
        }
        for relation in content.relations {
            let from = name(relation.from, format), to = name(relation.to, format)
            switch relation.kind {
            case .nextStep: lines.append("Next step: \(from) \(arrow) \(to)")
            case .underlines: lines.append("Underlined: \(to)")
            case .strikes: lines.append("Struck out: \(to)")
            case .sideScratchOf: lines.append("Side note: \(from) \(arrow) \(to)")
            case .labels where content.objects[relation.to].kind != .arrow: lines.append("Label: \(from) \(arrow) \(to)")
            case .labels, .pointsFrom, .pointsTo, .encloses: break
            }
        }
        return lines
    }

    private func inside(_ box: Int) -> [Int] { order.filter { parent[$0] == box } }

    /// A short name for use within a sentence.
    private func name(_ index: Int, _ format: PageExport.Format) -> String {
        let object = content.objects[index]
        switch object.kind {
        case .equation:
            // On one line, or it would end the list item.
            return tidy(object.latex).map { "$\($0.replacingOccurrences(of: "\n", with: " "))$" }
                ?? marker(PageExport.unreadMarker, format)
        case .text: return marker(PageExport.textMarker, format)
        case .drawing: return names[index] ?? ""
        case .box:
            let contents = inside(index).filter { ![.arrow, .mark].contains(content.objects[$0].kind) }.map { name($0, format) }
            return (names[index] ?? "") + (contents.isEmpty ? "" : " (\(contents.joined(separator: ", ")))")
        case .arrow: return "an arrow"
        case .mark: return "a mark"
        }
    }

    /// LaTeX does not allow blank lines in maths.
    private func tidy(_ latex: String?) -> String? {
        let lines = (latex ?? "").split(whereSeparator: \.isNewline).filter { !$0.allSatisfy(\.isWhitespace) }
        return lines.isEmpty ? nil : lines.joined(separator: "\n")
    }

    /// Braces keep `\item` and `\\` from taking the bracket as an argument.
    private func marker(_ text: String, _ format: PageExport.Format) -> String {
        format == .latex ? "\\textit{\(text)}" : text
    }
}
