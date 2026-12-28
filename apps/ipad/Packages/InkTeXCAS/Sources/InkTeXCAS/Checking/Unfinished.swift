import Foundation

/// Lines that end with a word or sign after which something has to follow: `x = 2\text{ or}`, `x_{1} = 2,`, `x > 2 \vee`.
extension StepChecker {
    /// What is missing in the last line may be what the student writes next, so nothing is said about it yet.
    func withhold(_ marks: inout [CheckMark?], _ path: [Node]) {
        guard let last = path.lastIndex(where: { node in node.isRead && node.line.map { line in ["=", "<", ">", "\\in", "\\le", "\\ge"].contains(where: line.latex.contains) } == true }), marks[last]?.level == .incomplete, let line = path[last].line, Self.isUnfinished(line.latex) else { return }
        marks[last] = nil
    }

    static func isUnfinished(_ latex: String) -> Bool {
        var text = Substring(latex)
        while let space = [" ", "\\", "~", "\\quad", "\\,", "\\;"].first(where: text.hasSuffix) { text.removeLast(space.count) }
        if text.hasSuffix(",") || text.hasSuffix(";") { return true }
        guard let last = Lexer.raw(latex)?.last else { return false }
        return last == "\\vee" || last == "\\lor" || last.first == "\"" && (Words.or.contains(String(last.dropFirst())) || Words.and.contains(String(last.dropFirst())))
    }
}
