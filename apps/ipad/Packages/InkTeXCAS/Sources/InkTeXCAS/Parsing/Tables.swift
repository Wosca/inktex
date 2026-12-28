import Foundation

/// A matrix in a row reduction, and what stands in front of it.
struct Table: Equatable, Sendable {
    enum Join: Sendable { case start, equal, arrow }
    var rows: [[Expr]]
    var join: Join
    /// `A = ...`
    var name: String?

    var matrix: Expr { .matrix(rows) }
}

/// Reads lines that consist of matrices: `\begin{pmatrix}...\end{pmatrix} \sim \begin{pmatrix}...\end{pmatrix}`, with bars and notes about rows.
enum Tables {
    private static let environments: Set<String> = ["\\begin{pmatrix}", "\\begin{bmatrix}", "\\begin{matrix}", "\\begin{array}", "\\begin{smallmatrix}", "\\begin{psmallmatrix}"]
    private static let arrows: Set<String> = ["\\sim", "\\rightarrow", "\\xrightarrow", "\\leftrightarrow", "\\xleftrightarrow", "\\Rightarrow", "\\Leftrightarrow", "\\leadsto", "\\rightsquigarrow", "\\approx", "\\equiv"]
    private static let bars: Set<String> = ["|", "\\mid", "\\vert", "\\middle", "\\vline"]

    static func isPossible(_ tokens: [String]) -> Bool { tokens.contains(where: environments.contains) }

    /// `nil` if there is anything else on the line.
    static func parse(_ tokens: [String], context: NameContext, reading: Reading) -> [Table]? {
        var result: [Table] = [], i = 0, isFirst = true, hasName = false
        var name: String?
        if let end = tokens.firstIndex(of: "="), let label = label(tokens[..<end]) {
            (i, hasName, name) = (end + 1, true, label.name)
        }
        while let begin = tokens[i...].firstIndex(where: environments.contains) {
            guard let end = close(tokens, begin) else { return nil }
            let between = tokens[i..<begin].filter { !["(", ")", "[", "]", "\\{", "\\}"].contains($0) }
            i = end + 1
            // The part behind the bar in a pair of brackets of its own
            if !isFirst, between.count == 1, bars.contains(between[0]), let more = cells(tokens, begin, end, context, reading), more.count == result[result.count - 1].rows.count {
                result[result.count - 1].rows = zip(result[result.count - 1].rows, more).map { $0 + $1 }
                continue
            }
            let join = between.first { arrows.contains($0) || $0 == "=" }
            guard isNote(between.filter { $0 != join }) else { return nil }
            // Notes about the rows, set as a column
            if !isFirst, join == nil {
                guard isColumnOfNotes(tokens[begin...end]) else { return nil }
                continue
            }
            if hasName, isFirst, join != nil { return nil }
            guard let rows = cells(tokens, begin, end, context, reading), rows.count > 1, rows[0].count > 1 else { return nil }
            result.append(Table(rows: rows, join: join == nil ? .start : join == "=" ? .equal : .arrow, name: isFirst ? name : nil))
            isFirst = false
        }
        guard !result.isEmpty, isNote(tokens[i...].filter { !["(", ")", "[", "]"].contains($0) && !bars.contains($0) }) else { return nil }
        return result
    }

    /// `A`, `(A|b)` or `[A \mid I]`
    private static func label(_ tokens: ArraySlice<String>) -> (name: String?, Bool)? {
        if tokens.count == 1, let name = tokens.first, ExpressionParser.isName(name) { return (name, true) }
        guard let first = tokens.first, let last = tokens.last, (first == "(" && last == ")") || (first == "[" && last == "]"), tokens.contains(where: bars.contains), tokens.count < 7, tokens.dropFirst().dropLast().allSatisfy({ bars.contains($0) || ExpressionParser.isName($0) }) else { return nil }
        return (nil, true)
    }

    private static func close(_ tokens: [String], _ begin: Int) -> Int? {
        var depth = 0
        for i in begin..<tokens.count {
            if tokens[i].hasPrefix("\\begin{") { depth += 1 }
            if tokens[i].hasPrefix("\\end{") { depth -= 1 }
            if depth == 0 { return i }
        }
        return nil
    }

    /// `R_{2}-3R_{1}`, `II-3\cdot I` or `:2`: numbers, signs and names of rows.
    private static func isNote(_ tokens: some Collection<String>) -> Bool {
        if tokens.isEmpty { return true }
        let marks: Set<String> = ["+", "-", "\\cdot", "\\times", "/", ":", "_", "{", "}", ",", ";", "\\frac", "\\quad", "\\leftrightarrow", "\\rightarrow", "\\Leftrightarrow", "\\prime", "\\\\", "^", "\\cdots", "\\ldots"], names: Set<String> = ["R", "r", "Z", "L", "I", "V", "X", "G", "F"]
        return tokens.allSatisfy { marks.contains($0) || names.contains($0) || bars.contains($0) || $0.first == "\"" || ExpressionParser.isNumber($0) } && (tokens.contains { names.contains($0) || $0.first == "\"" || bars.contains($0) || $0 == ":" || $0 == "\\quad" })
    }

    private static func isColumnOfNotes(_ tokens: ArraySlice<String>) -> Bool { isNote(tokens.dropFirst().dropLast().filter { $0 != "&" }) }

    private static func cells(_ tokens: [String], _ begin: Int, _ end: Int, _ context: NameContext, _ reading: Reading) -> [[Expr]]? {
        var rows: [[[String]]] = [[[]]], depth = 0
        func isAtEnd(_ i: Int) -> Bool { i + 1 == end || tokens[i + 1] == "\\\\" }
        for i in (begin + 1)..<end {
            let token = tokens[i]
            if ExpressionParser.opening.contains(token) { depth += 1 }
            if ExpressionParser.closing.contains(token) { depth -= 1 }
            if depth == 0, token == "\\\\" {
                if isAtEnd(i) || i + 1 == end { continue }
                rows.append([[]])
            } else if token == "&" || depth == 0 && bars.contains(token) {
                // The bar may stand in a column of its own.
                if rows[rows.count - 1].last!.isEmpty, token == "&" ? bars.contains(tokens[i - 1]) : true { continue }
                if token != "&", isAtEnd(i) || tokens[i + 1] == "&" { continue }
                rows[rows.count - 1].append([])
            } else if token != "\\hline" { rows[rows.count - 1][rows[rows.count - 1].count - 1].append(token) }
        }
        guard let width = rows.first?.count, rows.count <= 6, width <= 12, rows.allSatisfy({ $0.count == width }) else { return nil }
        var seen: Reading = [], result: [[Expr]] = []
        for row in rows {
            var all: [Expr] = []
            for cell in row {
                guard let e = try? ExpressionParser.parse(cell, context: context, reading: reading, seen: &seen) else { return nil }
                all.append(e)
            }
            result.append(all)
        }
        return result
    }
}
