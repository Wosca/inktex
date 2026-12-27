import Foundation

/// Lines that only say how it goes on, so that the next one follows from the one above them.
extension Labels {
    private static let marks: Set<String> = [
        "\\Rightarrow", "\\Leftrightarrow", "\\rightarrow", "\\leftrightarrow", "\\therefore", "\\downarrow", "\\Downarrow", "\\uparrow", "\\Uparrow", "\\updownarrow", "\\Updownarrow", "\\searrow", "\\swarrow", "\\hookrightarrow", "\\mapsto", "\\vdots", "\\ldots", "\\cdots", "\\quad",
        "?", "!", ".", ",", ":", ";", "\\star", "\\ast", "\\bullet",
    ]
    private static let operations: Set<String> = ["+", "-", "\\cdot", "\\times", "\\div", "/", ":"]

    /// `\Downarrow`, `\text{subtract 3 from both sides}`, and `-3` or `:2` below an equation.
    static func isAside(_ tokens: [String], hasEquation: Bool) -> Bool {
        if hasEquation && (isDoubled(tokens) || isSumAndProduct(tokens)) || isMeaning(tokens) { return true }
        guard let first = tokens.first, !tokens.contains(where: { Relation(rawValue: $0) != nil || $0 == "\\in" }) else { return false }
        if tokens.allSatisfy(marks.contains) { return true }
        if hasEquation, isOperation(["|", "\\vert", "\\mid", "\\Vert", "\\|"].contains(first) ? tokens.dropFirst() : tokens[...]) { return true }
        if first.first == "\"" {
            let words = tokens.filter { $0.first == "\"" }.map { String($0.dropFirst()) }
            guard tokens.count - words.count < 5, words.allSatisfy(says) else { return false }
            let isBare = words.count == tokens.count
            // \text{Simplify }6x+9 is a task. \text{Factor }2 and \text{expand }2(x+3) below an equation are notes.
            if !hasEquation, words.count == 1, Words.posesExpression(words[0]), tokens.count > 2, tokens[1] == ":" || tokens[2...].contains(where: { operations.contains($0) || ["^", "(", "/"].contains($0) }) || tokens[1] == "\\frac" { return false }
            // \text{so }23 and \text{answer }23 are results.
            func isResult(_ text: String) -> Bool { Words.conclusions.contains(text) || Words.fillers.contains(text) || text.split(separator: " ").contains { Words.results.contains(String($0)) } }
            return words.contains { !Words.beforeNumbers.contains($0) && (isBare || !isResult($0)) }
        }
        // The recogniser writes "subtract 3" letter by letter.
        guard tokens.count > 4, tokens.allSatisfy({ ExpressionParser.isLetter($0) || ExpressionParser.isNumber($0) }) else { return false }
        let text = tokens.joined().lowercased()
        return ["subtract", "divide", "dividing", "multiply", "bothsides", "expand", "simplify", "collectlike", "rearrange"].contains { text.hasPrefix($0) }
    }

    /// `x = \text{number of days}` says what a letter stands for.
    private static func isMeaning(_ tokens: [String]) -> Bool {
        guard tokens.count > 2, ExpressionParser.isLetter(tokens[0]), ["=", ":"].contains(tokens[1]) else { return false }
        return tokens[2...].allSatisfy { $0.first == "\"" && Words.role(String($0.dropFirst())) == .unknown && Words.calculus(String($0.dropFirst())) == nil && !Remarks.refuses(String($0.dropFirst())) }
    }

    /// `\text{sum }4, \text{ product }-21` next to an equation: what the two numbers have to do.
    private static func isSumAndProduct(_ tokens: [String]) -> Bool {
        let names = ["sum", "product", "summe", "produkt", "somme", "produit", "suma", "producto", "somma", "prodotto", "add", "adds", "multiply", "multiplies"], others = ["is", "to", "of", "the", "and", "=", "und", "ist", "et", "y", "e"]
        let words = tokens.filter { $0.first == "\"" }.flatMap { $0.dropFirst().lowercased().split { !$0.isLetter }.map(String.init) }
        return words.contains(where: names.contains) && words.allSatisfy { names.contains($0) || others.contains($0) } && tokens.allSatisfy { $0.first == "\"" || ExpressionParser.isNumber($0) || ["=", ":", ",", ";", "-", "+", "\\quad"].contains($0) }
    }

    private static func says(_ text: String) -> Bool {
        if Words.conclusions.contains(text) || Words.beforeNumbers.contains(text) || Words.isArithmetic(text) { return true }
        guard Words.calculus(text) == nil, !Remarks.refuses(text), RootCount(text) == nil else { return false }
        return [.operation, .remark].contains(Words.role(text))
    }

    /// The same operation below both sides: `+3 \quad +3`, `+3 = +3`
    static func isDoubled(_ tokens: [String]) -> Bool {
        let parts = tokens.filter { $0 != "\\quad" && $0 != "=" }, half = parts.count / 2
        return half > 1 && parts.count % 2 == 0 && parts[..<half] == parts[half...] && isOperation(parts[..<half])
    }

    /// One sign with a number or a term behind it.
    private static func isOperation(_ tokens: ArraySlice<String>) -> Bool {
        guard let first = tokens.first, operations.contains(first), (2...6).contains(tokens.count) else { return false }
        return tokens.dropFirst().allSatisfy { ExpressionParser.isNumber($0) || ExpressionParser.isName($0) || ["^", "{", "}"].contains($0) }
    }
}
