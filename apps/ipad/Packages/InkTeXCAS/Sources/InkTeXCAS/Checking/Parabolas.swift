import Foundation

/// `\text{axis of symmetry: }x = 2` and `\text{minimum value: }-1` for the only parabola of the page
extension Judge {
    func featureOfParabola(_ latex: String, _ before: Derivation) -> Finding? {
        let isLoose = before.scope.functions.isEmpty && before.graphs.count == 1
        guard latex.count < 70, latex.contains("\\text{"), isLoose || before.scope.functions.count == 1, let function = isLoose ? Scope.Function(parameters: ["x"], body: before.graphs[0]) : before.scope.functions.first?.value,
              function.parameters.count == 1, case let x = function.parameter, function.body.variables == [x], !function.body.hasUnknownFunction else { return nil }
        let pieces = latex.replacingOccurrences(of: "\\ ", with: " ").components(separatedBy: CharacterSet(charactersIn: "{}"))
        guard pieces.count == 3, pieces[0].hasSuffix("\\text") else { return nil }
        let words = (pieces[0].replacingOccurrences(of: "\\text", with: "") + pieces[1]).lowercased().filter(\.isLetter), rest = pieces[2].filter { !" :".contains($0) }
        func f(_ place: Double) -> Double { function.body.number([x: place]) }
        let a = (f(1) + f(-1)) / 2 - f(0), b = (f(1) - f(-1)) / 2, c = f(0)
        guard a.isFinite, abs(a) > 1e-9, [2, -3.5].allSatisfy({ abs(f($0) - (a * $0 * $0 + b * $0 + c)) < 1e-9 * max(1, abs(f($0))) }) else { return nil }
        func value(_ text: String) -> Double? {
            var seen: Reading = []
            guard let e = Lexer.tokens(text).flatMap({ try? ExpressionParser.parse($0, seen: &seen) }), e.variables.isEmpty, !e.hasPlusMinus, !e.isComplex, e.number().isFinite else { return nil }
            return e.number()
        }
        let place = -b / (2 * a), top = f(place), unit = rest.contains(".") ? 0.006 : 1e-9
        if ["axisofsymmetry", "axisofsymmetryis", "lineofsymmetry", "symmetrieachse", "symmetrieachsebei"].contains(words) {
            guard rest.hasPrefix(x + "="), let own = value(String(rest.dropFirst(x.count + 1))) else { return nil }
            if abs(own - place) <= unit * max(1, abs(place)) { return .correct() }
            return .wrong(Mistake(.coordinates, "The axis goes through the vertex. Left and right of $\(rest)$ the heights of the graph are not the same.", weight: 6))
        }
        let isLow = ["minimumvalue", "minimumvalueis", "minvalue", "minimalerwert", "kleinsterwert", "kleinsterfunktionswert"].contains(words), isHigh = ["maximumvalue", "maximumvalueis", "maxvalue", "maximalerwert", "größterwert", "größterfunktionswert"].contains(words)
        guard isLow || isHigh, let own = value(rest.hasPrefix("y=") ? String(rest.dropFirst(2)) : rest) else { return nil }
        if isLow != (a > 0) { return .wrong(Mistake(.coordinates, "This parabola opens \(a > 0 ? "upwards, so it has a lowest value and no highest" : "downwards, so it has a highest value and no lowest") one.", weight: 6)) }
        if abs(own - top) <= unit * max(1, abs(top)) { return .correct() }
        return abs(own - place) <= unit * max(1, abs(place)) ? .wrong(Mistake(.coordinates, "This is the place where it happens. The value is the height of the graph there: put it into the function.", weight: 6)) : nil
    }
}
