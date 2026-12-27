import Foundation

/// The same temperature in two units: `25^{\circ}\text{C} = 298\text{ K}`, `20^{\circ}\text{C} = 68^{\circ}\text{F}`.
enum Temperatures {
    private struct Temperature {
        var value: Double, step: Double
        /// `C`, `F` or `K`
        var unit: String
    }

    /// `nil` unless every side of the line is a temperature, and there are different units.
    static func judge(_ latex: String) -> Finding? {
        guard latex.utf8.contains(61) || latex.contains("approx"), latex.contains("circ") || latex.contains("degree") || latex.contains("°"), latex.contains("K") || latex.contains("F"), latex.utf8.count < 120, let raw = Lexer.raw(latex) else { return nil }
        let tokens = raw.filter { $0 != "\\quad" }
        guard var at = tokens.firstIndex(where: { $0 == "=" || $0 == "\\approx" }), tokens[0] != "\\Delta" else { return nil }
        // T = 25^{\circ}\text{C} = 298\text{ K}
        at = ExpressionParser.isName(tokens[0]) ? at + 1 : 0
        var sides: [Temperature] = []
        while true {
            guard let (next, end) = temperature(tokens, at) else { return nil }
            sides.append(next)
            guard end < tokens.count else { break }
            guard tokens[end] == "=" || tokens[end] == "\\approx" else { return nil }
            at = end + 1
        }
        guard Set(sides.map(\.unit)).count > 1 else { return nil }
        for (a, b) in zip(sides, sides.dropFirst()) where !fits(a, b) {
            // A change of 20^{\circ}\text{C} is one of 20\text{ K}.
            guard abs(a.value - b.value) > 1e-9, let rule = rule(from: a.unit, to: b.unit) else { return .silent }
            return .wrong(Mistake(.units, rule, weight: 6), correction: nil)
        }
        return .correct()
    }

    /// `25^{\circ}\text{C}`, also with the first step: `25^{\circ}\text{C}+273`
    private static func temperature(_ tokens: [String], _ start: Int) -> (Temperature, Int)? {
        var i = start
        let isNegative = i < tokens.count && tokens[i] == "-"
        if isNegative { i += 1 }
        guard i < tokens.count, let number = Reckoner.number(tokens[i]), let (unit, end) = unit(tokens, i + 1) else { return nil }
        var result = Temperature(value: isNegative ? -number.amount : number.amount, step: number.step, unit: unit)
        guard end + 1 < tokens.count, ["+", "-"].contains(tokens[end]), let offset = Reckoner.number(tokens[end + 1])?.amount, [273, 273.15].contains(offset), unit == (tokens[end] == "+" ? "C" : "K") else { return (result, end) }
        result.value += tokens[end] == "+" ? offset : -offset
        result.unit = unit == "C" ? "K" : "C"
        return (result, tokens.count > end + 2 && UnitReader.isUnit(tokens[end + 2]) ? end + 3 : end + 2)
    }

    private static func unit(_ tokens: [String], _ start: Int) -> (String, Int)? {
        guard start < tokens.count else { return nil }
        for degree in [["^", "{", "\\circ", "}"], ["^", "\\circ"], ["\\degree"], ["\\circ"], ["\\unit{\\degree}"]] where tokens[start...].starts(with: degree) {
            guard case let i = start + degree.count, i < tokens.count, case let name = tokens[i].filter(\.isUppercase), ["C", "F"].contains(name), tokens[i] == name || UnitReader.isUnit(tokens[i]) else { return nil }
            return (name, i + 1)
        }
        return ["K", "\\unit{K}"].contains(tokens[start]) ? ("K", start + 1) : nil
    }

    private static func fits(_ a: Temperature, _ b: Temperature) -> Bool {
        if a.unit == b.unit { return abs(a.value - b.value) <= b.step + 1e-9 }
        let isFahrenheit = a.unit == "F" || b.unit == "F"
        /// The value in degrees Celsius, and how far it may be rounded. Whole numbers are rounded if the other one has places, and between Celsius and Fahrenheit.
        func celsius(_ t: Temperature, _ offset: Double, other: Temperature) -> (Double, Double) {
            let step = t.step == 0 && (isFahrenheit || other.step > 0) ? 0.5 : t.step
            return t.unit == "F" ? ((t.value - 32) / 1.8, step / 1.8) : (t.unit == "K" ? t.value - offset : t.value, step)
        }
        return [273, 273.15, 273.2].contains { offset in
            let (x, p) = celsius(a, offset, other: b), (y, q) = celsius(b, offset, other: a)
            return abs(x - y) <= max(p, q) + 1e-9
        }
    }

    private static func rule(from a: String, to b: String) -> String? {
        switch a + b {
        case "CK": return "From degrees Celsius to kelvin you add $273$."
        case "KC": return "From kelvin to degrees Celsius you subtract $273$."
        case "CF": return "From degrees Celsius to degrees Fahrenheit you multiply by $\\frac{9}{5}$ first and then add $32$."
        case "FC": return "From degrees Fahrenheit to degrees Celsius you subtract $32$ first and then multiply by $\\frac{5}{9}$."
        default: return nil
        }
    }
}
