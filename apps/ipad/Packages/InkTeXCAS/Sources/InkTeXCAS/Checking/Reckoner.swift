import Foundation

/// Works out plain calculations such as `a+b\cdot(c-d):2` whose numbers have a form of their own: `1011_{2}`, `30^{\circ}15'`.
struct Reckoner {
    struct Value {
        var amount: Double
        /// 1 for an angle, 0 for a plain number.
        var power = 0
        /// Half a step of the last digit, for decimals.
        var step = 0.0
    }

    struct Side {
        var value: Value
        var range: Range<Int>
        /// Where its numbers of the special form start.
        var places: [Int]
        var isCalculation: Bool
    }

    /// The number of the special form that starts at a place, and where it ends.
    typealias Numeral = ([String], Int) -> (value: Value, end: Int)?

    private let tokens: [String]
    private let numeral: Numeral
    private var at: Int
    private var places: [Int] = []
    private var isCalculation = false

    /// Everything between the signs `=`, `\approx` and arrows; `nil` if something stands there that is no plain calculation.
    static func sides(_ tokens: [String], from start: Int = 0, _ numeral: @escaping Numeral) -> (all: [Side], signs: [String])? {
        var reader = Reckoner(tokens: tokens, numeral: numeral, at: start), all: [Side] = [], signs: [String] = []
        while true {
            guard let side = reader.side() else { return nil }
            all.append(side)
            guard reader.at < tokens.count else { return (all, signs) }
            guard ["=", "\\approx", "\\Rightarrow", "\\rightarrow"].contains(tokens[reader.at]) else { return nil }
            signs.append(tokens[reader.at])
            reader.at += 1
        }
    }

    private init(tokens: [String], numeral: @escaping Numeral, at: Int) { (self.tokens, self.numeral, self.at) = (tokens, numeral, at) }

    private mutating func side() -> Side? {
        let start = at
        (places, isCalculation) = ([], false)
        return sum().map { Side(value: $0, range: start..<at, places: places, isCalculation: isCalculation) }
    }

    /// Goes past one of these signs.
    private mutating func take(_ signs: Set<String>) -> String? {
        guard at < tokens.count, signs.contains(tokens[at]) else { return nil }
        at += 1
        return tokens[at - 1]
    }

    private mutating func sum() -> Value? {
        let isNegative = take(["-"]) != nil
        guard var result = product() else { return nil }
        if isNegative { result.amount.negate() }
        while let sign = take(["+", "-"]) {
            isCalculation = true
            guard let next = product(), next.power == result.power else { return nil }
            result.amount += sign == "+" ? next.amount : -next.amount
            result.step += next.step
        }
        return result
    }

    private mutating func product() -> Value? {
        guard var result = factor() else { return nil }
        while let sign = take(["\\cdot", "\\times", ":", "\\div", "/"]) {
            isCalculation = true
            guard let next = factor() else { return nil }
            if ["\\cdot", "\\times"].contains(sign) {
                result = Value(amount: result.amount * next.amount, power: result.power + next.power, step: result.step * abs(next.amount) + next.step * abs(result.amount))
            } else {
                guard let ratio = Self.ratio(result, next) else { return nil }
                result = ratio
            }
        }
        return (0...1).contains(result.power) ? result : nil
    }

    private static func ratio(_ a: Value, _ b: Value) -> Value? {
        guard b.amount != 0 else { return nil }
        return Value(amount: a.amount / b.amount, power: a.power - b.power, step: (a.step + b.step * abs(a.amount / b.amount)) / abs(b.amount))
    }

    private mutating func factor() -> Value? {
        guard at < tokens.count else { return nil }
        if let (value, end) = numeral(tokens, at) {
            places.append(at)
            at = end
            return value
        }
        if take(["("]) != nil {
            guard let value = sum(), take([")"]) != nil else { return nil }
            return value
        }
        if take(["\\frac"]) != nil {
            isCalculation = true
            guard let top = group(), let bottom = group() else { return nil }
            return Self.ratio(top, bottom)
        }
        guard let number = Self.number(tokens[at]) else { return nil }
        at += 1
        guard take(["^"]) != nil else { return number }
        let isGroup = take(["{"]) != nil
        guard at < tokens.count, let n = Int(tokens[at]), (0..<40).contains(n) else { return nil }
        at += 1
        guard !isGroup || take(["}"]) != nil else { return nil }
        isCalculation = true
        return Value(amount: pow(number.amount, Double(n)))
    }

    private mutating func group() -> Value? {
        guard take(["{"]) != nil else {
            defer { at += 1 }
            return at < tokens.count ? Self.number(tokens[at]) : nil
        }
        guard let value = sum(), take(["}"]) != nil else { return nil }
        return value
    }

    /// `12`, `0.5`, `0,5`
    static func number(_ token: String) -> Value? {
        guard token.utf8.first.map({ (46...57).contains($0) }) == true, token.utf8.count < 16 else { return nil }
        let plain = token.replacingOccurrences(of: "{,}", with: ".").replacingOccurrences(of: ",", with: ".")
        guard let value = Double(plain) else { return nil }
        let places = plain.firstIndex(of: ".").map { plain.distance(from: $0, to: plain.endIndex) - 1 } ?? 0
        return Value(amount: value, step: places > 0 ? 0.5 * pow(10, -Double(places)) : 0)
    }
}
