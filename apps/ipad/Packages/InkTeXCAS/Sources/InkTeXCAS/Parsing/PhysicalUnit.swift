import Foundation

/// A unit of measurement: `cm`, `km/h`, `ms^{-2}`.
struct PhysicalUnit: Hashable, Sendable {
    /// Powers of metre, kilogram, second, ampere, kelvin, mole, foot, pound, degree Celsius, electronvolt, dollar, euro, month and Swiss franc.
    var powers: [Int]
    /// The size in these units.
    var scale: Rational
    /// LaTeX with the space in front: `\text{ km/h}`.
    var latex: String

    static let count = 14
    static let none = PhysicalUnit(powers: Array(repeating: 0, count: count), scale: .one, latex: "")

    /// A length, an area, a volume, a mass or a time: nothing that is negative as a rule.
    var isSize: Bool {
        let own = powers.indices.filter { powers[$0] != 0 }
        return own.count == 1 && powers[own[0]] > 0 && [0, 1, 2, 6, 7, 12].contains(own[0])
    }

    func raised(to n: Int) -> PhysicalUnit { PhysicalUnit(powers: powers.map { $0 * n }, scale: scale.raised(to: n) ?? .one, latex: latex) }
    /// `km` and `h` in `\frac{\text{km}}{\text{h}}`
    var parts: [PhysicalUnit] {
        latex.replacingOccurrences(of: "\\text", with: "").split { !$0.isLetter }.compactMap { word in
            Self.atoms[String(word)].map { PhysicalUnit(powers: $0.powers, scale: $0.scale, latex: "\\text{ \(word)}") }
        }
    }

    func times(_ other: PhysicalUnit) -> PhysicalUnit { PhysicalUnit(powers: zip(powers, other.powers).map(+), scale: scale * other.scale, latex: latex) }
}

// MARK: - The table

extension PhysicalUnit {
    /// Units by the letters they are written with.
    static let atoms: [String: PhysicalUnit] = {
        var result: [String: PhysicalUnit] = [:]
        func add(_ names: String, _ powers: [Int], _ scale: Rational) {
            for name in names.split(separator: " ").map(String.init) {
                let key = name.replacingOccurrences(of: "_", with: " ")
                result[key] = PhysicalUnit(powers: powers + Array(repeating: 0, count: count - powers.count), scale: scale, latex: key)
            }
        }
        func ten(_ n: Int) -> Rational { Rational(10).raised(to: n)! }
        let zeros = Array(repeating: 0, count: 10)
        /// The unit with prefixes such as `k` and `m`.
        func prefixed(_ name: String, _ prefixes: String, _ powers: [Int], _ scale: Rational = .one) {
            add(name, powers, scale)
            let sizes: [Character: Int] = ["n": -9, "u": -6, "m": -3, "c": -2, "d": -1, "h": 2, "k": 3, "M": 6, "G": 9, "p": -12]
            for prefix in prefixes { add((prefix == "u" ? "\\mu_" : String(prefix)) + name, powers, scale * ten(sizes[prefix]!)) }
        }
        prefixed("m", "numcdk", [1])
        add("metre metres meter meters", [1], .one)
        add("kilometre kilometres kilometer kilometers", [1], ten(3))
        add("centimetre centimetres centimeter centimeters", [1], ten(-2))
        add("ha", [2], ten(4))
        for litre in ["l", "L", "\\ell"] { prefixed(litre, "mcdh", [3], ten(-3)) }
        add("litre litres liter liters", [3], ten(-3))
        prefixed("g", "umk", [0, 1], ten(-3))
        add("gram grams", [0, 1], ten(-3))
        add("t tonne tonnes", [0, 1], ten(3))
        prefixed("s", "num", [0, 0, 1])
        add("sec secs second seconds", [0, 0, 1], .one)
        add("min mins minute minutes", [0, 0, 1], 60)
        add("h hr hrs hour hours", [0, 0, 1], 3600)
        add("day days", [0, 0, 1], 86400)
        prefixed("N", "mkM", [1, 1, -2])
        add("newton newtons", [1, 1, -2], .one)
        prefixed("J", "mkMG", [2, 1, -2])
        add("joule joules", [2, 1, -2], .one)
        prefixed("W", "mkMG", [2, 1, -3])
        add("watt watts", [2, 1, -3], .one)
        prefixed("Wh", "kMG", [2, 1, -2], 3600)
        prefixed("Pa", "hkMG", [-1, 1, -2])
        prefixed("bar", "m", [-1, 1, -2], ten(5))
        add("atm", [-1, 1, -2], 101325)
        prefixed("Hz", "kMG", [0, 0, -1])
        prefixed("A", "umk", [0, 0, 0, 1])
        add("amp amps", [0, 0, 0, 1], .one)
        prefixed("V", "mkM", [2, 1, -3, -1])
        add("volt volts", [2, 1, -3, -1], .one)
        prefixed("\\Omega", "mkM", [2, 1, -3, -2])
        add("ohm ohms", [2, 1, -3, -2], .one)
        prefixed("C", "npum", [0, 0, 1, 1])
        prefixed("F", "npum", [-2, -1, 4, 2])
        prefixed("T", "um", [0, 1, -2, -1])
        prefixed("H", "um", [2, 1, -2, -2])
        prefixed("Wb", "m", [2, 1, -2, -1])
        add("K", [0, 0, 0, 0, 1], .one)
        prefixed("mol", "um", [0, 0, 0, 0, 0, 1])
        add("ft foot feet", [0, 0, 0, 0, 0, 0, 1], .one)
        add("in inch inches", [0, 0, 0, 0, 0, 0, 1], Rational(1, 12)!)
        add("yd yard yards", [0, 0, 0, 0, 0, 0, 1], 3)
        add("mi mile miles", [0, 0, 0, 0, 0, 0, 1], 5280)
        add("mph", [0, 0, -1, 0, 0, 0, 1], Rational(5280, 3600)!)
        add("lb lbs", [0, 0, 0, 0, 0, 0, 0, 1], .one)
        add("oz", [0, 0, 0, 0, 0, 0, 0, 1], Rational(1, 16)!)
        add("kmh kph", [1, 0, -1], Rational(1000, 3600)!)
        add("°C", [0, 0, 0, 0, 0, 0, 0, 0, 1], .one)
        prefixed("eV", "kMG", [0, 0, 0, 0, 0, 0, 0, 0, 0, 1])
        // How many days a month has, and what a euro costs, differs.
        add("week weeks Woche Wochen", [0, 0, 1], 604_800)
        add("Tag Tage", [0, 0, 1], 86400)
        add("Std Stunde Stunden", [0, 0, 1], 3600)
        add("Min Minute Minuten", [0, 0, 1], 60)
        add("Sek Sekunde Sekunden", [0, 0, 1], .one)
        add("dollar dollars", zeros + [1], .one)
        add("cent cents", zeros + [1], ten(-2))
        add("euro euros Euro Euros EUR", zeros + [0, 1], .one)
        add("ct Ct Cent Cents", zeros + [0, 1], ten(-2))
        add("CHF Fr SFr Franken", zeros + [0, 0, 0, 1], .one)
        add("Rp Rappen", zeros + [0, 0, 0, 1], ten(-2))
        add("month months Monat Monate", zeros + [0, 0, 1], .one)
        add("year years Jahr Jahre", zeros + [0, 0, 1], 12)
        add("rad radians radian", [], .one)
        add("gm", [0, 1], ten(-3))
        add("Pfund", [0, 1], Rational(1, 2)!)
        return result
    }()


    /// Letters that stand for a unit and for next to nothing else once they are behind a number.
    static let certain: Set<String> = [
        "nm", "mm", "cm", "dm", "km", "\\mu m", "kg", "\\mu g", "ha", "min", "kN", "MN", "kJ", "MJ", "kW", "MW", "GW", "Wh", "kWh", "MWh", "Pa", "hPa", "kPa", "MPa", "bar", "mbar", "atm", "Hz", "kHz", "MHz", "GHz",
        "kV", "mA", "\\mu A", "k\\Omega", "M\\Omega", "\\mu C", "nC", "\\mu F", "nF", "pF", "Wb", "mol", "mmol", "mL", "cL", "dL", "hL", "cl", "dl", "eV", "keV", "MeV", "GeV", "\\mu s", "°C", "sec", "hr", "ft", "lb", "kmh", "mph", "mJ", "mV", "mW", "mT",
    ]
    /// Units that are written side by side: `Nm`, `Js`.
    static let pairs: Set<String> = ["N m", "kN m", "N cm", "J s", "A s", "A h", "mA h", "V s", "V A", "W s", "W h", "kW h", "Pa s", "kg m", "g cm", "T m", "N s", "L atm", "eV s"]

    /// What a quantity with this name is usually measured in, for units of a single letter.
    static func isTypical(_ name: String, for powers: [Int]) -> Bool {
        func holds(_ names: String, _ shape: [Int]) -> Bool { Array(powers.prefix(shape.count)) == shape && powers.dropFirst(shape.count).allSatisfy { $0 == 0 } && names.split(separator: " ").contains { $0 == name } }
        return holds("s d x l L h H a b c r R D y z w e f p q u U P \\ell \\lambda", [1]) || holds("A S F O M", [2]) || holds("V", [3]) || holds("m M", [0, 1]) || holds("t T \\tau", [0, 0, 1])
            || holds("v u c w", [1, 0, -1]) || holds("a g", [1, 0, -2]) || holds("F N T W G R f", [1, 1, -2]) || holds("E W Q K U H", [2, 1, -2]) || holds("P", [2, 1, -3]) || holds("I i", [0, 0, 0, 1])
            || holds("U V E", [2, 1, -3, -1]) || holds("R Z X r", [2, 1, -3, -2]) || holds("Q q", [0, 0, 1, 1]) || holds("C", [-2, -1, 4, 2]) || holds("B", [0, 1, -2, -1]) || holds("L", [2, 1, -2, -2]) || holds("T \\theta", [0, 0, 0, 0, 1])
    }
}
