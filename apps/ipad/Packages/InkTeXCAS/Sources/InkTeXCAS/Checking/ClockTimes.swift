import Foundation

/// Calculations with times of day and with hours and minutes: `8:30+0:45 = 9:15`, `7:15\text{ Uhr}+45\text{ min} = 8:00\text{ Uhr}`.
///
/// `8:30` is a division as well. It counts as a time if words say so, or if every part of the line has that shape.
struct ClockTimes {
    /// What the line comes to, for one below that starts with `=`.
    struct Side: Equatable {
        fileprivate var terms: [Term] = []
        fileprivate var seconds = 0.0
        /// The same with `8:30` as 830: the slip of an hour with 100 minutes.
        fileprivate var hundreds = 0.0
        fileprivate var tolerance = 0.0
        fileprivate var latex = ""
        /// From one time to another: `8:30-9:15`
        fileprivate var isSpan = false
        fileprivate var isProduct = false
        fileprivate var isLong: Bool { terms.count == 1 && terms[0].minutes > 59 }
    }

    fileprivate struct Term: Equatable {
        enum Form { case colon, point, raised, units, number }
        var form = Form.number
        var seconds = 0.0, hundreds = 0.0, tolerance = 0.0
        /// The digits behind the hours, and the hours.
        var minutes = 0, hours = 0
        /// `Uhr`, `am`, `h`
        var suffix = ""
        /// The units of `1\text{ h }20\text{ min}` in seconds
        var units: [Double] = []
        var latex = ""

        var isClock: Bool { form != .units && form != .number }
        var isOfDay: Bool { ["Uhr", "am", "pm"].contains(suffix) }
    }

    /// The line above, if it had times.
    private(set) var above: Side?
    /// The minutes of the line above still have to be carried over.
    private(set) var isOpen = false
    /// Words such as `Uhr` leave no doubt that these are times.
    private(set) var isCertain = false
    private var tokens: [String] = [], at = 0

    init(_ page: Page) { (above, isOpen) = (page.side, page.isOpen) }

    struct Page: Equatable {
        fileprivate(set) var side: Side?
        /// It ended in `8:75`.
        fileprivate(set) var isOpen = false
    }

    var page: Page { Page(side: above, isOpen: isOpen) }

    /// Whether it is worth a closer look.
    static func isAbout(_ latex: String, _ page: Page) -> Bool {
        if page.side != nil, latex.first == "=" { return true }
        if latex.utf8.contains(92), ["Uhr", "clock", "h}", "h }", "min"].contains(where: latex.contains) { return latex.contains { $0.isNumber } }
        guard latex.utf8.contains(58) else { return false }
        var run = 0, isBehindColon = false
        for c in latex.utf8 {
            if c == 58 { (isBehindColon, run) = (run > 0, 0) } else if (48...57).contains(c) {
                run += 1
                if isBehindColon, run == 2 { return true }
            } else if c != 123, c != 125 { (isBehindColon, run) = (false, 0) }
        }
        return false
    }

    /// `nil` if the line is not about times.
    mutating func judge(_ latex: String) -> Finding? {
        let start = above
        (above, isOpen) = (nil, false)
        guard latex.utf8.count < 300, let raw = Lexer.raw(latex) else { return nil }
        tokens = raw.indices.filter { i in !(raw[i] == "{" && i + 2 < raw.count && raw[i + 1] == ":" && raw[i + 2] == "}") && !(raw[i] == "}" && i > 1 && raw[i - 1] == ":" && raw[i - 2] == "{") }.map { raw[$0] }.filter { $0 != "\\quad" }
        at = 0
        let isNamed = tokens.contains { $0.first == "\"" && ($0.hasPrefix("\"uhr") || $0.hasPrefix("\"oclock") || $0.hasSuffix(" uhr")) }
        var result: Finding?, found = Finding.silent
        while at < tokens.count {
            guard let next = statement(after: at == 0 ? start : nil) else {
                (above, isOpen) = (nil, false)
                return isNamed ? .silent : nil
            }
            (found, result) = (Finding.worse(found, next), next)
            guard at < tokens.count else { break }
            guard [",", ";", "\"und", "\"and", "\\Rightarrow"].contains(tokens[at]), at + 1 < tokens.count else { return isNamed ? .silent : nil }
            at += 1
        }
        return result == nil ? nil : found
    }

    // MARK: Reading

    /// `8:30+0:45 = 9:15`, with a name or words in front
    private mutating func statement(after start: Side?) -> Finding? {
        var sides: [Side] = [], signs: [String] = []
        let isFollowing = tokens[at] == "=" && start != nil
        if isFollowing, let start { sides = [start] } else {
            while at < tokens.count, tokens[at].first == "\"" || ["\\Rightarrow", "\\rightarrow"].contains(tokens[at]) { at += 1 }
            if at + 1 < tokens.count, ExpressionParser.isName(tokens[at]), tokens[at + 1] == "=" || tokens[at + 1] == ":" { at += 2 }
            if at > 0, at < tokens.count, [":", "="].contains(tokens[at]) { at += 1 }
            guard let first = side() else { return nil }
            sides = [first]
        }
        let links: Set<String> = ["=", "\\approx", ":", "\\Rightarrow", "\"sind", "\"sind es", "\"das sind", "\"are", "\"is", "\"ist", "\"dauert", "\"es"]
        while at < tokens.count, links.contains(tokens[at]) {
            let isRough = tokens[at] == "\\approx", before = at
            at += 1
            guard let next = side() else { at = before; break }
            signs.append(isRough ? "\\approx" : "=")
            sides.append(next)
        }
        // 9:40-8:15 = 85, in minutes
        if sides.count == 2, sides[0].isSpan, sides[1].terms.count == 1, sides[1].terms[0].form == .number, case let minutes = abs(sides[0].seconds) / 60, [minutes, abs(sides[0].hundreds)].contains(sides[1].seconds) { sides[1].terms[0].minutesOnly(); sides[1].seconds *= 60 }
        // t = 1:30 = 90
        if sides.count == 2, signs == ["="], let time = sides[0].terms.first, sides[0].terms.count == 1, time.form == .colon, !sides[0].isProduct, sides[1].terms.count == 1, sides[1].terms[0].form == .number, abs(sides[1].seconds * 60 - time.seconds) < 0.01 { return .correct() }
        guard isAboutTimes(sides, isFollowing: isFollowing) else { return nil }
        (above, isOpen) = (sides[sides.count - 1], sides[sides.count - 1].isLong)
        for (i, sign) in signs.enumerated() { if let slip = difference(sides[i], sides[i + 1], isRough: sign == "\\approx") { return slip } }
        guard let last = sides.last, !signs.isEmpty else { return .silent }
        guard last.isLong, let right = written(last.seconds, like: last.terms[0]) else { return .correct() }
        let (large, small) = last.terms[0].suffix == "min" ? ("minute", "second") : ("hour", "minute"), minutes = last.terms[0].minutes
        let rest = minutes < 120 ? "$60$ of the $\(minutes)$ \(small)s make one more \(large)." : "carry the full \(large)s in $\(minutes)$ \(small)s over."
        return .incomplete(Mistake(.units, "\(large == "hour" ? "An" : "A") \(large) has $60$ \(small)s, so " + rest, weight: 6), correction: right)
    }

    /// `isFollowing`: the first side is the one that the line above ended with.
    private mutating func isAboutTimes(_ sides: [Side], isFollowing: Bool) -> Bool {
        let terms = sides.flatMap(\.terms), clocks = terms.filter(\.isClock)
        guard !sides.contains(where: { side in side.terms.allSatisfy { $0.form == .number } }) else { return false }
        // 4\text{ h }70\text{ min}
        if clocks.isEmpty { return terms.allSatisfy { $0.form == .units } && terms.contains { $0.units.count > 1 } }
        // Only a result may have 75 minutes.
        guard isFollowing || !sides[0].terms.contains(where: { $0.isClock && $0.minutes > 59 }), sides.dropFirst().allSatisfy({ $0.isLong || !$0.terms.contains { $0.isClock && $0.minutes > 59 } }) else { return false }
        isCertain = clocks.contains { !$0.suffix.isEmpty }
        if isCertain || isFollowing { return true }
        // 9.15-8.30 = 45\text{ min}
        if clocks.contains(where: { $0.form == .point }) { return clocks.allSatisfy { $0.form == .point } && sides.count == 2 && sides[0].isSpan && sides[1].terms.allSatisfy { $0.form == .units } }
        return sides.contains { $0.terms.count > 1 } || sides.contains(where: \.isProduct) && clocks.contains { $0.latex.hasPrefix("0:") || $0.latex.contains(":0") } || terms.contains { $0.form == .units }
    }

    private mutating func side() -> Side? {
        var result = Side(), sign = 1.0
        while true {
            let start = at
            guard case (var term, let factor)? = product() else { return nil }
            // 7:55+8 = 8:03: eight minutes
            if term.form == .number, result.terms.first?.isClock == true { term.seconds *= 60 }
            result.terms.append(term)
            result.isProduct = result.isProduct || factor != 1
            result.seconds += sign * factor * term.seconds
            result.hundreds += sign * factor * term.hundreds
            result.tolerance += abs(factor) * term.tolerance
            result.latex += (result.latex.isEmpty ? "" : sign < 0 ? "-" : "+") + (factor == 1 ? term.latex : Lexer.latex(Array(tokens[start..<at])))
            if at < tokens.count, ["\"bis", "\"to", "\"until", "\"till", "\\rightarrow"].contains(tokens[at]), term.isClock {
                at += 1
                guard result.terms.count == 1, let end = time(), end.isClock else { return nil }
                let words = Side(terms: [term, end], seconds: term.seconds - end.seconds, hundreds: term.hundreds - end.hundreds, latex: end.latex + "-" + term.latex, isSpan: true)
                return words
            }
            guard at < tokens.count, tokens[at] == "+" || tokens[at] == "-" else { break }
            sign = tokens[at] == "+" ? 1 : -1
            at += 1
        }
        result.isSpan = result.terms.count == 2 && result.terms.allSatisfy(\.isClock) && result.latex.contains("-")
        return result
    }

    /// `3\cdot 0:45`, `7:30:3`
    private mutating func product() -> (Term, Double)? {
        guard at < tokens.count else { return nil }
        if tokens[at] == "\\frac", at + 1 < tokens.count, tokens[at + 1] == "{" {
            let start = at
            at += 2
            if let top = time(), top.isClock, at + 4 <= tokens.count, tokens[at] == "}", tokens[at + 1] == "{", let bottom = Int(tokens[at + 2]), bottom > 0, tokens[at + 3] == "}" {
                at += 4
                return (top, 1 / Double(bottom))
            }
            at = start
        }
        guard let first = time() else { return nil }
        guard at + 1 < tokens.count, ["\\cdot", "\\times", ":", "\\div", "/"].contains(tokens[at]) else { return (first, 1) }
        let isDivision = !["\\cdot", "\\times"].contains(tokens[at]), start = at
        at += 1
        if first.form == .number, !isDivision, let second = time(), second.form != .number { return (second, first.seconds) }
        at = start + 1
        // 7:30:15 could be anything.
        if first.form != .number, let factor = Int(tokens[at]), factor > 0, !(isDivision && tokens[start] == ":" && tokens[at].count > 1) {
            at += 1
            return (first, isDivision ? 1 / Double(factor) : Double(factor))
        }
        at = start
        return (first, 1)
    }

    /// `8:30`, `8.30\text{ Uhr}`, `8^{30}\text{ Uhr}`, `8\text{ Uhr}`, `2\text{ h }50\text{ min}` or a plain number
    private mutating func time() -> Term? {
        guard at < tokens.count else { return nil }
        func pair(_ i: Int) -> Int? { i < tokens.count && tokens[i].count == 2 ? Int(tokens[i]) : nil }
        var term = Term()
        if let hours = Int(tokens[at]), hours < 1000, tokens[at].first != "-" {
            if at + 1 < tokens.count, tokens[at + 1] == ":", let minutes = pair(at + 2) {
                var seconds = 0, latex = "\(tokens[at]):\(tokens[at + 2])"
                at += 3
                if at + 1 < tokens.count, tokens[at] == ":", let more = pair(at + 1), more < 60, at + 2 >= tokens.count || Self.seconds(of: tokens[at + 2]) == nil { (seconds, latex, at) = (more, latex + ":" + tokens[at + 1], at + 2) }
                term = Term(form: .colon, minutes: minutes, hours: hours, latex: latex)
                term.set(suffix(), seconds)
                return term
            }
            if at + 4 < tokens.count, tokens[at + 1] == "^", tokens[at + 2] == "{", let minutes = pair(at + 3), tokens[at + 4] == "}" {
                let start = at
                at += 5
                let suffix = suffix()
                guard suffix == "Uhr" else { at = start; return nil }
                term = Term(form: .raised, minutes: minutes, hours: hours, latex: "\(tokens[start])^{\(tokens[start + 3])}")
                term.set(suffix, 0)
                return term
            }
        }
        let parts = tokens[at].split(whereSeparator: { $0 == "." || $0 == "," })
        if parts.count == 2, parts[1].count == 2, let hours = Int(parts[0]), let minutes = Int(parts[1]), hours < 25, minutes < 60 {
            let start = at
            at += 1
            let suffix = suffix(), isTime = ["Uhr", "am", "pm"].contains(suffix)
            if isTime || suffix.isEmpty && tokens.contains(where: { Self.seconds(of: $0) == 60 }) && at < tokens.count && ["-", "="].contains(tokens[at]) && tokens[start].contains(".") {
                term = Term(form: .point, minutes: minutes, hours: hours, latex: tokens[start].replacingOccurrences(of: ",", with: "{,}"))
                term.set(suffix, 0)
                return term
            }
            at = start
        }
        return duration()
    }

    /// `1\text{ h }20\text{ min}`, `1.5\text{ h}`, `8\text{ Uhr }30`, `45`
    private mutating func duration() -> Term? {
        var term = Term(), isFirst = true
        while at < tokens.count {
            let start = at
            guard let (value, places) = number() else { break }
            if at < tokens.count, let unit = Self.seconds(of: tokens[at]) ?? (tokens[at...].starts(with: ["m", "i", "n"]) ? 60 : tokens[at] == "h" ? 3600 : nil) {
                if let last = term.units.last, unit >= last { at = start; break }
                let name = unit == 86400 ? "d" : unit == 3600 ? "h" : unit == 60 ? "min" : "s"
                at += tokens[at] == "m" ? 3 : 1
                if at < tokens.count, tokens[at] == "." { at += 1 }
                term.form = .units
                term.units.append(unit)
                term.seconds += value * unit
                if unit == 60, term.units.count > 1, places == nil { term.minutes = Int(value) }
                term.hundreds += unit == 3600 ? value * 100 : unit == 60 ? value : 0
                if let places { term.tolerance += 0.5001 * pow(10, -Double(places)) * unit }
                term.latex += Lexer.latex(Array(tokens[start..<(start + 1)])).replacingOccurrences(of: ",", with: "{,}") + "\\text{ \(name)}"
                isFirst = false
                continue
            }
            // 8\text{ Uhr }30, 8\text{ h }30
            if isFirst, value == value.rounded(), value < 25 {
                let hours = Int(value), suffix = suffix()
                guard suffix == "Uhr" || suffix == "am" || suffix == "pm" else { (term.seconds, term.hundreds, term.latex) = (value, value, "\(hours)"); return term }
                var minutes = 0
                if at < tokens.count, tokens[at].count == 2, let more = Int(tokens[at]), more < 60, at + 1 >= tokens.count || Self.seconds(of: tokens[at + 1]) == nil { (minutes, at) = (more, at + 1) }
                term = Term(form: .colon, minutes: minutes, hours: hours, latex: "\(hours)" + (minutes == 0 ? "" : ":" + Self.two(minutes)))
                term.set(suffix, 0)
                return term
            }
            if term.units == [3600], places == nil, tokens[start].count == 2, value < 60 {
                (term.form, term.hours, term.minutes, term.suffix) = (.colon, Int(term.seconds / 3600), Int(value), "h")
                term.latex = "\(term.hours):\(tokens[start])\\text{ h}"
                term.seconds += value * 60
                term.hundreds += value
                return term
            }
            if isFirst { (term.seconds, term.hundreds, term.latex) = (value, value, tokens[start]); return term }
            at = start
            break
        }
        return isFirst ? nil : term
    }

    /// `20`, `1.5`, `\frac{3}{4}` or `1\frac{1}{2}`, and how many places it has
    private mutating func number() -> (Double, Int?)? {
        var value: Double?, places: Int?
        if let plain = Double(tokens[at].replacingOccurrences(of: ",", with: ".")), plain >= 0 {
            (value, at) = (plain, at + 1)
            if let point = tokens[at - 1].firstIndex(where: { $0 == "." || $0 == "," }) { places = tokens[at - 1].distance(from: point, to: tokens[at - 1].endIndex) - 1 }
        }
        if places == nil, at + 6 < tokens.count, tokens[at] == "\\frac", tokens[at + 1] == "{", let top = Double(tokens[at + 2]), tokens[at + 3] == "}", tokens[at + 4] == "{", let bottom = Double(tokens[at + 5]), bottom > 0, tokens[at + 6] == "}" {
            (value, at) = ((value ?? 0) + top / bottom, at + 7)
        }
        return value.map { ($0, places) }
    }

    /// `Uhr`, `am`, `h` or `min` behind a time
    private mutating func suffix() -> String {
        guard at < tokens.count else { return "" }
        let names = ["\"uhr": "Uhr", "\"oclock": "Uhr", "\"am": "am", "\"pm": "pm"]
        if let name = names[tokens[at]] { at += 1; return name }
        if at + 1 < tokens.count, tokens[at + 1] == "m", tokens[at] == "a" || tokens[at] == "p" { at += 2; return tokens[at - 2] + "m" }
        if tokens[at...].starts(with: ["m", "i", "n"]) { at += 3; return "min" }
        if tokens[at] == "h" { at += 1; return "h" }
        guard let unit = Self.seconds(of: tokens[at]), unit == 3600 || unit == 60 else { return "" }
        at += 1
        if at < tokens.count, tokens[at] == "." { at += 1 }
        return unit == 60 ? "min" : "h"
    }

    private static let second = PhysicalUnit.atoms["s"]

    private static func seconds(of token: String) -> Double? {
        guard UnitReader.isUnit(token), let unit = PhysicalUnit.atoms[UnitReader.latex(token)], let second, unit.powers == second.powers, let scale = unit.scale.divided(by: second.scale)?.double, [1, 60, 3600, 86400].contains(scale) else { return nil }
        return scale
    }

    /// `\frac{120\text{ km}}{1:30\text{ h}}` with `\frac{90}{60}\text{ h}`, or `nil` if there is no such time in it
    static func withFractions(_ latex: String) -> String? {
        guard let range = latex.range(of: #"(?<![0-9.,])[0-9]{1,2}(:|\{:\})[0-5][0-9](?=(\\[,; ]| )*\\(text|mathrm)\{ *(h|Std|hours?|hrs?)[ .}])"#, options: .regularExpression) else { return nil }
        let digits = latex[range].split(whereSeparator: { !$0.isNumber }).compactMap { Int($0) }
        guard digits.count == 2 else { return nil }
        let result = latex.replacingCharacters(in: range, with: "\\frac{\(digits[0] * 60 + digits[1])}{60}")
        return withFractions(result) ?? result
    }

    // MARK: Comparing

    /// `nil` if both sides are the same time.
    private func difference(_ a: Side, _ b: Side, isRough: Bool) -> Finding? {
        let terms = a.terms + b.terms, clocks = terms.filter(\.isClock)
        let tolerance = max(0.01, a.tolerance + b.tolerance, isRough ? 60 : 0)
        // Clocks start again after a day, and many after half a day.
        var rounds: [Double] = [0]
        if !clocks.isEmpty, !a.isProduct, !b.isProduct { rounds.append(86400) }
        if rounds.count == 2, clocks.allSatisfy({ $0.hours <= 12 && $0.suffix != "am" && $0.suffix != "pm" }) { rounds.append(43200) }
        let values = a.isSpan ? [a.seconds, -a.seconds] : [a.seconds]
        var right = values.contains { $0 >= 0 } ? values.filter { $0 >= 0 } : values
        for value in values {
            for round in rounds {
                let distance = value - b.seconds
                if abs(round == 0 ? distance : distance - round * (distance / round).rounded()) <= tolerance { return nil }
                if round != 0 { right.append(value - round * (value / round).rounded(.down)) }
            }
        }
        guard let last = b.terms.first, last.form != .number else { return .silent }
        if abs(abs(a.hundreds) - b.hundreds) < 0.01 {
            let (large, small) = last.suffix == "min" ? ("A minute", "seconds") : ("An hour", "minutes")
            return .wrong(Mistake(.units, "\(large) has $60$ \(small), not $100$.", weight: 7), correction: right.first.flatMap { written($0, like: last) })
        }
        guard let near = right.min(by: { abs($0 - b.seconds) < abs($1 - b.seconds) }), let value = written(near, like: last), value != b.latex else { return .silent }
        return .wrong(Mistake(.arithmetic, "Check $\(a.latex)$: it is $\(value)$, not $\(b.latex)$.", weight: 7), correction: value)
    }

    private static func two(_ n: Int) -> String { n < 10 ? "0\(n)" : "\(n)" }

    /// This many seconds, written like `term`
    private func written(_ seconds: Double, like term: Term) -> String? {
        let whole = Int(clamped: seconds.rounded())
        guard whole >= 0, abs(seconds - Double(whole)) < 0.01 else { return nil }
        if term.form == .units {
            // 2.25\text{ h} for 2.15\text{ h}
            if term.units.count == 1, term.latex.contains(where: { ".,".contains($0) }), let share = Rational(near: seconds / term.units[0], tolerance: 1e-9), let places = share.decimalPlaces, (1...3).contains(places), let name = [3600: "h", 60: "min"][term.units[0]] { return Expr.decimal(share, places: places).latex + "\\text{ \(name)}" }
            var rest = whole, latex = ""
            for (unit, name) in [(86400, "d"), (3600, "h"), (60, "min"), (1, "s")] where Double(unit) <= term.units[0] {
                let n = rest / unit
                rest -= n * unit
                if n > 0 || latex.isEmpty && unit == 1 { latex += "\(n)\\text{ \(name) }" }
            }
            return latex.dropLast(2) + "}"
        }
        if term.suffix == "min" { return "\(whole / 60):\(Self.two(whole % 60))\\text{ min}" }
        var (hours, minutes) = (whole / 3600, whole / 60 % 60), suffix = term.suffix
        guard term.form == .colon || whole % 60 == 0 else { return nil }
        if suffix == "am" || suffix == "pm" { (hours, suffix) = ((hours + 11) % 12 + 1, hours % 24 < 12 ? "am" : "pm") }
        let end = suffix.isEmpty ? "" : "\\text{ \(suffix)}", rest = whole % 60 == 0 ? "" : ":" + Self.two(whole % 60)
        minutes = min(minutes, 59)
        switch term.form {
        case .point: return "\(hours).\(Self.two(minutes))" + end
        case .raised: return "\(hours)^{\(Self.two(minutes))}" + end
        default: return "\(hours):\(Self.two(minutes))" + rest + end
        }
    }
}

private extension ClockTimes.Term {
    /// A plain number that counts minutes.
    mutating func minutesOnly() { (form, units, seconds) = (.units, [60], seconds * 60) }

    /// Works out the time once it is clear what stands behind it.
    mutating func set(_ suffix: String, _ rest: Int) {
        self.suffix = suffix
        var hours = hours
        if suffix == "am" || suffix == "pm" { hours = hours % 12 + (suffix == "pm" ? 12 : 0) }
        seconds = Double(hours * 3600 + minutes * 60 + rest)
        if suffix == "min" { seconds = Double(hours * 60 + minutes) + Double(rest) / 60 }
        hundreds = Double(hours * 100 + minutes) + Double(rest) / 100
        if !suffix.isEmpty { latex += "\\text{ \(suffix)}" }
    }
}
