import Foundation

/// `\text{vertex: }(2,-1)`, `y\text{-intercept }(0,3)`, `\text{local max at }(-1,2)`: words in front of a point say what kind of point of the graph it is.
enum PointWords {
    /// The words without spaces and hyphens, and the usual letter for such a point
    private static let names: [(words: [String], name: String)] = [
        (["yintercept", "interceptwiththeyaxis", "intersectionwiththeyaxis", "schnittpunktmitderyachse", "yachse"], "S_y"),
        (["xintercept", "xintercepts", "interceptwiththexaxis", "intersectionwiththexaxis", "schnittpunktmitderxachse", "schnittpunktemitderxachse", "xachse", "nullstelle", "nullstellen", "zeros", "roots"], "S_x"),
        (["vertex", "scheitel", "scheitelpunkt"], "vertex"),
        (["localmax", "localmaximum", "relativemax", "relativemaximum", "maximumpoint", "maxpoint", "highestpoint", "lokalesmaximum", "relativesmaximum", "hochpunkt"], "H"),
        (["localmin", "localminimum", "relativemin", "relativeminimum", "minimumpoint", "minpoint", "lowestpoint", "lokalesminimum", "relativesminimum", "tiefpunkt"], "T"),
        (["max", "maximum", "absolutemax", "absolutemaximum", "globalmaximum", "globalesmaximum"], "max"), (["min", "minimum", "absolutemin", "absoluteminimum", "globalminimum", "globalesminimum"], "min"),
        (["criticalpoint", "criticalpoints", "stationarypoint", "stationarypoints", "turningpoint", "turningpoints", "extrempunkt", "extrempunkte", "extrema"], "turning"),
        (["inflectionpoint", "inflexionpoint", "pointofinflection", "pointofinflexion", "wendepunkt"], "W"),
    ]

    /// `N(1|0)` and `N(3|0)` for `x\text{-intercepts: }(1,0)` and `(3,0)`
    static func named(_ points: [String]) -> [String] {
        var last: String?
        return points.map { point in
            // N_{1}(2|0)
            let plain = point.replacingOccurrences(of: "\\left(", with: "(").replacingOccurrences(of: #"_(\{[0-9]\}|[0-9])\("#, with: "(", options: .regularExpression)
            guard let open = plain.firstIndex(of: "("), plain.filter({ $0 == "," }).count == 1 || plain.contains("|") || plain.contains(";") else { return point }
            // \text{Hochpunkt }H(-1|2)
            var head = ["\\text", "\\mathrm", "\\textbf", "\\ "].reduce(String(plain[..<open])) { $0.replacingOccurrences(of: $1, with: " ") }.lowercased().filter { $0.isLetter }
            guard head.isEmpty ? last != nil : plain[..<open].contains("\\") else { return point }
            if let letter = head.last, plain[..<open].last?.isUppercase == true, case let words = String(head.dropLast()), Self.names.contains(where: { $0.words.contains(words) }), "hstwen".contains(letter) {
                // \text{Extrempunkte: }H(-1|2),\ T(1|-2)
                if "ht".contains(letter) { return letter.uppercased() + plain[open...].replacingOccurrences(of: ",", with: "|") }
                head = words
            }
            for end in ["at", "is", "are", "bei", "ist", "liegtbei"] where head.hasSuffix(end) && !Self.names.contains(where: { $0.words.contains(head) }) { head.removeLast(end.count) }
            if !head.isEmpty { last = names.first { $0.words.contains(head) }?.name }
            guard let last else { return point }
            return last + (plain.contains("|") ? String(plain[open...]) : plain[open...].replacingOccurrences(of: ",", with: "|"))
        }
    }
}
