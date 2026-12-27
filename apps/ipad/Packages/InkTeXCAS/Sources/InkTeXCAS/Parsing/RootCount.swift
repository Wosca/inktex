import Foundation

/// What words such as `\text{two real roots}` and `\text{the roots are real and equal}` say about how many solutions there are.
enum RootCount: Equatable, Sendable {
    case one
    case two(isReal: Bool, isDistinct: Bool)
    /// Two solutions with an imaginary part
    case complex

    init?(_ text: String) {
        let words = text.split(separator: " ").map(String.init)
        func has(_ all: Set<String>) -> Bool { words.contains(where: all.contains) }
        guard has(Self.nouns), words.allSatisfy({ word in Self.all.contains { $0.contains(word) } }) else { return nil }
        let isOne = has(Self.ones), isTwo = has(Self.twos), isEqual = has(Self.equals), isDistinct = has(Self.distinct)
        if has(Self.unreal) {
            guard !isOne else { return nil }
            self = .complex
        } else if isEqual || isOne && !isTwo {
            guard !isDistinct else { return nil }
            self = .one
        } else {
            guard isTwo || isDistinct, !isOne else { return nil }
            self = .two(isReal: has(Self.real), isDistinct: isDistinct)
        }
    }

    private static let nouns: Set<String> = ["root", "roots", "solution", "solutions", "zero", "zeros", "zeroes", "xintercept", "xintercepts", "intercepts", "lösung", "lösungen", "nullstelle", "nullstellen", "racine", "racines", "raíces", "raíz"]
    private static let ones: Set<String> = ["one", "single", "unique", "eine", "une", "una"]
    private static let twos: Set<String> = ["two", "zwei", "deux", "dos"]
    private static let equals: Set<String> = ["equal", "repeated", "double", "coincident", "doppelte", "gleiche", "double"]
    private static let distinct: Set<String> = ["distinct", "different", "unequal", "verschiedene", "distinctes", "distintas"]
    private static let real: Set<String> = ["real", "reelle", "réelles", "reales"]
    private static let unreal: Set<String> = ["complex", "imaginary", "nonreal", "conjugate", "komplexe"]
    private static let fillers: Set<String> = [
        "there", "are", "is", "will", "be", "has", "have", "we", "get", "so", "hence", "thus", "therefore", "then", "the", "equation", "quadratic", "a", "an", "it", "this", "which", "means", "gives", "and", "with", "exactly", "only", "both", "of", "must",
        "es", "gibt", "genau", "nur", "also", "somit", "die", "gleichung", "hat", "sind", "ist", "und",
    ]
    private static let all = [nouns, ones, twos, equals, distinct, real, unreal, fillers]
}
