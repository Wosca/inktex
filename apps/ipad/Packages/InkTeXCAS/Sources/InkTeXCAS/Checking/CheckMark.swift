import Foundation

/// What the page shows next to a line.
public struct CheckMark: Equatable, Sendable {
    public enum Level: String, Sendable {
        case correct, wrong
        /// Right as far as it goes, but something is missing.
        case incomplete
        /// The line only fails because of how the ink was read.
        case misread
    }

    public var level: Level
    /// One or two sentences. Maths stands between dollar signs.
    public var hint: String?
    /// The kind of slip, for the heading.
    public var kind: MistakeKind?
    /// LaTeX of the line as it should be. Shown only when asked for.
    public var correction: String?
    /// Something worth knowing about a line that is right.
    public var note: String?
    /// The earlier line whose slip this line carries on.
    public var follows: Int?
    /// LaTeX of another reading of the ink that fits.
    public var suggestion: String?

    /// Whether a later line can still make this one right, with a solution that was missing or by throwing one out. A slip on the way stays one.
    var canBeCompleted: Bool { level != .misread && (level != .wrong || [.extraneousSolution, .excludedValue, .noSolution].contains(kind)) }

    public init(level: Level, hint: String? = nil, kind: MistakeKind? = nil, correction: String? = nil, note: String? = nil, follows: Int? = nil, suggestion: String? = nil) {
        (self.level, self.hint, self.kind, self.correction, self.note, self.follows, self.suggestion) = (level, hint, kind, correction, note, follows, suggestion)
    }
}

/// One line of the page as LaTeX.
public struct MathLine: Hashable, Sendable {
    public var latex: String
    /// Other readings of the same ink that are nearly as likely, best first.
    public var alternatives: [String]

    public init(latex: String, alternatives: [String] = []) { (self.latex, self.alternatives) = (latex, alternatives) }

    public enum Obstacle: String, Sendable {
        /// It stops in the middle, as in `2x+`.
        case incomplete
        /// Notation that the checker does not know.
        case unsupported
    }

    /// Why the line cannot be checked, or `nil` if it can be read.
    public var obstacle: Obstacle? {
        do {
            _ = try LineParser.parse(latex)
            return nil
        } catch { return error as? ParseFailure == .incomplete ? .incomplete : .unsupported }
    }
}
