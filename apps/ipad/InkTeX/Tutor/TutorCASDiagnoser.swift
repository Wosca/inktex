import Foundation
import InkTeXCAS

/// Tier 1 of the tutor: checks the lines on the iPad with InkTeXCAS, before anyone asks Gemini.
///
/// The checker marks each line on its own. Here its marks become one verdict: the first slip on the page, with a hint
/// that starts small. What the checker is not sure about stays without a verdict.
final class TutorCASDiagnoser: Sendable {
    struct Outcome: Sendable {
        /// `nil` if there is no mistake, but also no mark on some line that needs one.
        var verdict: TutorVerdict?
        /// The marks in words, for the details of the last check.
        var summary: String
        var elapsedMs: Double
        var marks: [CheckMark?] = []
        var working = Working([], []) { _ in false }
    }

    /// Remembers the lines of a page, so that only what changed is worked out again. Pages with other lines do not
    /// get in each other's way.
    private let checker = StepChecker()
    private let vocabulary: Set<String>

    /// - Parameter vocabulary: The words that the tutor can write.
    init(vocabulary: [String]) { self.vocabulary = Set(vocabulary) }

    /// - Parameter lines: `nil` stands for a line that could not be read.
    func diagnose(_ lines: [MathLine?]) async throws -> Outcome {
        let work = Task.detached(priority: .userInitiated) { [checker, vocabulary] in
            try Task.checkCancellation()
            let start = ContinuousClock.now
            let marks = checker.check(lines)
            let elapsed = start.duration(to: .now) / .milliseconds(1)
            try Task.checkCancellation()
            let working = Working(lines, marks) { checker.check([$0])[0]?.level == .wrong }
            return Outcome(
                verdict: Self.verdict(marks, lines, working, vocabulary), summary: Self.summary(marks), elapsedMs: elapsed, marks: marks, working: working)
        }
        return try await withTaskCancellationHandler { try await work.value } onCancel: { work.cancel() }
    }

    /// What to say about the lines that an outcome has no verdict for.
    func remark(_ readings: [TutorReading], _ outcome: Outcome) async -> String? {
        await Task.detached(priority: .userInitiated) { [checker] in
            TutorRemark.text(readings, outcome.marks, outcome.working, checker)
        }.value
    }

    // MARK: From marks to a verdict

    static func verdict(_ marks: [CheckMark?], _ lines: [MathLine?], _ working: Working, _ vocabulary: Set<String>) -> TutorVerdict? {
        // Lines that carry on a slip are right in themselves, so the first wrong line is where it happened.
        if let line = marks.firstIndex(where: { $0?.level == .wrong }), let mark = marks[line] {
            return slip(mark, line: line, page: lines.map { $0?.latex }, vocabulary)
        }
        func done(_ status: TutorVerdict.Status, _ mark: CheckMark? = nil) -> TutorVerdict {
            TutorVerdict(
                status: status, errorLine: 0, errorRegion: .whole, hintMath: "",
                hintWords: mark == nil ? "" : hintWords(for: mark?.kind, vocabulary), explanation: mark?.hint ?? "", correction: mark?.correction ?? "")
        }
        if let mark = marks.lazy.compactMap({ $0 }).first(where: { $0.level == .incomplete }) { return done(.incomplete, mark) }
        // Praise needs a mark on every step. The exercise itself has none, and nothing above it says whether it is right.
        guard working.unjudged.isEmpty, marks.contains(where: { $0?.level == .correct }) else { return nil }
        var verdict = done(.correct)
        verdict.explanation = marks.lazy.compactMap { $0?.note }.first ?? ""
        return verdict
    }

    /// The verdict for one wrong line.
    /// - Parameters:
    ///   - line: Its index in `page`.
    ///   - page: The lines of the same working, `nil` for one that could not be read.
    static func slip(_ mark: CheckMark, line: Int, page: [String?], _ vocabulary: Set<String>) -> TutorVerdict {
        TutorVerdict(
            status: .error, errorLine: line + 1, errorRegion: region(of: mark, in: page[line] ?? ""),
            hintMath: hintMath(for: mark, page.prefix(line + 1).compactMap { $0 }), hintWords: hintWords(for: mark.kind, vocabulary),
            explanation: mark.hint ?? "", correction: mark.correction ?? "")
    }

    private static func summary(_ marks: [CheckMark?]) -> String {
        marks.enumerated().map { i, mark in
            let text = switch mark?.level {
            case nil: "no mark"
            case .correct: mark?.follows == nil ? "correct" : "carries on the slip"
            case .wrong: "mistake"
            case .incomplete: "incomplete"
            case .misread: "maybe misread"
            }
            return "\(i + 1) " + ([text, mark?.kind?.title].compactMap { $0 }).joined(separator: ": ")
        }.joined(separator: " · ")
    }

    /// The side of the line where the slip is, as far as the corrected line tells.
    static func region(of mark: CheckMark, in line: String) -> TutorVerdict.Region {
        guard let correction = mark.correction else { return .whole }
        func sides(_ latex: String) -> [String] { bare(latex).split(separator: "=", omittingEmptySubsequences: false).map(String.init) }
        let old = sides(line), new = sides(correction)
        guard old.count >= 2, !old[0].isEmpty else { return .whole }
        // Between equal expressions only the right side is corrected.
        if new.count == 1 || new[0] == old[0] { return .right }
        return new.count == old.count && new.dropFirst() == old.dropFirst() ? .left : .whole
    }

    // MARK: Hints

    /// Something in the student's own work that the hint talks about. It cannot give the answer away: that is not on the page.
    static func hintMath(for mark: CheckMark, _ page: [String]) -> String {
        let written = page.map(bare), answers = Set((mark.correction ?? "").components(separatedBy: "=").map(bare))
        // Every second part stands between dollar signs.
        let formulas = (mark.hint ?? "").components(separatedBy: "$").enumerated().filter { $0.offset % 2 == 1 }.map(\.element)
        for formula in formulas {
            let latex = formula.replacingOccurrences(of: "\\left", with: "").replacingOccurrences(of: "\\right", with: "")
            let short = bare(latex)
            // A lone letter points at nothing in particular.
            guard !short.isEmpty, short.count <= 24, short.count > 1 || short.first?.isNumber == true, !answers.contains(short),
                  !latex.contains("\\text"), !latex.contains("\\begin"), written.contains(where: { $0.contains(short) }) else { continue }
            return latex
        }
        return ""
    }

    /// LaTeX without what may be written in several ways.
    private static func bare(_ latex: String) -> String {
        ["\\left", "\\right", "\\,", "{", "}", " "].reduce(latex) { $0.replacingOccurrences(of: $1, with: "") }
            .replacingOccurrences(of: "\\dfrac", with: "\\frac")
    }

    /// A short question for the margin, if the tutor can write all of its words.
    static func hintWords(for kind: MistakeKind?, _ vocabulary: Set<String>) -> String {
        let question = kind.map(question) ?? "is this step right?"
        return question.dropLast().split(separator: " ").allSatisfy { vocabulary.contains(String($0)) } ? question : ""
    }

    /// Says where to look, not what to write.
    static func question(for kind: MistakeKind) -> String {
        switch kind {
        case .arithmetic: "what does this equal?"
        case .wrongSign, .integralSign: "is the sign right?"
        case .coefficient: "is this number right?"
        case .missingTerm, .powerOfSum: "is there a missing term?"
        case .extraTerm: "do you need this term?"
        case .rounding: "is the last number right?"
        case .degreesOrRadians: "which unit do you need?"
        case .percentage: "what is the whole here?"
        case .units: "are the units the same?"
        case .vectors, .coordinates: "did you do each part?"
        case .minusNotDistributed: "does the minus flip each sign?"
        case .partialDistribution, .clearedOneTerm: "did you times each term?"
        case .unlikeTerms: "can you add these terms?"
        case .crossTerm: "is this twice the product?"
        case .factoring: "do these factors work?"
        case .completingSquare: "what is half of this?"
        case .orderOfOperations: "which step is first?"
        case .addedFractions: "what should be under the line?"
        case .illegalCancel: "can you cancel this term?"
        case .invertedWrongFraction: "which part is on top?"
        case .fractionScaling: "did the top change also?"
        case .divisionByZero: "can you divide by zero?"
        case .multipliedExponents, .addedExponents: "add or times the powers?"
        case .negativeExponent: "what does the minus mean here?"
        case .fractionalExponent: "which root is this?"
        case .powerOfProduct: "did each factor get the power?"
        case .zeroExponent: "what does power zero give?"
        case .rootOfSum: "can you split this root?"
        case .rootOfSquare: "what if this is minus?"
        case .rootOfProduct: "what is the root of each?"
        case .logOfSum: "can you split this log?"
        case .logOfProduct: "add or times the logs?"
        case .logOfPower: "what about the power?"
        case .logQuotient: "which log do you take away?"
        case .logBase: "what about the base?"
        case .logCancel: "can you cancel the logs?"
        case .functionOfSum: "can you split this sum?"
        case .trigIdentity: "is this rule true?"
        case .trigValue: "what is this value?"
        case .functionIsNotFactor: "is this a product?"
        case .absoluteValue: "what about the minus value?"
        case .signOnMoving: "did the sign change?"
        case .oneSided: "did you do both sides?"
        case .wrongInverse: "what is the inverse step?"
        case .partOfSideDivided: "did you divide each term?"
        case .crossMultiplication: "did you times both sides?"
        case .zeroProduct: "when is each factor zero?"
        case .quadraticFormula: "is each value right?"
        case .differentSolution, .extraneousSolution: "does this value work?"
        case .substitution: "did you put the value in?"
        case .lostSolution: "is there one more value?"
        case .missingPlusMinus: "what about the minus root?"
        case .squaringAddsSolutions: "does each root work?"
        case .noSolution: "how many roots are there?"
        case .contradiction: "can this be true?"
        case .inequalityFlip: "did the sign flip?"
        case .inequalityStrictness: "can it be equal?"
        case .inequalityRegion: "which side is true?"
        case .domain: "which values can you use?"
        case .excludedValue: "can you use this value?"
        case .powerRule: "where does the power move?"
        case .chainRule, .integralFactor: "what about the inside?"
        case .productRule: "what about the product rule?"
        case .quotientRule: "what about the ratio rule?"
        case .constantRule: "does this term change?"
        case .trigDerivative, .integral: "what is the slope of this?"
        case .exponentialDerivative: "is this a power rule?"
        case .logDerivative: "what is the slope of log?"
        case .implicitDerivative: "does y change also?"
        case .derivative: "did you do each term?"
        case .missingConstant: "is a number missing?"
        case .integralPowerRule: "did you divide by the new power?"
        case .differentiatedInstead: "is this the reverse step?"
        case .boundsSwapped: "which value is first?"
        case .boundsNotChanged: "what about the new values?"
        case .byParts: "what about the other part?"
        case .differentialEquation: "does it work for y?"
        case .limitIndeterminate: "can you just put it in?"
        case .limitAtInfinity, .limit: "what does this become?"
        case .series: "did you add every term?"
        case .determinant: "which product do you take away?"
        case .matrixProduct: "how do you times these?"
        case .matrixEntry: "is each number right?"
        case .matrixShape: "how many parts are there?"
        case .dotProduct: "did you add each product?"
        case .crossProduct: "is each part right?"
        case .vectorLength: "did you square each part?"
        case .imaginarySquare: "what is i square?"
        case .complexNumber: "is the i part right?"
        case .modular: "what is left over?"
        case .sets: "what is in this?"
        case .notEqual: "are these the same?"
        case .counting: "what about the order?"
        case .probability: "what is the total?"
        case .handwriting: "can you write this again?"
        case .graphLabel, .axisLabel: "is this value right?"
        }
    }
}
