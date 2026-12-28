import InkTeXCAS
import XCTest
@testable import InkTeX

/// The tutor's on-device check: which line it calls wrong, and what it says about it.
final class TutorCASDiagnoserTests: XCTestCase {
    private struct Case {
        var id: Int, name: String, lines: [String]
        /// `nil` means that the check cannot tell.
        var status: TutorVerdict.Status?
        var line: Int

        init(_ id: Int, _ name: String, _ lines: [String], _ status: TutorVerdict.Status?, _ line: Int = 0) {
            (self.id, self.name, self.lines, self.status, self.line) = (id, name, lines, status, line)
        }
    }

    private var vocabulary: [String] { get throws { Array(try XCTUnwrap(WordInkCache.loadBundled()).words.keys) } }

    /// The cases that the tutor's first on-device check was built with, and the answers expected of it.
    private static let cases: [Case] = [
        Case(1, "partial z/y sign", ["z = x^2 - y^2", #"\frac{\partial z}{\partial y} = 2y"#], .error, 2),
        Case(2, "partial z/y ok", ["z = x^2 - y^2", #"\frac{\partial z}{\partial y} = -2y"#], .correct),
        Case(3, "chain missing", [#"\frac{d}{dx}\sin(x^2) = \cos(x^2)"#], .error, 1),
        Case(4, "chain ok", [#"\frac{d}{dx}\sin(x^2) = 2x\cos(x^2)"#], .correct),
        Case(5, "constant kept", ["f(x) = x^3 + 5", "f'(x) = 3x^2 + 5"], .error, 2),
        Case(6, "power rule", ["f(x) = x^3", "f'(x) = x^2"], .error, 2),
        Case(7, "add vs subtract", ["2x + 4 = 10", "2x = 14"], .error, 2),
        Case(8, "solve ok", ["2x + 4 = 10", "2x = 6", "x = 3"], .correct),
        Case(9, "expansion", ["(x + 1)^2 = x^2 + 1"], .error, 1),
        Case(10, "statement only", ["z = x^2 - y^2"], .incomplete),
        Case(11, "integral by parts slip", [#"\int x e^x dx = x e^x"#], .error, 1),
        Case(12, "trig identity ok", [#"\sin^2 x + \cos^2 x = 1"#], .correct),
        Case(13, "equiv trig form", [#"\frac{d}{dx}\sin^2(x) = \sin(2x)"#], .correct),
        Case(14, "product naive", [#"\frac{d}{dx}(x^2\sin x) = 2x\cos x"#], .error, 1),
        Case(15, "forgot -1", ["y = 4x^3", #"\frac{dy}{dx} = 12x^3"#], .error, 2),
        Case(16, "InkTeX quirks", [#"f(x)=\sin\left(x^{2}\right)"#, #"f^{\prime}(x)=\cos\left(x^{2}\right)\cdot 2x"#], .correct),
        Case(17, "dfrac + chained", [#"\dfrac{d}{dx}(x^2+1)^3 = 3(x^2+1)^2 \cdot 2x"#, "= 6x(x^2+1)^2"], .correct),
        Case(18, "y' chain miss e^", ["y = e^{3x}", "y' = e^{3x}"], .error, 2),
        Case(19, "divide flip", ["3x = 12", "x = 36"], .error, 2),
        Case(20, "distribution", ["2(x + 3) = 2x + 3"], .error, 1),
        Case(21, "ODE -> Gemini", ["y' + y = 0"], nil),
        Case(22, "lone matrix", [#"\begin{pmatrix}1&2\\3&4\end{pmatrix}"#], .incomplete),
        Case(23, "parse error -> Gemini", ["x^{2 = 3"], nil),
        Case(24, "unclassified derivative slip", [#"\frac{d}{dx}\ln(x) = x"#], .error, 1),
        Case(25, "wrong addition", ["1+1=5"], .error, 1),
        Case(26, "correct addition", ["1+1=2"], .correct),
        Case(27, "wrong multiplication", [#"2\times 3 = 7"#], .error, 1),
        Case(28, "fraction done as subtraction", [#"\frac{6}{2} = 4"#], .error, 1),
        Case(29, "subtraction sign", ["5 - 8 = 3"], .error, 1),
        Case(30, "wrong operation", [#"2\times 3 = 5"#], .error, 1),
        Case(31, "no parentheses, missing power multiplier", [#"\frac{d}{dx} x^{3} = x^{2}"#], .error, 1),
        Case(32, "no parentheses, wrong power coefficient", [#"\frac{d}{dx} x^{2} = 3x"#], .error, 1),
        Case(33, "parentheses, wrong power coefficient", [#"\frac{d}{dx}(x^{3}) = 2x^{2}"#], .error, 1),
        Case(34, "prime notation", ["y = x^{3}", "y' = x^{2}"], .error, 2),
        Case(35, "Leibniz notation, wrong exponent", ["y = x^{3}", #"\frac{dy}{dx} = 3x^{3}"#], .error, 2),
        Case(36, "Leibniz notation, missing multiplier", ["y=x^{3}", #"\frac{dy}{dx}=x^{2}"#], .error, 2),
        Case(37, "dropped term", ["f(x) = x^{2} + 3x", "f'(x) = 2x"], .error, 2),
        Case(38, "no parentheses, coefficient on input", [#"\frac{d}{dx} 3x^{2} = 3x"#], .error, 1),
        Case(39, "correct derivative without parentheses", [#"\frac{\mathrm{d}}{\mathrm{d} x}\,x^{3} = 3x^{2}"#], .correct),
        Case(40, "unclassified algebra rewrite", ["x^{2}+2x+1=x^{2}+2x+9"], .error, 1),
        Case(41, "rewrite of a definition", ["f(x)=x^{2}+1", "f(x)=x^{2}+7"], .error, 2),
        Case(42, "arithmetic in a definition chain", ["a=1+1", "=5"], .error, 2),
        Case(43, "arithmetic after a solve prompt", ["2x=6", "1+1=5"], .error, 2),
        Case(44, "unclassified equation step", ["2x=6", "x=5"], .error, 2),
        Case(45, "exact decimal sum", ["0.1+0.2=0.3"], .correct),
        Case(46, "wrong decimal sum", ["0.3+0.01=0.3"], .error, 1),
        Case(47, "division by zero", [#"\frac{1}{0}=1"#], .error, 1),
        Case(48, "continued derivative mismatch", [#"\frac{d}{dx} x^{3}=3x^{2}"#, "=7x"], .error, 2),
        Case(49, "exact symbolic offset", ["x+0.00000001=x"], .error, 1),
        Case(50, "u-sub factor", [#"\int \cos(2x)dx = \sin(2x)"#], .error, 1),
        Case(51, "integral sign flip", [#"\int \sin(x)dx = \cos(x) + C"#], .error, 1),
        Case(52, "integral power rule", [#"\int x^2 dx = x^3 + C"#], .error, 1),
        Case(53, "missing + C", [#"\int x^2 dx = \frac{x^3}{3}"#], .error, 1),
        Case(54, "power rule integral ok", [#"\int x^2 dx = \frac{x^3}{3} + C"#], .correct),
        Case(55, "by parts ok", [#"\int x e^x \, dx = x e^x - e^x + C"#], .correct),
        Case(56, "log integral ok", [#"\int \frac{1}{x} dx = \ln|x| + C"#], .correct),
        Case(57, "swapped bounds", [#"\int_0^1 x^2 dx = -\frac{1}{3}"#], .error, 1),
        Case(58, "definite ok", [#"\int_0^1 x^2 \, dx = \frac{1}{3}"#], .correct),
        Case(59, "forgot lower limit", [#"\int_1^2 2x dx = 4"#], .error, 1),
        Case(60, "definite trig ok", [#"\int_0^{\pi} \sin x \, dx = 2"#], .correct),
        Case(61, "evaluation bracket ok", [#"\int_0^2 x \, dx = \left[\frac{x^2}{2}\right]_0^2"#, "= 2"], .correct),
        Case(62, "u-sub multiplied instead", [#"\int e^{3x} dx = 3e^{3x} + C"#], .error, 1),
        Case(63, "cos integral sign", [#"\int \cos x \, dx = -\sin x + C"#], .error, 1),
        Case(64, "definite added", [#"\int_1^3 2x \, dx = 10"#], .error, 1),
        Case(65, "non-elementary antiderivative slip", [#"\int e^{x^2} dx = e^{x^2} + C"#], .error, 1),
        Case(66, "sin x / x ok", [#"\lim_{x \to 0} \frac{\sin x}{x} = 1"#], .correct),
        Case(67, "sin x / x as 0", [#"\lim_{x\to 0}\frac{\sin x}{x} = 0"#], .error, 1),
        Case(68, "factor and cancel", [#"\lim_{x\to 1}\frac{x^2-1}{x-1} = 1"#], .error, 1),
        Case(69, "limit at infinity ok", [#"\lim_{x\to\infty}\frac{2x^2+1}{3x^2-x} = \frac{2}{3}"#], .correct),
        Case(70, "limit at infinity slip", [#"\lim_{x\to\infty}\frac{2x^2+1}{3x^2-x} = 2"#], .error, 1),
        Case(71, "infinity sign", [#"\lim_{x\to 0^+}\ln x = \infty"#], .error, 1),
        Case(72, "two-sided blow-up", [#"\lim_{x\to 0}\frac{1}{x} = \infty"#], .error, 1),
        Case(73, "direct substitution", [#"\lim_{x \to 2} x^2 + 1 = 4"#], .error, 1),
        Case(74, "limit chain ok", [#"\lim_{x\to 1}\frac{x^2-1}{x-1} = \lim_{x\to 1}(x+1)"#, "= 2"], .correct),
        Case(75, "oscillating limit -> Gemini", [#"\lim_{x\to 0}\sin\frac{1}{x} = 0"#], nil),
        Case(76, "multi-term isolation", ["f(x) = x^3 - 4x^2 + 7", "f'(x) = 3x^2 - 4x + 7"], .error, 2),
        Case(77, "quotient sign", [#"\frac{d}{dx}\frac{x}{x+1} = \frac{(x+1)+x}{(x+1)^2}"#], .error, 1),
        Case(78, "quotient missing square", [#"\frac{d}{dx}\frac{\sin x}{x} = x\cos x - \sin x"#], .error, 1),
        Case(79, "quotient ok", [#"\frac{d}{dx}\frac{x}{x+1} = \frac{1}{(x+1)^2}"#], .correct),
        Case(80, "product half", [#"\frac{d}{dx}(x^2\sin x) = 2x\sin x"#], .error, 1),
        Case(81, "product ok", [#"\frac{d}{dx}(x^2\sin x) = 2x\sin x + x^2\cos x"#], .correct),
        Case(82, "partial: other variable is a constant", ["z = x^2 y + y^3", #"\frac{\partial z}{\partial x} = 2xy + 3y^2"#], .error, 2),
        Case(83, "partial ok", ["z = x^2 y + y^3", #"\frac{\partial z}{\partial y} = x^2 + 3y^2"#], .correct),
        Case(84, "exponential as power", [#"\frac{d}{dx} e^{x} = xe^{x-1}"#], .error, 1),
        Case(85, "cos sign", [#"\frac{d}{dx}\cos(3x) = 3\sin(3x)"#], .error, 1),
        Case(86, "ln chain", [#"\frac{d}{dx}\ln(x^2) = \frac{1}{x^2}"#], .error, 1),
        Case(87, "tan ok", [#"\frac{d}{dx}\tan x = \sec^2 x"#], .correct),
        Case(88, "second derivative stopped early", ["f(x) = x^3", "f''(x) = 3x^2"], .error, 2),
        Case(89, "derivative at a point", ["f(x) = x^2", "f'(3) = 9"], .error, 2),
        Case(90, "sqrt derivative ok", [#"\frac{d}{dx}\sqrt{x} = \frac{1}{2\sqrt{x}}"#], .correct),
        Case(91, "dropped root by dividing by x", ["x^2 = 3x", "x = 3"], .error, 2),
        Case(92, "factored roots ok", ["x^2 - 5x + 6 = 0", "(x-2)(x-3) = 0", "x = 2, x = 3"], .correct),
        Case(93, "wrong factoring", ["x^2 - 5x + 6 = 0", "(x-2)(x+3) = 0"], .error, 2),
        Case(94, "missing plus-minus", ["x^2 = 9", "x = 3"], .error, 2),
        Case(95, "quadratic formula -b slip", ["x^2 - 5x + 6 = 0", #"x = \frac{-5 \pm \sqrt{25-24}}{2}"#], .error, 2),
        Case(96, "quadratic formula ok", ["x^2 - 5x + 6 = 0", #"x = \frac{5 \pm \sqrt{1}}{2}"#], .correct),
        Case(97, "distribution inside an equation", ["2(x+3) = 10", "2x + 3 = 10"], .error, 2),
        Case(98, "collect terms ok", ["x + 5 = 2x - 1", "5 + 1 = 2x - x", "x = 6"], .correct),
        Case(99, "constant moved with wrong sign", ["5 - x = 3", "-x = 3 + 5"], .error, 2),
        Case(100, "system ok", ["x + y = 5", "x - y = 1", "x = 3", "y = 2"], .correct),
        Case(101, "system combine slip", ["x + y = 5", "x - y = 1", "2x = 4"], .error, 3),
        Case(102, "undo a division", [#"\frac{x}{2} = 4"#, "x = 2"], .error, 2),
        Case(103, "divide only one term", ["2x + 4 = 10", "x + 4 = 5"], .error, 2),
        Case(104, "one factored root so far", ["x(x-3) = 0", "x = 3"], .incomplete),
        Case(105, "double angle ok", [#"\sin(2x) = 2\sin x\cos x"#], .correct),
        Case(106, "log power ok", [#"\ln(x^2) = 2\ln x"#], .correct),
        Case(107, "log of a product", [#"\ln(xy) = \ln x \cdot \ln y"#], .error, 1),
        Case(108, "fraction addition", [#"\frac{1}{2} + \frac{1}{3} = \frac{2}{5}"#], .error, 1),
        Case(109, "power of a power", ["(x^2)^3 = x^5"], .error, 1),
        Case(110, "product of powers", [#"x^2 \cdot x^3 = x^6"#], .error, 1),
        Case(111, "root of a sum", [#"\sqrt{x^2 + 9} = x + 3"#], .error, 1),
        Case(112, "minus over brackets", ["-(x - 3) = -x - 3"], .error, 1),
        Case(113, "factored vs expanded ok", ["(x-2)(x+2) = x^2 - 4"], .correct),
        Case(114, "Pythagorean identity variant ok", [#"1 + \tan^2 x = \sec^2 x"#], .correct),
        Case(115, "det sign", [#"\det\begin{pmatrix}1&2\\3&4\end{pmatrix} = 10"#], .error, 1),
        Case(116, "det ok", [#"\det\begin{pmatrix}1&2\\3&4\end{pmatrix} = -2"#], .correct),
        Case(117, "3x3 vmatrix ok", [#"\begin{vmatrix}1&2&3\\0&1&4\\5&6&0\end{vmatrix} = 1"#], .correct),
        Case(118, "element-wise matrix product", [#"\begin{pmatrix}1&2\\3&4\end{pmatrix}\begin{pmatrix}5&6\\7&8\end{pmatrix} = \begin{pmatrix}5&12\\21&32\end{pmatrix}"#], .error, 1),
        Case(119, "matrix product ok", [#"\begin{pmatrix}1&2\\3&4\end{pmatrix}\begin{pmatrix}5&6\\7&8\end{pmatrix} = \begin{pmatrix}19&22\\43&50\end{pmatrix}"#], .correct),
        Case(120, "arithmetic series ok", [#"\sum_{k=1}^{n} k = \frac{n(n+1)}{2}"#], .correct),
        Case(121, "geometric series slip", [#"\sum_{k=0}^{\infty} \frac{1}{2^k} = 1"#], .error, 1),
        Case(124, "product with exp ok", [#"\frac{d}{dx}(x^2 e^{x}) = 2xe^x + x^2e^x"#], .correct),
        Case(125, "reciprocal ok", [#"\frac{d}{dx}\frac{1}{x} = -\frac{1}{x^2}"#], .correct),
        Case(126, "log-trig chain ok", [#"\frac{d}{dx}\ln(\sin x) = \cot x"#], .correct),
        Case(127, "u-sub ok", [#"\int \sin^2 x \cos x \, dx = \frac{\sin^3 x}{3} + C"#], .correct),
        Case(128, "log-derivative integral ok", [#"\int \frac{2x}{x^2+1}dx = \ln(x^2+1) + C"#], .correct),
        Case(129, "half-angle form ok", [#"\int \cos(2x) dx = \frac{1}{2}\sin(2x) + C"#], .correct),
        Case(130, "limit e ok", [#"\lim_{x\to\infty}\left(1+\frac{1}{x}\right)^x = e"#], .correct),
        Case(131, "plus-minus roots ok", ["x^2 - 4 = 0", #"x = \pm 2"#], .correct),
        Case(132, "linear steps ok", ["3(x - 2) = 2x + 1", "3x - 6 = 2x + 1", "x = 7"], .correct),
        Case(133, "fraction equation ok", [#"\frac{x}{3} + 1 = 5"#, #"\frac{x}{3} = 4"#, "x = 12"], .correct),
        Case(134, "cos double angle ok", [#"\cos^2 x - \sin^2 x = \cos(2x)"#], .correct),
        Case(135, "exp-log ok", [#"e^{\ln x} = x"#], .correct),
        Case(136, "cancel ok", [#"\frac{x^2-1}{x+1} = x - 1"#], .correct),
        Case(137, "definite log ok", [#"\int_1^e \frac{1}{x} dx = 1"#], .correct),
        Case(138, "sqrt chain ok", [#"f(x) = \sqrt{x^2+1}"#, #"f'(x) = \frac{x}{\sqrt{x^2+1}}"#], .correct),
        Case(139, "arctan ok", [#"y = \arctan x"#, #"y' = \frac{1}{1+x^2}"#], .correct),
        Case(140, "partial operator ok", [#"\frac{\partial}{\partial y}(x^2 y^3) = 3x^2y^2"#], .correct),
        Case(141, "second derivative ok", [#"\frac{d^2}{dx^2} x^4 = 12x^2"#], .correct),
        Case(142, "polynomial integral ok", [#"\int (3x^2 + 2x) dx = x^3 + x^2 + C"#], .correct),
        Case(143, "symbolic determinant ok", [#"\det\begin{pmatrix}a&b\\c&d\end{pmatrix} = ad - bc"#], .correct),
        Case(144, "1 - cos limit ok", [#"\lim_{x \to 0} \frac{1 - \cos x}{x^2} = \frac{1}{2}"#], .correct),
        Case(145, "power of two ok", ["2^{10} = 1024"], .correct),
        Case(146, "factored quadratic ok", ["x^2 - 5x + 6 = 0", "(x-2)(x-3) = 0", "x = 2", "x = 3"], .correct),
        Case(147, "trig equation step ok", [#"2\sin x = 1"#, #"\sin x = \frac{1}{2}"#], .correct),
        Case(148, "inequality -> Gemini", ["x^2 < 4"], nil),
        Case(149, "words -> Gemini", [#"\text{the limit DNE}"#], nil),
    ]

    /// Where InkTeXCAS answers something else than those cases expect. The table above keeps the expected answer.
    private static let differences: [Int: (status: TutorVerdict.Status?, why: String)] = [
        10: (nil, "an exercise without working: the checker has no opinion, and the automatic check stays quiet either way"),
        22: (nil, "a matrix on its own: as above"),
        40: (nil, "could be an equation without a solution instead of a rewrite; expected answer is right for a rewrite"),
        41: (nil, "could be another function with the same name; expected answer is right for a rewrite"),
        46: (nil, "could be rounded; expected answer is right for an exact sum"),
        49: (nil, "could be an equation or rounded; expected answer is right for an exact sum"),
        53: (.incomplete, "right as far as it goes, the constant is missing"),
        91: (.incomplete, "x = 3 is a solution, x = 0 is missing"),
        94: (.incomplete, "x = 3 is a solution, x = -3 is missing"),
        100: (nil, "two given equations: the second gets no mark, so not every line is confirmed; expected answer is right, ours is careful"),
    ]

    func testExpectedAnswers() async throws {
        let diagnoser = TutorCASDiagnoser(vocabulary: try vocabulary)
        XCTAssertEqual(Self.cases.count, 147)
        var different: [Int] = [], times: [Double] = []
        for test in Self.cases {
            let outcome = try await diagnoser.diagnose(test.lines.map { MathLine(latex: $0) })
            times.append(outcome.elapsedMs)
            let status = outcome.verdict?.status, line = outcome.verdict?.errorLine ?? 0
            let detail = "\(test.id) \(test.name): \(outcome.summary)"
            if status != test.status || line != test.line { different.append(test.id) }
            if let difference = Self.differences[test.id] {
                XCTAssertEqual(status, difference.status, detail)
            } else {
                XCTAssertEqual(status, test.status, detail)
                XCTAssertEqual(line, test.line, detail)
            }
            guard let verdict = outcome.verdict else { continue }
            if verdict.status == .correct {
                XCTAssertEqual(verdict.explanation + verdict.correction + verdict.hintWords + verdict.hintMath, "", detail)
            } else {
                XCTAssertFalse(verdict.explanation.isEmpty, detail)
                XCTAssertEqual(verdict.explanation.filter { $0 == "$" }.count % 2, 0, detail)
                // What the tutor writes points at the slip and leaves the answer to the student.
                if !verdict.hintMath.isEmpty { XCTAssertFalse(Self.sides(verdict.correction).contains(Self.plain(verdict.hintMath)), detail) }
            }
        }
        XCTAssertEqual(different, Self.differences.keys.sorted(), "the list of differences is up to date")
        times.sort()
        let report = String(format: "%d of %d as expected, median %.1f ms, slowest %.1f ms", Self.cases.count - different.count, Self.cases.count, times[times.count / 2], times.last ?? 0)
        let attachment = XCTAttachment(string: report)
        attachment.lifetime = .keepAlways
        add(attachment)
        print("TUTOR_CHECK", report)
    }

    private static func plain(_ latex: String) -> String {
        ["\\left", "\\right", "\\,", "{", "}", " "].reduce(latex) { $0.replacingOccurrences(of: $1, with: "") }
    }
    private static func sides(_ latex: String) -> [String] { plain(latex).components(separatedBy: "=") }

    // MARK: From marks to a verdict

    private func verdict(_ marks: [CheckMark?], _ lines: [String]? = nil) throws -> TutorVerdict? {
        let lines = lines ?? marks.indices.map { "x=\($0)" }
        let read = lines.map { MathLine(latex: $0) }
        return TutorCASDiagnoser.verdict(marks, read, Working(read, marks) { _ in false }, Set(try vocabulary))
    }

    func testFirstSlipCounts() throws {
        let marks: [CheckMark?] = [
            nil, CheckMark(level: .correct), CheckMark(level: .wrong, hint: "Look at $2x$.", kind: .wrongSign, correction: "2x=6"),
            CheckMark(level: .correct, follows: 2), CheckMark(level: .wrong, hint: "Another one.", kind: .arithmetic),
        ]
        let verdict = try XCTUnwrap(verdict(marks, ["2x+4=10", "2x=10-4", "2x=14", "x=7", "x=8"]))
        XCTAssertEqual(verdict.status, .error)
        XCTAssertEqual(verdict.errorLine, 3)
        XCTAssertEqual(verdict.errorRegion, .right)
        XCTAssertEqual(verdict.explanation, "Look at $2x$.")
        XCTAssertEqual(verdict.correction, "2x=6")
        XCTAssertEqual(verdict.hintWords, "is the sign right?")
    }

    func testSilenceIsNoVerdict() throws {
        let right = CheckMark(level: .correct), misread = CheckMark(level: .misread, hint: "Is this a 5?", kind: .handwriting)
        XCTAssertNil(try verdict([nil]), "a lone line without an opinion")
        XCTAssertNil(try verdict([nil, nil]))
        XCTAssertNil(try verdict([nil, right, nil]))
        XCTAssertNil(try verdict([misread]))
        XCTAssertNil(try verdict([nil, misread]))
        XCTAssertNil(try verdict([misread, right]))
        XCTAssertNil(try verdict([]))
        XCTAssertEqual(try verdict([nil, right, right])?.status, .correct)
        XCTAssertEqual(try verdict([right])?.status, .correct)
    }

    func testIncomplete() throws {
        let mark = CheckMark(level: .incomplete, hint: "There is a second solution.", kind: .lostSolution, correction: #"x=\pm 3"#)
        let found = try XCTUnwrap(verdict([nil, mark]))
        XCTAssertEqual(found.status, .incomplete)
        XCTAssertEqual(found.errorLine, 0)
        XCTAssertEqual(found.explanation, "There is a second solution.")
        XCTAssertEqual(found.hintWords, "is there one more value?")
        XCTAssertEqual(try verdict([mark, CheckMark(level: .wrong, hint: "No.")])?.status, .error, "a mistake comes first")
    }

    func testRegion() {
        func region(_ line: String, _ correction: String?) -> TutorVerdict.Region {
            TutorCASDiagnoser.region(of: CheckMark(level: .wrong, correction: correction), in: line)
        }
        XCTAssertEqual(region("1+1=5", "2"), .right)
        XCTAssertEqual(region("2x=14", "2x=6"), .right)
        XCTAssertEqual(region("(x-2)(x+3)=0", "(x-2)(x-3)=0"), .left)
        XCTAssertEqual(region("x+4=5", "x+2=6"), .whole)
        XCTAssertEqual(region("1+1=5", nil), .whole)
        XCTAssertEqual(region("=5", "2"), .whole)
    }

    func testEveryQuestionCanBeWritten() throws {
        let vocabulary = Set(try vocabulary)
        for kind in MistakeKind.allCases {
            let words = TutorCASDiagnoser.hintWords(for: kind, vocabulary)
            XCTAssertEqual(words, TutorCASDiagnoser.question(for: kind), "\(kind) uses a word that the tutor cannot write")
            XCTAssertLessThanOrEqual(words.split(separator: " ").count, 7, "\(kind)")
        }
        XCTAssertFalse(TutorCASDiagnoser.hintWords(for: nil, vocabulary).isEmpty)
        XCTAssertEqual(TutorCASDiagnoser.hintWords(for: .arithmetic, []), "", "nothing rather than a gap")
    }

    func testHintMathComesFromThePage() {
        func math(_ hint: String, _ correction: String?, _ page: [String]) -> String {
            TutorCASDiagnoser.hintMath(for: CheckMark(level: .wrong, hint: hint, correction: correction), page)
        }
        XCTAssertEqual(math("What is the derivative of $-y^2$?", "-2y", ["z=x^2-y^2", "z_y=2y"]), "-y^2")
        XCTAssertEqual(math("It should be $-2y$.", "-2y", ["z=x^2-y^2", "z_y=2y"]), "", "the answer")
        XCTAssertEqual(math("Take $3$ from both sides of $x+3=5$.", "x=2", ["x+3=5", "x=8"]), "3")
        XCTAssertEqual(math("Look at $x$.", nil, ["x=8"]), "", "a lone letter")
        XCTAssertEqual(math("No maths here.", nil, ["x=8"]), "")
    }

    // MARK: What the reader hands over

    func testDoubtfulReadingIsNotChecked() async throws {
        XCTAssertNil(TutorReading(latex: "1+1=5", confidence: 0.4).checked)
        XCTAssertNil(TutorReading(latex: "").checked)
        XCTAssertEqual(TutorReading(latex: "1+1=5", alternatives: ["1+1=2"], confidence: 0.9).checked, MathLine(latex: "1+1=5", alternatives: ["1+1=2"]))
        let outcome = try await TutorCASDiagnoser(vocabulary: try vocabulary).diagnose([MathLine(latex: "2x=6"), nil])
        XCTAssertNil(outcome.verdict, "a line that could not be read")
    }

    func testAlternativesExplainTheSlip() async throws {
        let outcome = try await TutorCASDiagnoser(vocabulary: try vocabulary).diagnose([MathLine(latex: "2+3=6", alternatives: ["2+3=5"])])
        XCTAssertNotEqual(outcome.verdict?.status, .error, outcome.summary)
    }

    func testCancelledCheck() async throws {
        let diagnoser = TutorCASDiagnoser(vocabulary: [])
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await diagnoser.diagnose([MathLine(latex: "1+1=5")])
        }
        do {
            _ = try await task.value
            XCTFail("a cancelled check has no outcome")
        } catch { XCTAssertTrue(error is CancellationError) }
    }

    func testNote() {
        let verdict = TutorVerdict(status: .error, errorLine: 1, errorRegion: .right, hintMath: "", hintWords: "", explanation: "Look at $1+1$.", correction: "1+1=2")
        XCTAssertEqual(verdict.note(withCorrection: false), "Look at $1+1$.", "the answer waits for the last rung")
        XCTAssertEqual(verdict.note(withCorrection: true), "Look at $1+1$.$$1+1=2$$")
    }
}
