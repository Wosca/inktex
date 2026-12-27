import Foundation
import InkTeXCAS
import XCTest

/// Input that nobody means to write: the recogniser can come up with anything, and a page is checked while it is being written.
final class RobustnessTests: XCTestCase {
    /// The time that this thread worked, so that other programs on a busy machine do not count.
    private func milliseconds(_ body: () -> Void) -> Double {
        func now() -> Double {
            var time = timespec()
            clock_gettime(CLOCK_THREAD_CPUTIME_ID, &time)
            return Double(time.tv_sec) * 1e3 + Double(time.tv_nsec) / 1e6
        }
        let start = now()
        body()
        return now() - start
    }

    /// The longest that one line may take, with room for a busy machine.
    private var limit: Double {
        #if DEBUG
        return 4000
        #else
        return 150
        #endif
    }

    /// Two axes and a parabola.
    private static let sketch: [[CGPoint]] = [
        (0...40).map { CGPoint(x: 5 * Double($0), y: 100) }, (0...40).map { CGPoint(x: 100, y: 5 * Double($0)) },
        (-20...20).map { CGPoint(x: 100 + 4 * Double($0), y: 100 - Double($0 * $0) / 4) },
    ]

    func testUnfinishedAndBrokenLines() {
        let lines = [
            "", " ", "=", "==", "+", "-", "x=", "=x", "2x+", "2x+=", "(", ")", "((x+1)", "(x+1))", "[", "]", "\\{", "\\}", "|", "||", "|x", "x|", "{", "}", "{{x}", "\\", "\\\\", "^", "_", "x^", "x_", "x^{", "^{2}", "_{1}", "x^^2", "x^{2}^{3}", "x__1",
            "\\frac", "\\frac{}", "\\frac{}{}", "\\frac{1}", "\\frac{1}{", "\\frac{x}{}", "\\frac{}{x}=2", "\\sqrt", "\\sqrt{}", "\\sqrt[", "\\sqrt[3]", "\\sqrt[]{x}", "\\int", "\\int dx", "\\int_{0}", "\\int_{0}^{1}", "\\int_{0}^{1}x", "\\int x", "\\int d", "\\sum", "\\sum_{n}", "\\sum_{n=1}^{\\infty}",
            "\\prod_{k}^{n}", "\\lim", "\\lim_{x\\to}", "\\lim_{x\\to 0}", "\\lim_{x}x", "\\sin", "\\sin=1", "\\sin^{-1}", "\\sin^{2}=1", "\\log_{}", "\\log_{2}", "\\ln", "\\ln=", "\\frac{d}{dx}", "\\frac{d}{dx}=", "\\frac{dy}{}", "\\frac{d^{2}}{dx}", "f(", "f()", "f()=1", "f(x)=", "f^{\\prime}", "f'", "'",
            "\\begin{matrix}", "\\end{matrix}", "\\begin{pmatrix}1&2\\\\3\\end{pmatrix}", "\\begin{pmatrix}\\end{pmatrix}", "\\begin{cases}x+y=1\\end{cases}", "\\begin{cases}", "\\begin{array}{c}1\\end{array}", "&", "1&2", "\\pmod", "x\\equiv 2\\pmod", "\\binom{n}", "\\binom{}{}", "\\overline{}", "\\vec{}", "\\hat",
            "\\left(", "\\right)", "\\left(x\\right]", "\\text{", "\\text{}", "\\text{so }", "\\cancel{x}", "\\cancel{", "x=1 or", "or", "x\\in", "x\\in\\{", "x\\in(", "x\\in(1,", "x\\in(1,2", "\\in\\mathbb{R}", "\\Rightarrow", "\\Rightarrow x=1", "x=1\\Rightarrow", "\\therefore", "0<", "0<x<", "<x<2", "x\\neq", "\\pm", "x=\\pm", "x=1\\pm",
            "1.2.3", "1..2", ".", ",", ",,", "1,,2", ";", ":", "x:", ":2", "!", "!x", "\\%", "\\%x", "^{\\circ}", "\\unknown", "\\unknown{x}=2", "\u{0}", "\u{feff}x=1", "é=2", "日本", "x=１", "😀", "x\u{301}=2", "\\mathbb{", "\\mathrm{}", "a\\,", "\\quad", "\\;\\;",
        ]
        for (i, line) in lines.enumerated() {
            for page in [[line], ["x^{2}=9", line], [line, "x=3"], [line, line], [line, lines[(i * 7 + 3) % lines.count]]] {
                let marks = StepChecker().check(page.map { MathLine(latex: $0) })
                XCTAssertEqual(marks.count, page.count)
                // Nothing that is not finished is called wrong.
                XCTAssertNotEqual(StepChecker().check([MathLine(latex: line)])[0]?.level, .wrong, line)
            }
            _ = GraphChecker.check(ink: Self.sketch, labels: [.init(id: 1, bounds: CGRect(x: 160, y: 10, width: 60, height: 24), latex: line)])
        }
    }

    func testEmptyPages() {
        XCTAssertEqual(StepChecker().check([]).count, 0)
        XCTAssertEqual(StepChecker().check([nil]), [nil])
        XCTAssertEqual(StepChecker().check([nil, nil, MathLine(latex: "x=1"), nil]).compactMap { $0 }.count, 0)
        // What could not be read says nothing about the steps around it.
        XCTAssertNil(StepChecker().check([MathLine(latex: "2x=8"), nil, MathLine(latex: "y=3")])[2])
    }

    func testNesting() {
        func nested(_ open: String, _ close: String, _ depth: Int, _ inside: String = "x") -> String { String(repeating: open, count: depth) + inside + String(repeating: close, count: depth) }
        for depth in [10, 40, 200, 3000] {
            for text in [
                nested("(", ")", depth), nested("{", "}", depth), nested("\\frac{1}{1+", "}", depth), nested("\\frac{", "}{2}", depth), nested("\\sqrt{1+", "}", depth), nested("x^{", "}", depth), nested("\\sin(", ")", depth), nested("|", "|", depth), nested("-(", ")", depth),
                nested("\\left(", "\\right)", depth), nested("\\int_{0}^{1}", "dx", depth), nested("\\begin{pmatrix}", "\\end{pmatrix}", depth), nested("\\frac{d}{dx}(", ")", depth), nested("\\text{", "}", depth), nested("\\ln(", ")", depth), nested("\\sum_{n=1}^{3}(", ")", depth),
            ] {
                let time = milliseconds { _ = StepChecker().check([MathLine(latex: "y=" + text), MathLine(latex: "=" + text), MathLine(latex: text + "=2")]) }
                XCTAssertLessThan(time, 3 * limit, String(text.prefix(40)))
            }
        }
    }

    func testLongAndLargeInput() {
        let digits = String(repeating: "7", count: 4000), sum = (1...800).map { "x_{\($0)}" }.joined(separator: "+"), product = (1...60).map { "(x+\($0))" }.joined()
        let rows = (0..<24).map { i in (0..<24).map { "\(($0 * 7 + i * 3) % 11)" }.joined(separator: "&") }.joined(separator: "\\\\"), matrix = "\\begin{pmatrix}\(rows)\\end{pmatrix}"
        let pages: [[String]] = [
            [digits + "+1", "=" + digits], ["\\frac{\(digits)}{3}", "=x"], [digits + "x=1", "x=0"], ["0.\(digits)=x", "x=1"], [sum, "=" + sum + "+1"], [sum + "=0", sum + "=1"], [product, "=x^{60}+1"], [product + "=0", "x=-1"], ["(x+1)^{500}", "=x^{500}+1"], ["(a+b+c+d+e)^{40}", "=a^{40}"],
            ["x^{1100}-1", "=(x^{50}-1)(x^{50}+1)"], ["9^{9^{9^{9}}}", "=1"], ["9^{9^{9^{9}}}=x", "x=2"], ["2^{100000}", "=1"], ["1000!", "=1"], ["100000!", "=0"], ["\\binom{1000}{500}", "=1"], ["\\sum_{n=1}^{1000000}n^{2}", "=1"], ["\\sum_{n=1}^{\\infty}\\frac{1}{n}", "=2"], ["\\prod_{n=1}^{100000}n", "=1"], ["\\sqrt{\(digits)}", "=1"],
            ["\\int_{0}^{1000}\\sin(x^{2})dx", "=1"], ["\\int_{0}^{1}\\int_{0}^{1}\\int_{0}^{1}\\sin(xyz)dxdydz", "=1"], ["\\int\\frac{\\sin(e^{x^{2}})}{\\ln(x+\\sqrt{x})}dx", "=x+C"], ["\\frac{d^{40}}{dx^{40}}\\sin(x^{2})\\cos(x^{3})e^{x}", "=1"], ["\\lim_{x\\to 0}\\frac{\\sin(\\sin(\\sin(x)))-x}{x^{3}}", "=1"],
            ["\(matrix)\(matrix)", "=\(matrix)"], ["\\det\(matrix)", "=1"], ["\(matrix)^{-1}", "=\(matrix)"], ["x^{37}-5x^{21}+3x^{7}-11=0", "x=1"], ["\\sin(50x)\\cos(30x)=\\frac{1}{3}", "x=1"], ["\\tan x=x", "x=0"], ["x^{x^{x}}=2", "x=1"], ["|||x-1|-2|-3|=1", "x=7"], ["a^{2}+b^{2}=c^{2}\\pmod{1000003}", "a=b"],
            [(1...300).map { "x=\($0)" }.joined(separator: "="), "x=1"], [(1...200).map { "x=\($0)" }.joined(separator: ",")], [String(repeating: "\\pm 1", count: 40), "=1"], [String(repeating: "x\\Rightarrow ", count: 200) + "x"], ["x\\in\\{" + (1...500).map(String.init).joined(separator: ",") + "\\}", "x=1"],
        ]
        for page in pages {
            let time = milliseconds { _ = StepChecker().check(page.map { MathLine(latex: $0) }) }
            XCTAssertLessThan(time, Double(page.count) * limit, String(page[0].prefix(60)))
        }
    }

    /// Real pages with a token dropped, doubled or swapped, always the same ones.
    func testDamagedPages() throws {
        var random = Steps(state: 20), tokens: [String] = [], damaged: [[MathLine]] = []
        for page in try Page.sample(every: 1, inDebug: 9) {
            for line in page.lines { tokens += Self.tokens(line.latex) }
            if tokens.count > 4000 { tokens.removeFirst(tokens.count - 4000) }
            var lines = page.lines
            for i in lines.indices where random.next(3) == 0 {
                var parts = Self.tokens(lines[i].latex)
                guard !parts.isEmpty else { continue }
                let at = random.next(parts.count)
                switch random.next(4) {
                case 0: parts.remove(at: at)
                case 1: parts.insert(parts[at], at: at)
                case 2: parts[at] = tokens[random.next(tokens.count)]
                default: parts.removeLast(random.next(parts.count))
                }
                lines[i] = MathLine(latex: parts.joined(), alternatives: lines[i].alternatives)
            }
            damaged.append(lines)
        }
        XCTAssertGreaterThan(damaged.count, 500)
        DispatchQueue.concurrentPerform(iterations: damaged.count) { i in
            let lines = damaged[i], time = milliseconds { XCTAssertEqual(StepChecker().check(lines).count, lines.count) }
            XCTAssertLessThan(time, Double(lines.count) * limit, lines.map(\.latex).joined(separator: " ;; "))
        }
    }

    /// Texts are the same every time, also in another process with other hash values: roots go below the line in a fixed order.
    func testTextsAreTheSameEveryTime() {
        for _ in 0..<20 {
            let marks = StepChecker().check([MathLine(latex: "y=\\sqrt{\\frac{x}{a}}"), MathLine(latex: "y^{\\prime}=\\frac{1}{\\sqrt{ax}}")])
            XCTAssertEqual(marks[1]?.correction, "\\frac{1}{2\\sqrt{ax}}")
        }
    }

    /// The app checks pages in a task, and such threads have a small stack.
    func testThreadsWithASmallStack() async {
        let deep = String(repeating: "(1+", count: 60) + "x" + String(repeating: ")", count: 60)
        await withTaskGroup(of: [CheckMark?].self) { group in
            let shared = StepChecker()
            for i in 0..<24 {
                group.addTask {
                    let checker = i % 2 == 0 ? shared : StepChecker()
                    return checker.check([MathLine(latex: "y=" + deep), MathLine(latex: "3(x+\(i % 6 + 1))=14"), MathLine(latex: "3x+\(i % 6 + 1)=14")])
                }
            }
            for await marks in group { XCTAssertEqual(marks[2]?.kind, .partialDistribution) }
        }
    }

    /// The same page always gets the same marks, also line by line and after a change further up.
    func testMarksDoNotDependOnTheOrderOfChecks() throws {
        let shared = StepChecker(milliseconds: Page.patience)
        for page in try Page.sample(every: 5, inDebug: 67) {
            for n in 1...page.lines.count { _ = shared.check(Array(page.lines.prefix(n))) }
            _ = shared.check([MathLine(latex: "x+1=2")] + page.lines)
            XCTAssertEqual(Page.letters(shared.check(page.lines)), page.marks, page.text)
        }
    }

    private static func tokens(_ latex: String) -> [String] {
        var result: [String] = [], rest = Substring(latex)
        while let first = rest.first {
            var token = String(first)
            rest.removeFirst()
            if first == "\\" {
                while let next = rest.first, next.isLetter, next.isASCII {
                    token.append(next)
                    rest.removeFirst()
                }
                if token.count == 1, let next = rest.popFirst() { token.append(next) }
                if token.count > 2, rest.first?.isLetter == true { token += " " }
            }
            result.append(token)
        }
        return result
    }

    /// Numbers that look random and are the same every time.
    private struct Steps {
        var state: UInt64

        mutating func next(_ count: Int) -> Int {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return Int((state >> 33) % UInt64(count))
        }
    }
}
