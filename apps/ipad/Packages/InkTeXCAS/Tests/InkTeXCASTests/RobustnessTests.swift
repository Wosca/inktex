import Foundation
@testable import InkTeXCAS
import XCTest

/// Input that nobody means to write: the recogniser can come up with anything, and a page is checked while it is being written.
final class RobustnessTests: XCTestCase {
    /// The time that the checker's own thread worked, so that neither other programs on a busy machine nor checks that wait beside this one count.
    private func milliseconds(_ body: () -> Void) -> Double {
        func now() -> Double {
            var time = timespec()
            clock_gettime(CLOCK_THREAD_CPUTIME_ID, &time)
            return Double(time.tv_sec) * 1e3 + Double(time.tv_nsec) / 1e6
        }
        return Worker.shared.run {
            let start = now()
            body()
            return now() - start
        }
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
            "\\frac", "\\frac{}", "\\frac{}{}", "\\frac{1}", "\\frac{1}{", "2\\frac{1}{", "5\\,\\frac{1}{\\text{", "\\frac{x}{}", "\\frac{}{x}=2", "\\sqrt", "\\sqrt{}", "\\sqrt[", "\\sqrt[3]", "\\sqrt[]{x}", "\\int", "\\int dx", "\\int_{0}", "\\int_{0}^{1}", "\\int_{0}^{1}x", "\\int x", "\\int d", "\\sum", "\\sum_{n}", "\\sum_{n=1}^{\\infty}",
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

    /// Pages as in the corpus, `;;` between two lines. Every line gets its place in the answer, and none takes long.
    private func check(_ pages: [String]) {
        for page in pages {
            let lines = page.components(separatedBy: " ;; ").map { MathLine(latex: $0) }
            let time = milliseconds { XCTAssertEqual(StepChecker().check(lines).count, lines.count) }
            XCTAssertLessThan(time, Double(lines.count) * limit, String(page.prefix(60)))
        }
    }

    /// A line that starts with `=` has no left side, whatever stands above it.
    func testLinesWithoutALeftSide() {
        check([
            #"\vec{a}=\begin{pmatrix}1\\2\end{pmatrix} ;; =2s"#,
            #"P(1|2) ;; 3a+2a ;; =5a"#,
            #"A(1|2) ;; f(x)=x^2 ;; f'(x) ;; =2x"#,
            #"A=\begin{pmatrix}1&2\\3&4\end{pmatrix} ;; 5x-3x ;; =2x"#,
            #"A=\begin{pmatrix}2&1\\1&2\end{pmatrix} ;; 3km ;; =300m"#,
            #"A(1,2,3), B(4,6,3) ;; 3a+2a ;; =5a"#,
            #"A=\begin{pmatrix}2&1\\1&2\end{pmatrix} ;; \lambda=3 ;; v=\begin{pmatrix}1\\1\end{pmatrix} ;; Av=\begin{pmatrix}3\\3\end{pmatrix} ;; =3v"#,
            #"A\cap B=B ;; =\{1\}"#,
            #"A\cup B=C ;; =\{1,2\}"#,
            #"A=\{1,2,3\} ;; B=\{2,3\} ;; A\cap B=B ;; =\{2,3\}"#,
            #"A=\{1,2,3\} ;; B\subset A ;; 5-3 ;; =2"#,
            #"A\cap B=A ;; 3x+2x ;; =5x"#,
            #"A\cup\emptyset=A ;; 5+3 ;; =8"#,
        ])
    }

    /// A letter with a value from above comes back as the letter of an integral, where the value does not go in.
    func testKnownValuesAndLettersThatAreBound() {
        check([
            #"x=13 ;; \int\frac{1}{x^{2}}dx ;; =\int x^{-2}dx ;; =-\frac{1}{x}+C"#,
            #"x=5 ;; \int\frac{dy}{1+y^{2}}=\int dx"#,
            #"y=2 ;; x=0 ;; \int y\,dy=\int x\,dx"#,
            #"k=3 ;; \sum_{k=1}^{n}k=\sum_{k=1}^{n}(n+1-k)"#,
            #"x=1 ;; h=2 ;; f(x)=\int\sin(x)dx ;; =\int_{0}^{h}\sin(x)dx+\int\sin(x)dx"#,
            #"t=4 ;; F(x)=\int_{0}^{x}f(t)dt ;; F'(x)=f(x) ;; =\int f(t)dt"#,
            #"y=\begin{pmatrix}1\\2\end{pmatrix} ;; y'=3"#,
            #"D=\begin{vmatrix}2&1\\5&3\end{vmatrix}=1 ;; x=\frac{D_x}{D}=23 ;; y=x^{x} ;; y'=x\cdot x^{x-1}"#,
        ])
    }

    /// The line that would be right is shorter than the one on the page.
    func testChangesAtTheEndOfTheLine() {
        check([
            #"2\sqrt{x+1}=x ;; =x^2"#,
            #"u=2x-1 ;; =u^3"#,
            #"f''(x)=3 ;; f(x)=x^{2}"#,
            #"m=\frac{(x+h)^{2}-x^{2}}{h} ;; m ;; =2x+h^{2}"#,
        ])
    }

    /// Lists and ranges whose length comes from the page.
    func testLongLists() {
        check([
            #"G=\mathbb{N} ;; x<99999999999999999999 ;; L=\{1,2,...,99\}"#,
            #"G=\mathbb{N} ;; x<10^{6} ;; L=\{1,2,\dots,999999\}"#,
            #"n>10^{25} ;; n\geq 10^{25}+1"#,
            #"n>10^{25} ;; n=10^{25}"#,
            #"x\in\mathbb{Z} ;; -10^{20}<x<10^{20} ;; x\in\{-1,0,1\}"#,
            #"n^{2}>10^{30} ;; n\geq 10^{15}+1"#,
        ])
    }

    /// Numbers near the largest one that fits a machine word, and beyond it.
    func testLargeNumbersInRules() {
        check([
            #"\frac{\sqrt{2}}{3037000500}=3"#,
            #"9000000000x=\sqrt{2} ;; x=0.77"#,
            #"E=\frac{\sqrt{5}}{9000000000}=4"#,
            #"c=3000000000 ;; t=\frac{\sqrt{2}}{4000000000} ;; t=5"#,
            #"6000000000\sin\beta=\sqrt{2} ;; \sin\beta=0.770"#,
            #"(x^{2})^{5000000000000000000}=1"#,
            #"(x^{100})^{100000000000000000}=1"#,
            #"x^{-9223372036854775808}=1"#,
            #"\sum_{i=1}^{9223372036854775807} i=0"#,
            #"\prod_{i=1}^{9223372036854775807} i=0"#,
            #"|A|=5000000000000000000 ;; 3|A|=5"#,
            #"F=20000mg ;; \frac{F}{4611686018427387904}=mg"#,
            #"\sqrt{(x-1)^{9223372036854775806}}=4"#,
            #"\sqrt{9223372036854775807a^2+9223372036854775807b^2}=1"#,
            #"P(X=9223372036854775807)=0.5"#,
            #"X\sim B(9223372036854775807,0.5) ;; P(X=3)=0.1"#,
            #"a_{9223372036854775807}=5 ;; a_{n}=2n"#,
            #"x\equiv 3\pmod{9223372036854775807} ;; x=3"#,
            #"5\frac{9223372036854775807}{2}=x"#,
            #"\binom{9223372036854775807}{2}=1"#,
            #"\sqrt[9223372036854775807]{x}=2"#,
            #"\log_{9223372036854775807}x=2"#,
            #"|A|=1000000000 ;; |A\cup B|=1000000000|A|+1000000000|A|"#,
            #"f(x)=x^{9223372036854775807} ;; f'(x)=9223372036854775807x^{9223372036854775806}"#,
        ])
    }

    /// Powers of powers, whose exponents no longer fit.
    func testLargeExponents() {
        check([
            #"(((((x^{8})^{8})^{8})^{8})^{8})^{2}=1"#,
            #"x^2^2^2^2^2^2^2^2^2^2^2^2^2^2^2^2=1"#,
            #"(x^{60000})(x^{60000})=1"#,
            #"x^{65535}\cdot x=x^{65536}"#,
            #"\frac{x^{65535}}{x^{-1}}=1"#,
            #"\sqrt{x^{65535}\cdot x^{65535}}=2"#,
            #"\frac{x^{19999}-1}{x+1}=2 ;; x=3"#,
        ])
    }

    /// Solutions that repeat after millions of periods, or a million times in one.
    func testLongPeriods() {
        check([
            #"\sin x=\frac{1}{2} ;; x=\frac{\pi}{6}+10000000\pi n"#,
            #"\sin x=\frac{1}{2} ;; x=\frac{\pi}{6}+100000000\pi n"#,
            #"\sin(1000000x)=\frac{1}{2} ;; x=\frac{\pi}{6}+2\pi n"#,
            #"\sin x=\frac{1}{2} ;; x=30+360000000000n"#,
            #"\sin x=0 ;; x=100000000k\pi"#,
            #"\sin(kL)=-0\Rightarrow10000000k=\frac{n\pi}{L}"#,
            #"\sin(10^{16}x)=0.5,\ x\in[1,1.00000000000001] ;; x=\frac{\pi}{6}"#,
            #"\sin x=\frac{1}{2} ;; x=\frac{\pi}{6}+0.0000001n"#,
            #"\sin(0.0000001x)=\frac{1}{2} ;; x=\frac{\pi}{6}+2\pi n"#,
            #"\cos(3x)+\cos(1000001x)=1 ;; x=2\pi n"#,
            #"\tan x=1 ;; x=45+180000000n"#,
        ])
    }

    /// Every `@x@+@` in a page stands for `n` times `x` with `+` in between; `#` is the number of the part, and `N` is `n`.
    private func repeated(_ page: String, _ n: Int) -> String {
        let parts = page.components(separatedBy: "@")
        var result = ""
        for i in stride(from: 0, to: parts.count, by: 3) {
            result += parts[i].replacingOccurrences(of: "N", with: String(n))
            guard i + 2 < parts.count else { break }
            let all: [String] = (1...n).map { k in parts[i + 1].replacingOccurrences(of: "#", with: String(k)) }
            result += all.joined(separator: parts[i + 2])
        }
        return result
    }

    /// Sums and products with many parts. The search for a slip tries every part, and pairs of them.
    func testLongSumsAndProducts() {
        for n in [30, 120] {
            let pages: [String] = [
                "@x@+@ ;; =Nx", "@x@+@ ;; =3x", "@x@@=1", "@ab@@ ;; =a^{N}b", "@(x+1)@@ ;; =x^{N}+1", #"@\frac{x}{2}@+@ ;; =x"#, "@x^2@+@ ;; =x^{N}", #"@\sin x@@ ;; =1"#, #"@\sqrt{x}@@ ;; =x"#, "@x!@+@ ;; =1",
                "@#x^{#}@+@ ;; =@#x^{2#}@+@", #"@\sin(#x)@+@=0 ;; x=0"#, #"@\sqrt{#}@+@ ;; =N"#, #"@\frac{1}{#}@+@ ;; =1"#, #"@\frac{3}{x+#}@+@ ;; =0"#, "@(x+#)@@=0 ;; x=-1", #"@\frac{1}{10000000000#}@+@ ;; =1"#,
            ]
            check(pages.map { repeated($0, n) })
        }
    }

    /// Functions and fractions without brackets around them nest as deep as any.
    func testNestingWithoutBrackets() {
        for n in [20, 60, 200, 700, 2000] {
            let pages: [String] = [
                #"@\ln @@x=1"#, #"@\sin @@x ;; =x"#, "1@/2@@=0", "x@:2@@ ;; =x", #"3\cdot@-@@x=6 ;; x=2"#, "x@^2@@=1", #"30@^\circ@@=x"#, #"\sin@-@@x=0"#, #"@\frac12@@=x"#, #"@\sqrt@@x=2"#,
                #"@\sum_{k=1}^{3}@@k=1"#, #"@\int @@x@dx@@=1"#, "x@!@@=1", #"@\Delta @@x=1"#, "@|@@x@|@@=1", #"@\lim_{x\to 0}@@x=1"#, #"@\frac{d}{dx}@@x=1"#, #"@\vec @@a=b"#, #"@\neg @@a=b"#,
            ]
            check(pages.map { repeated($0, n) })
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

    /// The time of a line can be over at any moment, also in the middle of a root or a division.
    func testTimeThatRunsOut() throws {
        let pages: [String] = [
            "\\infty( ;; A(|2) ;; B(4|6) ;; |AB|58=5", "A(1|2) ;; B(4|6) ;; |AB|=\\sqrt{25}", "\\sqrt{x^{4}y^{6}+x^{6}y^{4}}=x^{2}y^{2}\\sqrt{x^{2}+y^{2}}", "\\sqrt[3]{54x^{7}}=3x^{2}\\sqrt[3]{2x}",
            "\\frac{\\sqrt{12x^{3}}}{\\sqrt{3x}}=2x", "x^{4}-5x^{2}+4=0 ;; x=\\pm 1", "\\sin(kL)=0 ;; \\cos(kL)=\\pm 1", "\\begin{pmatrix}2&1\\\\1&2\\end{pmatrix}^{-1}=\\begin{pmatrix}1&2\\\\2&1\\end{pmatrix}",
        ]
        let lines = pages.map { $0.components(separatedBy: " ;; ").map { MathLine(latex: $0) } } + (try Page.sample(every: 60, inDebug: 600)).map(\.lines)
        for time in [0.05, 0.2, 0.5, 1, 2, 3, 5, 8, 13] {
            for page in lines { XCTAssertEqual(StepChecker(milliseconds: time).check(page).count, page.count) }
        }
    }

    #if DEBUG
    /// With a clock that counts how often it is looked at, the time is over at another place for every limit, and at the same one in every run:
    /// in the middle of a search, between two results, below a slip. Nothing may stop the app, and no line that is right may turn wrong.
    func testEveryPlaceWhereTimeCanRunOut() throws {
        Deadline.pace = 20_000
        defer { Deadline.pace = 0 }
        for (i, page) in try Page.sample(every: 40, inDebug: 40).enumerated() {
            let time = 0.5 * pow(1.25, Double(i % 16)), marks = Page.letters(StepChecker(milliseconds: time).check(page.lines))
            XCTAssertEqual(marks.count, page.lines.count)
            XCTAssertFalse(zip(page.marks, marks).contains { $0 != "w" && $1 == "w" || !"iw".contains($0) && $1 == "i" }, "\(page.text) gives \(marks), not \(page.marks), in \(time) ms")
        }
    }
    #endif

    /// A clock on the wrong thread would let every limit pass.
    func testTheClockSeesTheWork() {
        XCTAssertGreaterThan(milliseconds { for _ in 0..<20 { _ = StepChecker().check([MathLine(latex: "\\frac{x^{2}-1}{x-1}=x+2")]) } }, 1)
    }

    /// Fractions with thousands of digits: right and wrong results are told apart, and the time for a line holds for them as well.
    func testLongFractions() {
        let pages: [(line: String, isRight: Bool)] = [("1-0.99^{500}\\approx 0.9834", false), ("1-0.99^{500}\\approx 0.9934", true), ("\\left(\\frac{364}{365}\\right)^{300}\\approx 0.539", false), ("\\left(\\frac{364}{365}\\right)^{300}\\approx 0.439", true), ("1.0075^{360}\\approx 24.7", false), ("1.0075^{360}\\approx 14.7", true)]
        for page in pages {
            var mark: CheckMark?
            let time = milliseconds { mark = StepChecker(milliseconds: 5000).check([MathLine(latex: page.line)])[0] }
            XCTAssertEqual(mark?.level, page.isRight ? .correct : .wrong, page.line)
            XCTAssertLessThan(time, limit, page.line)
            XCTAssertLessThan(milliseconds { _ = StepChecker(milliseconds: 20).check([MathLine(latex: page.line)]) }, limit / 10, page.line)
        }
    }

    /// Sketches with many strokes and labels keep to a time limit of their own, and labels stay labels.
    func testCrowdedGraphs() {
        let strokes = (0..<400).map { i -> [CGPoint] in
            let left = Double(i % 20) * 11, top = Double(i / 20) * 9, slope = Double(i % 3)
            return (0...12).map { CGPoint(x: left + Double($0) * 8, y: top + Double($0) * slope) }
        }
        let texts = ["y=x^{2}", "y=\\sum_{k=1}^{50}\\sin(kx)", "(1|1)", "y=\\frac{1}{x^{7}-3x+1}", "m=2", "x=3", "9223372036854775807", "(9223372036854775807|1)"]
        let labels = (0..<120).map { i -> GraphChecker.Label in
            let box = CGRect(x: Double(i % 12) * 20, y: Double(i / 12) * 18, width: 30, height: 12)
            return GraphChecker.Label(id: UInt64(i), bounds: box, latex: texts[i % texts.count])
        }
        let time = milliseconds { _ = GraphChecker.check(ink: Self.sketch + strokes, labels: labels) }
        XCTAssertLessThan(time, 2 * limit)
        XCTAssertTrue(GraphChecker.check(ink: Self.sketch, labels: labels).labels.count > 60)
    }

    /// Real pages with a token dropped, doubled or swapped, always the same ones. Some of them follow the end of another page.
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
            damaged.append(random.next(3) == 0 ? (damaged.last ?? []).suffix(3) + lines : lines)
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
