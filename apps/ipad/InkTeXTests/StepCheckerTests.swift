import XCTest
@testable import InkTeX

final class StepCheckerTests: XCTestCase {
    /// One letter per line: c correct, w wrong, i incomplete, - nothing to say.
    private func check(_ lines: String...) -> (marks: String, hints: [String?]) {
        var checker = StepChecker()
        let marks = checker.check(lines.map { MathLine(latex: $0) })
        return (marks.map { $0.map { String($0.level.rawValue.first!) } ?? "-" }.joined(), marks.map { $0?.hint })
    }

    private func assert(_ lines: [String], _ marks: String, _ hint: String? = nil, line: UInt = #line) {
        var checker = StepChecker()
        let found = checker.check(lines.map { MathLine(latex: $0) })
        XCTAssertEqual(found.map { $0.map { String($0.level.rawValue.first!) } ?? "-" }.joined(), marks, lines.joined(separator: " / "), line: line)
        if let hint {
            XCTAssertEqual(found.compactMap { $0?.hint }.first, hint, line: line)
        }
    }

    func testParsing() {
        func value(_ latex: String, x: Double = 2) -> Double {
            var scope = MathExpression.Scope()
            scope.values = ["x": x, "y": 3, "a": 5]
            return MathParser.expression(latex: latex)?.value(scope) ?? .nan
        }
        for (latex, expected) in [
            ("2x^{2}+3x-1", 13.0), ("2 x ^ 2", 8), ("-x^{2}", -4), ("\\frac{x+4}{3}", 2), ("\\sqrt{x+2}", 2), ("\\sqrt[3]{8}", 2),
            ("2(x+1)(x-1)", 6), ("|x-5|", 3), ("|x||y|", 6), ("\\left(x+1\\right)^{2}", 9), ("\\sin^{2}x+\\cos^{2}x", 1), ("\\ln e^{3}", 3),
            ("\\log_{2}8", 3), ("3!", 6), ("xy", 6), ("2\\cdot-3", -6), ("\\frac{1}{2}x", 1), ("\\sin(0)", 0), ("e^{0}", 1), ("6\\div 2", 3),
            ("\\cos\\pi", -1), ("\\frac{d}{dx}x^{3}", 12), ("\\int_{0}^{1}3x^{2}dx", 1), ("\\mathrm{sin}(0)+1", 1), ("0.5x", 1), ("(-8)^{\\frac{1}{3}}", -2),
        ] {
            XCTAssertEqual(value(latex), expected, accuracy: 1e-6, latex)
        }
        for latex in ["", "x+", "\\sum_{n}n", "1/2x", "\\begin{matrix}1\\end{matrix}", "i^{2}", "A^{T}", "\\lim x", "(x", "2 \\text{ apples }"] {
            XCTAssertNil(MathParser.expression(latex: latex), latex)
        }
    }

    func testPolynomials() {
        for (latex, expected) in [
            ("2(x+3)", "2x+6"), ("(x+2)^{2}", "x^{2}+4x+4"), ("\\frac{x^{2}-9}{x-3}", "x+3"), ("(a+b)(a-b)", "a^{2}-b^{2}"), ("\\frac{x}{2}+\\frac{x}{3}", "\\frac{5}{6}x"),
            ("x-x", "0"), ("3-x", "-x+3"), ("0.5x", "\\frac{1}{2}x"), ("\\pi r^{2}\\cdot 2", "2\\pi r^{2}"),
        ] {
            XCTAssertEqual(MathParser.expression(latex: latex).flatMap(Polynomial.init)?.latex, expected)
        }
        for latex in ["\\frac{1}{x}", "\\sin x", "\\frac{x^{2}+1}{x-1}", "x^{y}", "\\sqrt{x}"] {
            XCTAssertNil(MathParser.expression(latex: latex).flatMap(Polynomial.init), latex)
        }
    }

    func testSolvingAnEquation() {
        assert(["2(x+3)=14", "2x+6=14", "2x=8", "x=4"], "-ccc")
        assert(["2(x+3)=14", "2x+3=14", "2x=11", "x=\\frac{11}{2}"], "-wcc", "$3$ should be $6$. This should be $2x+6=14$.")
        assert(["2x+3=11", "2x=14"], "-w", "The sign changes when $3$ moves to the other side. This should be $2x=8$.")
        assert(["3x=12", "x=9"], "-w", "This should be $x=4$.")
        assert(["-2x=6", "x=3"], "-w", "This should be $x=-3$.")
        assert(["x^{2}-5x+6=0", "(x-2)(x-3)=0", "x=2,x=3"], "-cc")
        assert(["x^{2}-5x+6=0", "(x-1)(x-6)=0"], "-w")
        assert(["\\frac{x}{3}=\\frac{2}{5}", "5x=6", "x=\\frac{6}{5}"], "-cc")
        assert(["\\sqrt{x+1}=3", "x+1=9", "x=8"], "-cc")
        assert(["2^{x}=8", "x=3"], "-c")
        assert(["x^{2}=5", "x=\\pm\\sqrt{5}"], "-c")
        assert(["(x-3)^{2}=0", "x=3"], "-c")
        assert(["2x+3=11\\Rightarrow 2x=8\\Rightarrow x=5"], "w", "This should be $x=4$.")
        assert(["x+y=5", "y=5-x"], "-c")
        assert(["v=u+at", "t=\\frac{v-u}{a}"], "-c")
        assert(["v=u+at", "t=\\frac{v+u}{a}"], "-w")
        assert(["x=1.5\\cdot 0.33", "x=0.5"], "--")
    }

    func testLostAndExtraSolutions() {
        assert(["x^{2}=9", "x=3"], "-i", "$x=-3$ also works.")
        assert(["x^{2}=9", "x=3", "x=-3"], "-cc")
        assert(["x^{2}=4x", "x=4"], "-i", "$x=0$ also works.")
        assert(["x=\\sqrt{x+6}", "x^{2}=x+6"], "-i", "$x=-2$ does not solve the line above.")
    }

    func testSimplifying() {
        assert(["(x+2)^{2}=x^{2}+4"], "w", "The term $4x$ is missing. This should be $x^{2}+4x+4$.")
        assert(["(x+2)^{2}=x^{2}+4x+4"], "c")
        assert(["\\frac{x^{2}-9}{x-3}=x+3"], "c")
        assert(["\\frac{x^{2}-9}{x-3}=x-3"], "w", "Check the sign of $3$. This should be $x+3$.")
        assert(["\\frac{1}{2}+\\frac{1}{3}=\\frac{2}{5}"], "w", "This should be $\\frac{5}{6}$.")
        assert(["3(x-2)-2x", "=3x-6-2x", "=x-6"], "-cc")
        assert(["3(x-2)-2x", "=3x-2-2x", "=x-2"], "-wc", "$-2$ should be $-6$. This should be $x-6$.")
        assert(["y=2(x+1)", "y=2x+1"], "-w", "$1$ should be $2$. This should be $2x+2$.")
        assert(["a^{2}-b^{2}=(a-b)(a+b)=(a-b)^{2}"], "w")
        assert(["\\sin^{2}x+\\cos^{2}x", "=1"], "-c")
        assert(["5>3"], "-")
        assert(["-2x>6", "x>-3"], "-w", "Turn the sign around when you multiply or divide by a negative number.")
        assert(["-2x>6", "x<-3"], "-c")
    }

    func testCalculus() {
        assert(["f(x)=x^{3}-4x", "f^{\\prime}(x)=3x^{2}-4"], "-c")
        assert(["f(x)=x^{3}-4x", "f^{\\prime}(x)=3x^{2}-4x"], "-w", "This should be $3x^{2}-4$.")
        assert(["f(x)=x^{2}+1", "f(3)=10"], "-c")
        assert(["f(x)=x^{2}+1", "f(3)=7"], "-w", "This should be $10$.")
        assert(["y=x^{3}", "\\frac{dy}{dx}=3x^{2}"], "-c")
        assert(["\\frac{d}{dx}\\sin x=\\cos x"], "c")
        assert(["\\frac{d}{dx}\\cos x=\\sin x"], "w")
        assert(["\\int x^{2}dx=\\frac{x^{3}}{3}+C"], "c")
        assert(["\\int x^{2}dx=\\frac{x^{3}}{3}"], "i", "Add the constant: $+\\,C$.")
        assert(["\\int x^{2}dx=2x+C"], "w", "Differentiating this gives $2$, not $x^{2}$.")
        assert(["\\int_{0}^{2}x\\,dx=2"], "c")
    }

    /// A false alarm is worse than a missed slip.
    func testStaysSilentWhenUnsure() {
        assert(["x^{2}=9", "x=3", "2x+1=7"], "-i-")
        assert(["y=x^{2}", "y=2x+1"], "--")
        assert(["E=mc^{2}"], "-")
        assert(["x+3=7"], "-")
        assert(["x^{2}+2x=15"], "-")
        assert(["i^{2}=-1"], "-")
        assert(["x+y=5", "x=3"], "--")
        assert(["\\sin x=0", "x=\\pi"], "--")
        assert(["f(x)=2x", "g(x)=x^{2}"], "--")
        assert(["c=\\frac{|r-r^{\\prime}|}{t-t^{\\prime}}", "x^{\\prime}=\\gamma(x-vt)", "1/\\sqrt{1-(v/c)^{2}}"], "---")
        assert(["M=\\frac{m}{\\sqrt{1-v^{2}/c^{2}}}", "p=\\gamma(u)m_{0}u"], "--")
        assert(["2(x+3)=14", "\\sum_{n}n", "2x+3=14"], "---")
        assert(["\\sqrt{x^{2}}=x"], "-")
        assert(["b=-c=\\sin\\alpha"], "-")
        assert(["|a|=|b|+|c|=0"], "-")
        assert(["q^{2}=(p-k)^{2}=p^{2}+k^{2}-2pk\\cos\\theta"], "-")
        assert(["\\frac{d}{dx}(\\mu y)=\\mu q(x)"], "-")
        assert(["\\beta=\\log(2\\sqrt{\\pi})=1.27"], "-")
    }
}
