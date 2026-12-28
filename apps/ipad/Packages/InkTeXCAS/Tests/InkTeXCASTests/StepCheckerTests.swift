import XCTest
import InkTeXCAS

final class StepCheckerTests: XCTestCase {
    /// The app calls it when it starts, maybe while a page is checked already.
    func testPreparingChangesNoMarks() {
        let page = ["2(x+3)=10", "2x+6=10", "2x=16"].map { MathLine(latex: $0) }
        let marks = StepChecker().check(page)
        DispatchQueue.concurrentPerform(iterations: 4) { i in
            StepChecker.prepare()
            XCTAssertEqual(StepChecker().check(page), marks, "\(i)")
        }
        XCTAssertEqual(marks.map(\.?.level), [nil, .correct, .wrong])
    }

    /// An app can always say something about a line, and nothing of it is a claim that the line is wrong.
    func testLinesWithoutAMark() {
        let checker = StepChecker(milliseconds: Page.patience)
        for (line, text) in [
            ("2x+", "This line is not finished yet."),
            ("\\oint_C F\\cdot dr", "I can't read this notation yet."),
            ("\\text{Exercise 3}", "There is nothing to calculate in this line."),
            ("x^2-5x+6=0", "This is an equation for $x$. Write the next step below it."),
            ("f(x)=4\\cos x", "This defines $f$. Write the next step below it."),
            ("y=4\\cos x", "This says what $y$ is. Write the next step below it."),
            ("4\\cos x", "This is an expression. Write the next step below it."),
            ("a^2+b^2=c^2", "I have nothing to compare this with yet. Write the next step below it."),
            ("2x+3=2x+5", "No $x$ makes this true."),
            ("0.3+0.01=0.3", "Exactly, the left side is $0.31$."),
            ("0{,}3+0{,}01=0{,}3", "Exactly, the left side is $0{,}31$."),
            ("\\sin(2x)=2\\sin(x)", "This is only true for some $x$. As a rule, it would be $\\sin(2x)=2\\sin x\\cos x$."),
        ] {
            XCTAssertNil(checker.check([MathLine(latex: line)])[0], line)
            XCTAssertEqual(checker.about(MathLine(latex: line)), text)
        }
    }

    /// One letter per line: c correct, w wrong, i incomplete, - nothing to say.
    private func assert(_ lines: [String], _ marks: String, _ hint: String? = nil, line: UInt = #line) {
        let checker = StepChecker(milliseconds: Page.patience)
        let found = checker.check(lines.map { MathLine(latex: $0) })
        XCTAssertEqual(found.map { $0.map { String($0.level.rawValue.first!) } ?? "-" }.joined(), marks, lines.joined(separator: " / "), line: line)
        if let hint {
            XCTAssertEqual(found.compactMap { $0?.hint ?? $0?.note }.first, hint, line: line)
        }
    }

    func testSolvingAnEquation() {
        assert(["2(x+3)=14", "2x+6=14", "2x=8", "x=4"], "-ccc")
        assert(["2(x+3)=14", "2x+3=14", "2x=11", "x=\\frac{11}{2}"], "-wcc", "Multiply every term in the brackets by $2$, also $3$.")
        assert(["2x+3=11", "2x=14"], "-w", "The sign of $3$ changes when it moves to the other side.")
        assert(["3x=12", "x=9"], "-w", "$x$ is multiplied by $3$, so divide both sides by $3$. Do not subtract it.")
        assert(["-2x=6", "x=3"], "-w", "Check the sign when you divide by $-2$.")
        assert(["x^{2}-5x+6=0", "(x-2)(x-3)=0", "x=2,x=3"], "-cc")
        assert(["x^{2}-5x+6=0", "(x-1)(x-6)=0"], "-w")
        assert(["\\frac{x}{3}=\\frac{2}{5}", "5x=6", "x=\\frac{6}{5}"], "-cc")
        assert(["\\sqrt{x+1}=3", "x+1=9", "x=8"], "-cc")
        assert(["2^{x}=8", "x=3"], "-c")
        assert(["x^{2}=5", "x=\\pm\\sqrt{5}"], "-c")
        assert(["(x-3)^{2}=0", "x=3"], "-c")
        assert(["2x+3=11\\Rightarrow 2x=8\\Rightarrow x=5"], "w", "Check $\\frac{8}{2}$: it is not $5$.")
        assert(["x+y=5", "y=5-x"], "-c")
        assert(["v=u+at", "t=\\frac{v-u}{a}"], "-c")
        assert(["v=u+at", "t=\\frac{v+u}{a}"], "-w")
        assert(["x=1.5\\cdot 0.33", "x=0.5"], "--")
    }

    func testLostAndExtraSolutions() {
        assert(["x^{2}=9", "x=3"], "-i", "$x=-3$ also works.")
        assert(["x^{2}=9", "x=3", "x=-3"], "-cc")
        assert(["x^{2}=4x", "x=4"], "-i", "$x=0$ also works.")
        assert(["x=\\sqrt{x+6}", "x^{2}=x+6"], "-c", "$x=-2$ does not solve the line above. Squaring can bring in such values, so check the solutions at the end.")
    }

    func testSimplifying() {
        assert(["(x+2)^{2}=x^{2}+4"], "w", "$(a+b)^{2}=a^{2}+2ab+b^{2}$, so the middle term $4x$ is missing.")
        assert(["(x+2)^{2}=x^{2}+4x+4"], "c")
        assert(["\\frac{x^{2}-9}{x-3}=x+3"], "c")
        assert(["\\frac{x^{2}-9}{x-3}=x-3"], "w", "$x-3$ is only one of the factors of $x^{2}-9$. It cancels, so the other one is left.")
        assert(["\\frac{1}{2}+\\frac{1}{3}=\\frac{2}{5}"], "w", "Fractions need a common denominator before you add them: $\\frac{1}{2}+\\frac{1}{3}$. Do not add the denominators.")
        assert(["3(x-2)-2x", "=3x-6-2x", "=x-6"], "-cc")
        assert(["3(x-2)-2x", "=3x-2-2x", "=x-2"], "-wc", "Multiply every term in the brackets by $3$, also $2$.")
        assert(["y=2(x+1)", "y=2x+1"], "-w", "Multiply every term in the brackets by $2$, also $1$.")
        assert(["a^{2}-b^{2}=(a-b)(a+b)=(a-b)^{2}"], "w")
        assert(["\\sin^{2}x+\\cos^{2}x", "=1"], "-c")
        assert(["5>3"], "c")
        assert(["-2x>6", "x>-3"], "-w", "Turn the sign around when you divide by $-2$.")
        assert(["-2x>6", "x<-3"], "-c")
    }

    func testCalculus() {
        assert(["f(x)=x^{3}-4x", "f^{\\prime}(x)=3x^{2}-4"], "-c")
        assert(["f(x)=x^{3}-4x", "f^{\\prime}(x)=3x^{2}-4x"], "-w", "The term $4x$ still has to be differentiated.")
        assert(["f(x)=x^{2}+1", "f(3)=10"], "-c")
        assert(["f(x)=x^{2}+1", "f(3)=7"], "-w", "$3^{2}$ means $3\\cdot 3$, not $3\\cdot 2$.")
        assert(["y=x^{3}", "\\frac{dy}{dx}=3x^{2}"], "-c")
        assert(["\\frac{d}{dx}\\sin x=\\cos x"], "c")
        assert(["\\frac{d}{dx}\\cos x=\\sin x"], "w")
        assert(["\\int x^{2}dx=\\frac{x^{3}}{3}+C"], "c")
        assert(["\\int x^{2}dx=\\frac{x^{3}}{3}"], "i", "Add the constant: $+\\,C$.")
        assert(["\\int x^{2}dx=2x+C"], "w", "This is the derivative of $x^{2}$. Go the other way: which function has $x^{2}$ as its derivative?")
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
        assert(["2(x+3)=14", "\\sum_{n}n", "2x+3=14"], "--w")
        assert(["2(x+3)=14", "\\sum_{n}n", "2x+3=15"], "---")
        assert(["\\sqrt{x^{2}}=x"], "c")
        assert(["b=-c=\\sin\\alpha"], "-")
        assert(["|a|=|b|+|c|=0"], "-")
        assert(["q^{2}=(p-k)^{2}=p^{2}+k^{2}-2pk\\cos\\theta"], "-")
        assert(["\\frac{d}{dx}(\\mu y)=\\mu q(x)"], "-")
        assert(["\\beta=\\log(2\\sqrt{\\pi})=1.27"], "-")
    }
}
