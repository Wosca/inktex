import XCTest
@testable import InkTeXCAS

final class ParserTests: XCTestCase {
    private func assert(_ table: [(String, Double)], line: UInt = #line) {
        for (latex, expected) in table { XCTAssertEqual(valueOf(latex), expected, accuracy: 1e-9 * max(1, abs(expected)), latex, line: line) }
    }

    func testNumbers() {
        assert([
            ("12", 12), ("3.25", 3.25), (".5", 0.5), ("1{,}000", 1000), ("2\\frac{1}{3}", 7.0 / 3), ("0.\\overline{3}", 1.0 / 3), ("0.1\\overline{6}", 1.0 / 6),
            ("3\\cdot 10^{8}", 3e8), ("1.6\\times 10^{-19}", 1.6e-19), ("50\\%", 0.5), ("\\pi", .pi), ("e", M_E), ("30^{\\circ}", .pi / 6), ("-7", -7), ("−7", -7), ("5!", 120),
            ("\\frac{-3}{4}", -0.75), ("\\tfrac{1}{2}", 0.5), ("\\frac12", 0.5), ("½", 0.5), ("2²", 4), ("√9", 3), ("2×3÷6", 1), ("\\binom{5}{2}", 10), ("{}_{5}C_{2}", 10), ("^{5}C_{2}+1", 11), ("{}_{5}P_{2}", 20),
        ])
        XCTAssertEqual(valueOf("(\\begin{matrix}5\\\\2\\end{matrix})", .vectorIsBinomial), 10)
    }

    func testProductsAndPowers() {
        assert([
            ("2x^{2}+3x-1", 13), ("2 x ^ 2", 8), ("-x^{2}", -4), ("(-x)^{2}", 4), ("2(x+1)(x-1)", 6), ("xy", 6), ("2\\cdot-3", -6), ("\\frac{1}{2}x", 1), ("0.5x", 1), ("3*x", 6),
            ("x\\times y", 6), ("6\\div 2", 3), ("6:2", 3), ("6/2", 3), ("6/2/3", 1), ("2^{x+1}", 8), ("2^{3^{2}}", 512), ("x^{-1}", 0.5), ("(-8)^{\\frac{1}{3}}", -2), ("4^{0.5}", 2),
            ("\\frac{x+4}{3}", 2), ("\\frac{\\frac{x}{3}}{\\frac{y}{6}}", 4.0 / 3), ("\\left(x+1\\right)^{2}", 9), ("[x+1]^{2}", 9), ("\\{x+1\\}\\cdot 2", 6), ("x(x+1)", 6), ("2(3)(4)", 24),
            ("(x+1)/(y-1)", 1.5), ("5-3-1", 1), ("2-(3-4)", 3), ("--x", 2),
        ])
        XCTAssertEqual(valueOf("1/2x"), 1, accuracy: 1e-12)
        XCTAssertEqual(valueOf("1/2x", .slashTakesProduct), 0.25, accuracy: 1e-12)
    }

    func testRootsAndBars() {
        assert([
            ("\\sqrt{x+2}", 2), ("\\sqrt[3]{8}", 2), ("\\sqrt[4]{16}", 2), ("\\sqrt[3]{-27}", -3), ("\\sqrt2", 2.0.squareRoot()), ("|x-5|", 3), ("|x||y|", 6), ("|x|y|a|", 30), ("\\left|x-5\\right|", 3),
            ("\\lvert x-5\\rvert", 3), ("||x-5|-1|", 2), ("\\lfloor 2.7\\rfloor", 2), ("\\lceil 2.1\\rceil", 3), ("3|x|", 6),
        ])
    }

    func testFunctions() {
        assert([
            ("\\sin(0)", 0), ("\\sin\\frac{\\pi}{2}", 1), ("\\cos\\pi", -1), ("\\sin^{2}x+\\cos^{2}x", 1), ("\\sin 30^{\\circ}", 0.5), ("\\tan\\frac{\\pi}{4}", 1), ("\\sec 0", 1), ("\\sin^{-1}(1)", .pi / 2),
            ("\\arcsin 1", .pi / 2), ("\\arctan 1", .pi / 4), ("\\operatorname{arcsin}(1)", .pi / 2), ("\\mathrm{sin}(0)+1", 1), ("\\sinh 0", 0), ("\\cosh 0", 1), ("\\sin 2x", sin(4)), ("\\sin x\\cos x", sin(2) * cos(2)),
            ("\\ln e^{3}", 3), ("\\ln x", log(2)), ("\\log_{2}8", 3), ("\\log 100", 2), ("\\lg 1000", 3), ("\\log_{10}{100}", 2), ("e^{0}", 1), ("\\exp(1)", M_E), ("\\ln x^{2}", log(4)), ("2\\ln x", 2 * log(2)),
            ("3!", 6), ("n!", 24), ("\\max(x,y)", 3), ("\\min\\{x,y\\}", 2), ("\\gcd(12,18)", 6), ("sin(0)", 0), ("\\sin(x)^{2}", sin(2) * sin(2)),
        ])
    }

    func testCalculusNotation() {
        assert([
            ("\\frac{d}{dx}x^{3}", 12), ("\\frac{d}{dx}(x^{3})", 12), ("\\frac{d^{2}}{dx^{2}}x^{3}", 12), ("(x^{3})^{\\prime}", 12), ("\\frac{\\partial}{\\partial x}(x^{2}y)", 12), ("D_{x}(x^{2})", 4),
            ("\\int_{0}^{1}3x^{2}dx", 1), ("\\int_{0}^{1}3x^{2}\\,\\mathrm{d}x", 1), ("\\int_{0}^{1}\\int_{0}^{2}xy\\,dy\\,dx", 1), ("\\sum_{k=1}^{4}k", 10), ("\\sum_{k=1}^{4}k^{2}+1", 31), ("\\prod_{k=1}^{4}k", 24),
            ("\\lim_{x\\to 0}\\frac{\\sin x}{x}", 1), ("\\lim_{h\\rightarrow 0}\\frac{(x+h)^{2}-x^{2}}{h}", 4), ("\\lim_{x\\to\\infty}\\frac{2x+1}{x}", 2), ("[x^{2}]_{0}^{3}", 9), ("\\left.x^{2}\\right|_{1}^{3}", 8),
        ])
    }

    func testMatricesAndVectors() {
        for (latex, value) in [
            ("\\begin{vmatrix}1&2\\\\3&4\\end{vmatrix}", "-2"), ("\\det\\begin{pmatrix}1&2\\\\3&4\\end{pmatrix}", "-2"),
        ] { XCTAssertEqual(simplified(latex), value, latex) }
        check(#"c :: \begin{pmatrix}1\\2\end{pmatrix}\cdot\begin{pmatrix}3\\4\end{pmatrix}=11"#)
        check(#"w :: \begin{pmatrix}1\\2\end{pmatrix}\cdot\begin{pmatrix}3\\4\end{pmatrix}=10"#)
        for (latex, rows, columns) in [
            ("\\begin{pmatrix}1&2\\\\3&4\\end{pmatrix}", 2, 2), ("\\begin{bmatrix}1&2&3\\\\4&5&6\\end{bmatrix}", 2, 3), ("(\\begin{matrix}1&2\\\\3&4\\end{matrix})", 2, 2), ("\\begin{pmatrix}1\\\\2\\\\3\\end{pmatrix}", 3, 1),
        ] {
            guard case .matrix(let all)? = parse(latex) else { XCTFail(latex); continue }
            XCTAssertEqual([all.count, all[0].count], [rows, columns], latex)
        }
        XCTAssertEqual(parse("\\begin{pmatrix}1&2\\\\3&4\\end{pmatrix}^{T}").map { if case .transpose = $0 { return true } else { return false } }, true)
    }

    /// The same thing in the ways it is written.
    func testNotationIsReadAlike() {
        for group in [
            ["f^{\\prime}(x)=2x", "f'(x)=2x", "f^{'}(x)=2x", "f^{\\prime}(x)=2\\cdot x", "f ^ { \\prime } ( x ) = 2 x"],
            ["x\\leq 3", "x\\le 3", "x≤3", "x\\leqslant 3"],
            ["x\\neq 0", "x\\ne 0", "x≠0"],
            ["\\frac{x+1}{2}=3", "\\dfrac{x+1}{2}=3", "\\frac{(x+1)}{2}=3", "\\cfrac{x+1}{2}=3"],
            ["x=1,x=2", "x=1\\text{ or }x=2", "x=1orx=2", "x=1\\lor x=2", "x=1\\quad\\text{or}\\quad x=2"],
            ["2x=8\\Rightarrow x=4", "2x=8\\implies x=4", "2x=8\\therefore x=4", "2x=8 ⇒ x=4"],
        ] {
            let read = group.map { latex in (try? LineParser.parse(latex))?.steps.map { $0.claim.map(\.self).chains.map { $0.exprs.map(\.latex) + $0.relations.map(\.rawValue) } } }
            for (latex, other) in zip(group, read) {
                XCTAssertNotNil(other, latex)
                XCTAssertEqual(other, read[0], latex)
            }
        }
    }

    func testClaims() {
        func claim(_ latex: String) -> Claim? { (try? LineParser.parse(latex))?.steps.first?.claim }
        XCTAssertEqual(claim("x=\\pm 3")?.chain?.solvedName, "x")
        XCTAssertEqual(claim("a=b=c")?.chain?.sides.count, 3)
        XCTAssertEqual(claim("0<2x\\leq 6")?.chain?.relations, [.less, .lessOrEqual])
        XCTAssertEqual(claim("\\text{no solution}"), .noSolution)
        XCTAssertEqual(claim("\\text{undefined}"), .undefined)
        if case .member(_, .empty, false)? = claim("x\\in\\emptyset") {} else { XCTFail("empty set") }
        if case .member(_, .reals, false)? = claim("x\\in\\mathbb{R}") {} else { XCTFail("all numbers") }
        if case .member(_, .finite(let all), false)? = claim("x\\in\\{1,2\\}") { XCTAssertEqual(all.count, 2) } else { XCTFail("set") }
        if case .member(_, .interval(_, _, let left, let right), false)? = claim("x\\in(0,3]") { XCTAssertEqual([left, right], [false, true]) } else { XCTFail("interval") }
        if case .member(_, .union(let all), false)? = claim("x\\in(-\\infty,1)\\cup(2,\\infty)") { XCTAssertEqual(all.count, 2) } else { XCTFail("union") }
        if case .all(let all)? = claim("\\begin{cases}x+y=5\\\\x-y=1\\end{cases}") { XCTAssertEqual(all.count, 2) } else { XCTFail("system") }
        XCTAssertEqual(claim("17\\equiv 2\\pmod{5}")?.chain?.modulus, .number(5))
    }

    func testObstacles() {
        for latex in ["2x+", "x=", "\\frac{1}{", "(x+1", "\\sqrt{", "2\\cdot", "x^{2}+3x-", "\\int_{0}^{1}", "\\sin", "x\\leq"] {
            XCTAssertEqual(MathLine(latex: latex).obstacle, .incomplete, latex)
        }
        for latex in ["\\unknowncommand{x}", "\\begin{tikzpicture}\\end{tikzpicture}"] { XCTAssertNotNil(MathLine(latex: latex).obstacle, latex) }
        for latex in ["x=2", "1)\\ 2x=4", "\\text{Solve }2x=4", "x=2\\checkmark", "\\boxed{x=2}", "(a)\\ x+1=2"] { XCTAssertNil(MathLine(latex: latex).obstacle, latex) }
    }

    /// What is printed is read as the same thing again.
    func testPrintingAndReadingBack() {
        for latex in [
            "2x+6", "-2x+3", "\\frac{1}{2}x", "\\left(x-1\\right)^{2}-1", "2\\left(x+3\\right)", "x^{-2}", "\\sqrt{x+1}", "\\sqrt[3]{x}", "\\sin x", "\\sin^{2}x", "\\sin\\left(x+1\\right)", "\\ln\\left(2x\\right)", "e^{-x}",
            "\\frac{x+1}{x-1}", "-\\frac{3}{4}", "2\\cdot 3", "x\\cdot 2^{x}", "\\left|x-1\\right|", "\\log_{2}x", "2^{x+1}", "\\left(-3\\right)^{2}", "\\pi r^{2}", "\\frac{d}{dx}x^{2}", "\\int x^{2}\\,dx", "3!", "x-\\left(y-1\\right)",
        ] {
            guard let once = parse(latex) else { XCTFail(latex); continue }
            XCTAssertEqual(parse(once.latex)?.latex, once.latex, latex)
            XCTAssertEqual(parse(once.latex), once, "\(latex) \(once.latex)")
        }
    }
}
