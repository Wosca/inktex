@testable import InkTeXCAS
import XCTest

final class SpokenMathTests: XCTestCase {
    func testFormulasInWords() {
        let spoken = [
            "": "", "2x+3=11": "2 x plus 3 equals 11", "\\frac{1}{2}+x^{2}": "1 over 2 plus x squared", "x=\\pm\\sqrt{3}": "x equals plus or minus square root of 3",
            "\\frac{x+1}{2}": "the fraction x plus 1 over 2, end of fraction,", "\\sqrt[3]{8}=2": "cube root of 8 equals 2", "a_{1}+a_{n}": "a 1 plus a sub n", "0{,}5\\cdot 2\\neq 3": "0,5 times 2 is not equal to 3",
            "f^{\\prime}(x)=15\\left(3x+1\\right)^{4}": "f prime open bracket x close bracket equals 15 open bracket 3 x plus 1 close bracket to the power of 4", "f''(x)": "f prime prime open bracket x close bracket",
            "\\int_{0}^{1}x\\,dx": "integral from 0 to 1 of x d x", "\\int x^{3}dx": "integral of x cubed d x", "\\sum_{n=1}^{\\infty}\\frac{1}{n}": "sum from n equals 1 to infinity of 1 over n", "\\lim_{x\\to 0}x": "limit as x goes to 0 of x",
            "\\sin 30^{\\circ}": "sine 30 degrees", "\\log_{2}8=3": "log to base 2 of 8 equals 3", "\\vec{a}\\cdot\\vec{b}": "vector a times vector b", "x=2\\text{ or }x=3": "x equals 2 or x equals 3", "\\text{no solution}": "no solution",
            "\\begin{pmatrix}1&2\\\\3&4\\end{pmatrix}": "matrix 1, 2, next row, 3, 4 matrix", "e^{2x+1}": "e to the power of 2 x plus 1, end of power,", "\\binom{5}{2}": "5 choose 2", "x\\in\\mathbb{R}": "x in R", "40\\,\\mathrm{kJ\\,mol^{-1}}": "40 kJ mol to the power of -1",
        ]
        for (latex, words) in spoken { XCTAssertEqual(SpokenMath.words(latex), words, latex) }
        XCTAssertEqual(SpokenMath.sentence("Check $14-3$: it is $11$, not $12$."), "Check 14 minus 3: it is 11, not 12.")
        XCTAssertEqual(SpokenMath.sentence("This can be simplified to $2x$."), "This can be simplified to 2 x.")
    }

    /// Whatever the page shows can be said, without LaTeX in it.
    func testEveryTextOfThePages() throws {
        for page in try Page.sample(every: 5, inDebug: 40) {
            for line in page.lines {
                let words = SpokenMath.words(line.latex)
                XCTAssertFalse(words.contains("\\") || words.contains("{") || words.contains("$"), "\(line.latex): \(words)")
            }
        }
        for broken in ["}", "{", "}}x", "\\frac", "\\frac{1", "x^", "x_{", "\\sqrt[", "\\", "\\text{", "^{^{^{", String(repeating: "{", count: 5000), String(repeating: "\\sqrt{", count: 5000), String(repeating: "\\frac12", count: 2000)] { _ = SpokenMath.words(broken) }
    }
}
