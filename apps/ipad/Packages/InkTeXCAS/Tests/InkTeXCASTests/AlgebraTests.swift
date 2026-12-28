import XCTest
@testable import InkTeXCAS

final class AlgebraTests: XCTestCase {
    func testBigNumbers() {
        let big = BigInt(digits: "123456789012345678901234567890")!, other = -BigInt(digits: "98765432109876543210")!
        XCTAssertEqual((big * other).description, "-12193263113702179522496570642237463801111263526900")
        XCTAssertEqual((big + other).description, "123456788913580246791358024680")
        XCTAssertEqual((big / other).description, "-1249999988")
        XCTAssertEqual((big % BigInt(97)).description, String(describing: big - big / BigInt(97) * BigInt(97)))
        XCTAssertEqual(BigInt.gcd(BigInt(digits: "1000000014000000049")!, BigInt(1_000_000_007)), BigInt(1_000_000_007))
        XCTAssertEqual(BigInt(2).raised(to: 200)?.description, "1606938044258990275541962092341162602522202993782792835301376")
        XCTAssertNil(BigInt(9).raised(to: 99_999_999))
        XCTAssertEqual(BigInt(digits: "152415787532388367501905199875019052100")!.root(2).description, "12345678901234567890")
        // Whole numbers of all sizes: (a / b) b + a % b = a.
        var random = SeededRandom(7)
        for _ in 0..<400 {
            func number() -> BigInt { (0..<Int.random(in: 1...5, using: &random)).reduce(BigInt(Int.random(in: -9...9, using: &random))) { sum, _ in sum * BigInt(Int.max) + BigInt(Int.random(in: Int.min...Int.max, using: &random)) } }
            let a = number(), b = number()
            guard !b.isZero else { continue }
            let (quotient, rest) = a.quotientAndRemainder(dividingBy: b)
            XCTAssertEqual(quotient * b + rest, a)
            XCTAssertLessThan(rest.magnitude, b.magnitude)
            XCTAssertEqual(BigInt(digits: a.magnitude.description), a.magnitude)
        }
    }

    func testFractions() {
        XCTAssertEqual(Rational(6, -8), Rational(-3, 4))
        XCTAssertEqual(Rational(1, 2)! + Rational(1, 3)!, Rational(5, 6))
        XCTAssertNil(Rational(1, 0))
        XCTAssertEqual(Rational(decimal: "0.125"), Rational(1, 8))
        XCTAssertEqual(Rational(near: 0.3333333333333333), Rational(1, 3))
        XCTAssertNil(Rational(near: 0.123456789))
        XCTAssertLessThan(Rational(-1, 2)!, Rational(1, 3)!)
        XCTAssertEqual(Rational(-2, 3)!.inverse, Rational(-3, 2))
        XCTAssertNil(Rational.zero.inverse)
        XCTAssertNil(Rational(1, 2)!.divided(by: .zero))
        // Of all sizes: every result has the right value and stays in lowest terms.
        var random = SeededRandom(11)
        func number() -> BigInt { (0..<Int.random(in: 0...3, using: &random)).reduce(BigInt(Int.random(in: -12...12, using: &random))) { sum, _ in sum * BigInt(Int.random(in: 2...Int.max, using: &random)) } }
        func fraction() -> Rational { Rational(number(), number()) ?? .zero }
        func check(_ result: Rational?, _ top: BigInt, _ bottom: BigInt) {
            guard let result else { return XCTAssertTrue(bottom.isZero) }
            XCTAssertEqual(result.top * bottom, top * result.bottom)
            XCTAssertFalse(result.bottom.isNegative || result.bottom.isZero)
            XCTAssertEqual(BigInt.gcd(result.top, result.bottom), .one)
        }
        for _ in 0..<600 {
            let a = fraction(), b = Bool.random(using: &random) ? fraction() : Rational(number(), a.bottom)!
            check(a + b, a.top * b.bottom + b.top * a.bottom, a.bottom * b.bottom)
            check(a - b, a.top * b.bottom - b.top * a.bottom, a.bottom * b.bottom)
            check(a * b, a.top * b.top, a.bottom * b.bottom)
            check(a.divided(by: b), a.top * b.bottom, a.bottom * b.top)
            check(a.inverse, a.bottom, a.top)
            check(a - a, .zero, .one)
        }
    }

    /// Numbers that no computer number holds are compared by their prime factors.
    func testNumbersBeyondNumbers() throws {
        func factors(_ latex: String) throws -> PrimePowers { try XCTUnwrap(PrimePowers(try XCTUnwrap(parse(latex), latex)), latex) }
        for (a, b) in [
            ("2^{5000}\\cdot 2^{3}", "2^{5003}"), ("\\frac{10^{400}}{10^{399}}", "10"), ("\\frac{200!}{199!}", "200"), ("\\binom{1000}{2}", "499500"), ("4^{1000}", "2^{2000}"), ("2^{1000}+2^{1000}", "2^{1001}"),
            ("(10^{-200})^{3}", "10^{-600}"), ("\\sqrt{3^{4000}}", "3^{2000}"),
        ] { XCTAssertEqual(try factors(a), try factors(b), "\(a) = \(b)") }
        XCTAssertNotEqual(try factors("2^{5000}"), try factors("2^{5001}"))
        XCTAssertNotEqual(try factors("(-2)^{501}"), try factors("2^{501}"))
        XCTAssertEqual(try factors("2^{10}\\cdot 5^{10}").exponent(of: try factors("10")), 10)
        XCTAssertNil(try factors("2^{10}\\cdot 5^{9}").exponent(of: try factors("10")))
        XCTAssertNil(PrimePowers(.zero))
        XCTAssertNil(parse("x^{2}").flatMap { PrimePowers($0) })
        check(#"""
        -c :: 2^{5000}\cdot 2^{3} ;; =2^{5003}
        -w :: 2^{5000}\cdot 2^{3} ;; =2^{15000} ## $5000+3$ is $5003$, not $15000$
        -c :: \frac{1000!}{999!} ;; =1000
        -w :: \frac{1000!}{999!} ;; =999
        -w :: (10^{200})^{3} ;; =10^{203} ## $200\cdot 3$ is $600$, not $203$
        """#)
    }

    func testNormalForms() {
        for (latex, expected) in [
            ("2(x+3)", "2x+6"), ("(x+2)^{2}", "x^{2}+4x+4"), ("\\frac{x^{2}-9}{x-3}", "x+3"), ("(a+b)(a-b)", "a^{2}-b^{2}"), ("\\frac{x}{2}+\\frac{x}{3}", "\\frac{5}{6}x"), ("x-x", "0"), ("3-x", "3-x"),
            ("0.5x", "\\frac{1}{2}x"), ("\\sqrt{12}", "2\\sqrt{3}"), ("\\sqrt{2}\\cdot\\sqrt{8}", "4"), ("\\frac{1}{\\sqrt{2}}", "\\frac{\\sqrt{2}}{2}"), ("\\sqrt[3]{54}", "3\\sqrt[3]{2}"), ("x^{2}\\cdot x^{3}", "x^{5}"),
            ("(x^{2})^{3}", "x^{6}"), ("\\frac{x^{5}}{x^{2}}", "x^{3}"), ("\\frac{1}{x}+\\frac{1}{y}", "\\frac{x+y}{xy}"), ("\\frac{x^{2}+3x+2}{x^{2}-1}", "\\frac{x+2}{x-1}"), ("i^{2}", "-1"), ("(2+3i)(1-i)", "5+i"),
            ("\\frac{1}{1+i}", "\\frac{1-i}{2}"), ("\\sin\\frac{\\pi}{6}", "\\frac{1}{2}"), ("\\cos\\frac{\\pi}{4}", "\\frac{\\sqrt{2}}{2}"), ("\\tan\\frac{\\pi}{3}", "\\sqrt{3}"), ("\\arctan 1", "\\frac{\\pi}{4}"), ("\\ln e^{2}", "2"),
            ("\\log_{2}32", "5"), ("\\sin(-x)", "-\\sin x"), ("5!", "120"), ("e^{x}\\cdot e^{2x}", "e^{3x}"), ("\\frac{6}{4}", "\\frac{3}{2}"), ("2^{10}", "1024"), ("16^{\\frac{3}{4}}", "8"),
        ] {
            XCTAssertEqual(simplified(latex), expected, latex)
        }
        XCTAssertNil(simplified("\\frac{1}{0}"))
        // Out of reach: no answer, but no waiting either.
        for latex in ["9^{9^{9}}", "(x+y+z+1)^{200}", "1000000!"] { XCTAssertNil(parse(latex).flatMap(Algebra().form), latex) }
    }

    func testFactoring() {
        for (latex, expected) in [
            ("x^{2}-5x+6", ["x-2", "x-3"]), ("x^{2}-9", ["x-3", "x+3"]), ("2x^{2}+5x+2", ["x+2", "2x+1"]), ("x^{3}-1", ["x-1", "x^{2}+x+1"]), ("4a^{2}-b^{2}", ["2a-b", "2a+b"]), ("x^{4}-1", ["x-1", "x+1", "x^{2}+1"]),
        ] {
            let algebra = Algebra(), form = parse(latex).flatMap(algebra.form)
            let parts = form.map { algebra.factors(of: $0.top).parts.map { algebra.expr($0.poly) } } ?? []
            XCTAssertEqual(parts.count, expected.count, latex)
            for factor in expected { XCTAssertTrue(parts.contains { agree($0, factor) || agree($0.negated, factor) }, "\(latex): \(factor)") }
        }
    }

    func testMatrices() throws {
        func matrix(_ latex: String) throws -> String { try Algebra().matrix(XCTUnwrap(parse(latex))).latex }
        let a = "\\begin{pmatrix}1&2\\\\3&4\\end{pmatrix}", b = "\\begin{pmatrix}0&1\\\\1&0\\end{pmatrix}"
        XCTAssertEqual(try matrix(a + b), "\\begin{pmatrix}2&1\\\\4&3\\end{pmatrix}")
        XCTAssertEqual(try matrix(a + "+" + b), "\\begin{pmatrix}1&3\\\\4&4\\end{pmatrix}")
        XCTAssertEqual(try matrix(a + "^{-1}"), "\\begin{pmatrix}-2&1\\\\\\frac{3}{2}&-\\frac{1}{2}\\end{pmatrix}")
        XCTAssertEqual(try matrix(a + "^{T}"), "\\begin{pmatrix}1&3\\\\2&4\\end{pmatrix}")
        XCTAssertEqual(try matrix(a + "^{2}"), "\\begin{pmatrix}7&10\\\\15&22\\end{pmatrix}")
        XCTAssertThrowsError(try matrix(a + "\\begin{pmatrix}1\\\\2\\\\3\\end{pmatrix}"))
    }

    func testDerivatives() {
        for (latex, expected) in [
            ("x^{3}-4x", "3x^{2}-4"), ("\\sin 2x", "2\\cos 2x"), ("x\\sin x", "\\sin x+x\\cos x"), ("\\frac{x}{x+1}", "\\frac{1}{(x+1)^{2}}"), ("e^{x^{2}}", "2xe^{x^{2}}"), ("\\ln x", "\\frac{1}{x}"), ("\\sqrt{x}", "\\frac{1}{2\\sqrt{x}}"),
            ("\\tan x", "\\sec^{2}x"), ("2^{x}", "2^{x}\\ln 2"), ("x^{x}", "x^{x}(\\ln x+1)"), ("\\arctan x", "\\frac{1}{1+x^{2}}"), ("\\arcsin x", "\\frac{1}{\\sqrt{1-x^{2}}}"), ("\\sec x", "\\sec x\\tan x"), ("\\log_{2}x", "\\frac{1}{x\\ln 2}"),
            ("\\cosh x", "\\sinh x"), ("(2x+1)^{5}", "10(2x+1)^{4}"), ("7", "0"),
        ] {
            XCTAssertTrue(agree(parse(latex)?.differentiated(by: "x"), expected), latex)
        }
    }

    /// Each antiderivative is differentiated again.
    func testIntegrals() {
        for latex in [
            "x^{2}", "3x^{2}-4x+1", "\\frac{1}{x}", "\\sqrt{x}", "\\frac{1}{x^{2}}", "e^{2x}", "\\sin 3x", "\\sec^{2}x", "\\frac{1}{1+x^{2}}", "\\frac{1}{\\sqrt{1-x^{2}}}", "x e^{x}", "x\\sin x", "\\ln x", "x^{2}e^{x}", "2x\\cos(x^{2})",
            "\\frac{x}{x^{2}+1}", "\\frac{1}{x^{2}-1}", "\\frac{x+3}{x^{2}+3x+2}", "\\sin^{2}x", "\\tan x", "e^{x}\\sin x", "(2x+1)^{4}", "\\frac{1}{x\\ln x}", "\\sin x\\cos x",
        ] {
            guard let f = parse(latex), let whole = f.antiderivative(by: "x", Algebra()) else { XCTFail("no antiderivative of \(latex)"); continue }
            XCTAssertTrue(agree(whole.differentiated(by: "x"), latex), "\(latex): \(whole.latex)")
        }
        XCTAssertNil(parse("e^{x^{2}}")?.antiderivative(by: "x", Algebra()))
    }

    func testLimits() {
        for (latex, target, expected) in [
            ("\\frac{x^{2}-4}{x-2}", "2", "4"), ("\\frac{\\sin x}{x}", "0", "1"), ("\\frac{1-\\cos x}{x^{2}}", "0", "\\frac{1}{2}"), ("\\frac{3x^{2}+x}{x^{2}-5}", "\\infty", "3"), ("\\frac{e^{x}-1}{x}", "0", "1"),
            ("\\frac{x}{x^{2}+1}", "\\infty", "0"), ("\\left(1+\\frac{1}{x}\\right)^{x}", "\\infty", "e"), ("\\sqrt{x^{2}+x}-x", "\\infty", "\\frac{1}{2}"), ("\\frac{\\sin x}{x}", "\\infty", "0"), ("x\\ln x", "0", "0"),
        ] {
            let result = parse(latex)?.exactLimit(by: "x", to: parse(target)!, side: target == "0" && latex.contains("ln") ? 1 : 0, Algebra())
            XCTAssertTrue(agree(result, expected), "\(latex) to \(target): \(result?.latex ?? "none")")
        }
    }

    func testSolving() {
        func roots(_ left: String, _ right: String) -> [Double]? {
            guard let a = parse(left), let b = parse(right) else { return nil }
            return Solver(algebra: Algebra()).solve(a, b, for: "x").roots.map(\.value).sorted()
        }
        let cases: [(String, String, [Double])] = [
            ("2(x+3)", "14", [4]), ("x^{2}", "9", [-3, 3]), ("x^{2}-5x+6", "0", [2, 3]), ("x^{2}+1", "0", []), ("x^{3}-6x^{2}+11x-6", "0", [1, 2, 3]), ("x^{4}-5x^{2}+4", "0", [-2, -1, 1, 2]), ("\\sqrt{x+6}", "x", [3]),
            ("\\frac{1}{x}", "2", [0.5]), ("\\frac{x^{2}-1}{x-1}", "0", [-1]), ("2^{x}", "8", [3]), ("e^{2x}-3e^{x}+2", "0", [0, 0.6931471805599453]), ("\\ln x", "2", [7.38905609893065]), ("\\log_{2}(x)+\\log_{2}(x-2)", "3", [4]), ("|x-1|", "3", [-2, 4]),
            ("x^{2}-2", "0", [-1.4142135623730951, 1.4142135623730951]), ("\\frac{x}{x-1}", "\\frac{1}{x-1}", []),
        ]
        for (left, right, expected) in cases {
            let found = roots(left, right) ?? [.nan]
            XCTAssertEqual(found.count, expected.count, "\(left) = \(right): \(found)")
            for (a, b) in zip(found, expected) { XCTAssertEqual(a, b, accuracy: 1e-7, "\(left) = \(right)") }
        }
        XCTAssertTrue(Solver(algebra: Algebra()).solve(parse("2(x+1)")!, parse("2x+2")!, for: "x").isEverything)
        let system = Solver(algebra: Algebra()).solve([(parse("x+y")!, parse("5")!), (parse("x-y")!, parse("1")!)])
        XCTAssertEqual(system?.count, 1)
    }
}
