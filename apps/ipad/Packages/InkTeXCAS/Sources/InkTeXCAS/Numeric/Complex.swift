import Foundation

/// A complex number in floating point, for lines with an imaginary unit.
struct Complex: Equatable {
    var re, im: Double

    static let nan = Complex(re: .nan, im: .nan)

    init(re: Double, im: Double) { (self.re, self.im) = (re, im) }
    init(_ re: Double) { (self.re, im) = (re, 0) }

    var size: Double { hypot(re, im) }
    var angle: Double { atan2(im, re) }
    var isFinite: Bool { re.isFinite && im.isFinite }

    static func + (a: Complex, b: Complex) -> Complex { Complex(re: a.re + b.re, im: a.im + b.im) }
    static func - (a: Complex, b: Complex) -> Complex { Complex(re: a.re - b.re, im: a.im - b.im) }
    static prefix func - (a: Complex) -> Complex { Complex(re: -a.re, im: -a.im) }
    static func * (a: Complex, b: Complex) -> Complex { Complex(re: a.re * b.re - a.im * b.im, im: a.re * b.im + a.im * b.re) }
    static func / (a: Complex, b: Complex) -> Complex {
        let d = b.re * b.re + b.im * b.im
        return d == 0 ? .nan : Complex(re: (a.re * b.re + a.im * b.im) / d, im: (a.im * b.re - a.re * b.im) / d)
    }

    static func exp(_ a: Complex) -> Complex { Complex(re: Foundation.exp(a.re) * cos(a.im), im: Foundation.exp(a.re) * sin(a.im)) }
    // Adding 0 turns -0 into 0, which decides on which side of the cut a negative number lies.
    static func ln(_ a: Complex) -> Complex { a.size == 0 ? .nan : Complex(re: log(a.size), im: atan2(a.im + 0, a.re)) }
    static func power(_ a: Complex, _ b: Complex) -> Complex {
        if b.im == 0, b.re == b.re.rounded(), abs(b.re) <= 64 {
            let power = (0..<Int(abs(b.re))).reduce(Complex(1)) { result, _ in result * a }
            return b.re < 0 ? Complex(1) / power : power
        }
        return a.size == 0 ? (b.re > 0 ? Complex(0) : .nan) : exp(b * ln(a))
    }
}

extension Expr {
    /// The principal value, or not a number if this evaluator does not know a part.
    func complex(_ values: [String: Complex], sign: Double = 1) -> Complex {
        func at(_ e: Expr) -> Complex { e.complex(values, sign: sign) }
        switch self {
        case .number(let value), .decimal(let value, _): return Complex(value.double)
        case .constant(.pi): return Complex(.pi)
        case .constant(.e): return Complex(M_E)
        case .constant(.i): return Complex(re: 0, im: 1)
        case .constant(.infinity): return .nan
        case .variable(let name): return values[name] ?? .nan
        case .plusMinus: return Complex(sign)
        case .sum(let all): return all.reduce(Complex(0)) { $0 + at($1) }
        case .product(let all): return all.reduce(Complex(1)) { $0 * at($1) }
        case .negative(let a): return -at(a)
        case .quotient(let a, let b): return at(a) / at(b)
        case .power(let a, let b): return Complex.power(at(a), at(b))
        case .root(let a, let index): return Complex.power(at(a), Complex(1) / at(index))
        case .degrees(let a): return at(a) * Complex(.pi / 180)
        case .log(let base, let a): return Complex.ln(at(a)) / Complex.ln(at(base))
        case .function(let name, let a):
            let z = at(a), i = Complex(re: 0, im: 1)
            func sine() -> Complex { (Complex.exp(i * z) - Complex.exp(-(i * z))) / Complex(re: 0, im: 2) }
            func cosine() -> Complex { (Complex.exp(i * z) + Complex.exp(-(i * z))) / Complex(2) }
            switch name {
            case .exp: return Complex.exp(z)
            case .ln: return Complex.ln(z)
            case .log: return Complex.ln(z) / Complex(Foundation.log(10.0))
            case .sin: return sine()
            case .cos: return cosine()
            case .tan:
                let below = cosine()
                return below.size < 1e-12 ? .nan : sine() / below
            case .sec: return Complex(1) / cosine()
            case .csc: return Complex(1) / sine()
            case .cot: return cosine() / sine()
            case .sinh: return (Complex.exp(z) - Complex.exp(-z)) / Complex(2)
            case .cosh: return (Complex.exp(z) + Complex.exp(-z)) / Complex(2)
            case .abs: return Complex(z.size)
            case .re: return Complex(z.re)
            case .im: return Complex(z.im)
            case .conjugate: return Complex(re: z.re, im: -z.im)
            case .arg: return Complex(z.angle)
            default:
                guard abs(z.im) < 1e-12 else { return .nan }
                return Complex(Expr.call(name, Lanes(z.re)).v[0])
            }
        default:
            var env = Env()
            for (name, value) in values {
                guard value.im == 0 || !depends(on: name) else { return .nan }
                env.push(name, Lanes(value.re))
            }
            env.sign = sign
            // \int_{-\infty}^{\infty}\frac{\sin x}{x}dx has waves that fade too slowly for a value.
            let result = lanes(&env)
            return result.e[0] <= 1e-6 * max(1, abs(result.v[0])) ? Complex(result.v[0]) : .nan
        }
    }
}
