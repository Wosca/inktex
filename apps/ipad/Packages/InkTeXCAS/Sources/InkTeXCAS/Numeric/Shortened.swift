import Foundation

/// A solution with fewer digits than the exact one, although that is short enough to be written down.
enum Shortened: Int, Comparable {
    case no
    /// `x = 10` for `10.4`: it may have been rounded on purpose, but then the sign should say so.
    case perhaps
    /// `x = 4` for `4.1`: a digit was dropped.
    case yes

    static func < (a: Shortened, b: Shortened) -> Bool { a.rawValue < b.rawValue }

    /// `x = 3` for `\sqrt{10}`: two whole digits at most, and clearly off
    init(_ value: Double, as new: Expr) {
        guard case .number = new.unsigned.1, let number = WrittenNumber(new), abs(number.value) < 100, abs(number.value - value) > abs(value) * 0.01 else { self = .no; return }
        self = .perhaps
    }

    /// `isWritten` if the exact value stands on the page; `isMeasured` if there are decimals above.
    init(_ exact: Rational, as new: Expr, isWritten: Bool, isMeasured: Bool) {
        self = .no
        guard let number = WrittenNumber(new), let value = number.exact, value != exact, let places = exact.decimalPlaces, (1...3).contains(places) else { return }
        let gap = abs((value - exact).double), size = abs(exact.double), digits = Int(log10(size * pow(10, Double(places))) + 1.0001)
        if number.hasPoint {
            // 0.1 for 0.06, 3.2 for 3.25
            if gap > size * 0.05 || gap > number.unit * 0.499 && abs(value.double) < size { self = .perhaps }
        } else if digits <= 3 || !isMeasured {
            self = digits <= 2 && gap > size * 0.01 && !isWritten ? .yes : .perhaps
        }
    }
}
