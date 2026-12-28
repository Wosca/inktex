import Foundation

/// Matrices with exact entries.
extension Algebra {
    /// Works out sums, products, powers and the like into one matrix. Throws if there is none.
    func matrix(_ e: Expr) throws -> Expr {
        switch try value(e) {
        case .matrix(let rows): return .matrix(rows.map { $0.map(expr) })
        case .scalar: throw AlgebraFailure.unsupported
        }
    }

    enum Value: Equatable {
        case scalar(Fraction)
        case matrix([[Fraction]])
    }

    func value(_ e: Expr) throws -> Value {
        guard e.contains(where: { if case .matrix = $0 { return true } else { return false } }) else { return .scalar(try fraction(e)) }
        switch e {
        case .matrix(let rows):
            guard let width = rows.first?.count, width > 0, rows.allSatisfy({ $0.count == width }) else { throw AlgebraFailure.unsupported }
            return .matrix(try rows.map { try $0.map { try fraction($0) } })
        case .negative(let a): return try scaled(try value(a), Fraction(-1))
        case .sum(let all):
            var result = try value(all[0])
            for next in all.dropFirst() {
                switch (result, try value(next)) {
                case (.scalar(let a), .scalar(let b)): result = .scalar(try add(a, b))
                case (.matrix(let a), .matrix(let b)):
                    guard a.count == b.count, a[0].count == b[0].count else { throw AlgebraFailure.undefined }
                    result = .matrix(try zip(a, b).map { try zip($0, $1).map { try add($0, $1) } })
                default: throw AlgebraFailure.undefined
                }
            }
            return result
        case .product(let all):
            var result = try value(all[0])
            for next in all.dropFirst() { result = try product(result, try value(next)) }
            return result
        case .quotient(let a, let b):
            guard case .scalar(let bottom) = try value(b) else { throw AlgebraFailure.undefined }
            return try scaled(try value(a), try divide(.one, bottom))
        case .power(let a, let n):
            guard let n = n.int, abs(n) <= 20 || abs(n) <= 1000 && a.variables.isEmpty else { throw AlgebraFailure.unsupported }
            guard case .matrix(let rows) = try value(a) else {
                // |\vec a|^{2}
                guard case .scalar(let size) = try value(a) else { throw AlgebraFailure.unsupported }
                return .scalar(try power(size, n))
            }
            // \vec a^{2} is \vec a\cdot\vec a.
            if n == 2, rows[0].count == 1, rows.count > 1 { return try product(.matrix(rows), .matrix(rows)) }
            guard rows.count == rows[0].count else { throw AlgebraFailure.undefined }
            var square = n < 0 ? try inverse(rows) : rows, result = Self.identity(rows.count), rest = abs(n)
            while rest > 0 {
                if rest % 2 == 1 { result = try product(result, square) }
                rest /= 2
                if rest > 0 { square = try product(square, square) }
            }
            return .matrix(result)
        case .transpose(let a):
            guard case .matrix(let rows) = try value(a) else { throw AlgebraFailure.unsupported }
            return .matrix(rows[0].indices.map { i in rows.map { $0[i] } })
        case .determinant(let a), .function(.abs, let a):
            guard case .matrix(let rows) = try value(a) else {
                // |\vec a\cdot\vec b|
                guard case .scalar(let number) = try value(a), case .function = e else { throw AlgebraFailure.unsupported }
                return .scalar(try fraction(.function(.abs, expr(number))))
            }
            if case .determinant = e { return .scalar(try determinant(rows)) }
            guard rows[0].count == 1 else { return .scalar(try determinant(rows)) }
            // The length of a vector.
            let square = try rows.reduce(Fraction.zero) { try add($0, try multiply($1[0], $1[0])) }
            return .scalar(try root(square, 2))
        case .cross(let a, let b):
            guard case .matrix(let u) = try value(a), case .matrix(let v) = try value(b), u.count == 3, v.count == 3, u[0].count == 1, v[0].count == 1 else { throw AlgebraFailure.undefined }
            return .matrix(try (0..<3).map { i in
                let (j, k) = ((i + 1) % 3, (i + 2) % 3)
                return [try subtract(try multiply(u[j][0], v[k][0]), try multiply(u[k][0], v[j][0]))]
            })
        case .apply("\\operatorname{tr}", 0, let all) where all.count == 1:
            guard case .matrix(let rows) = try value(all[0]), rows.count == rows[0].count else { throw AlgebraFailure.undefined }
            return .scalar(try rows.indices.reduce(.zero) { try add($0, rows[$1][$1]) })
        case .apply("\\operatorname{rank}", 0, let all) where all.count == 1:
            guard case .matrix(let rows) = try value(all[0]), rows.allSatisfy({ $0.allSatisfy { $0.constant != nil } }) else { throw AlgebraFailure.unsupported }
            return .scalar(Fraction(Rational(try rowReduced(rows).pivots.count)))
        case .derivative(let a, let name, let order):
            return try value((0..<order).reduce(a) { result, _ in result.differentiated(by: name) })
        case .root, .log, .function:
            // \arccos\frac{\vec a\cdot\vec b}{|\vec a||\vec b|}: numbers inside
            return .scalar(try fraction(e.with(try e.children.map { part in
                guard case .scalar(let number) = try value(part) else { throw AlgebraFailure.unsupported }
                return expr(number)
            })))
        default: throw AlgebraFailure.unsupported
        }
    }

    static func identity(_ n: Int) -> [[Fraction]] { (0..<n).map { i in (0..<n).map { $0 == i ? .one : .zero } } }

    private func scaled(_ a: Value, _ c: Fraction) throws -> Value {
        switch a {
        case .scalar(let value): return .scalar(try multiply(value, c))
        case .matrix(let rows): return .matrix(try rows.map { try $0.map { try multiply($0, c) } })
        }
    }

    private func product(_ a: Value, _ b: Value) throws -> Value {
        switch (a, b) {
        case (.scalar(let c), let other), (let other, .scalar(let c)): return try scaled(other, c)
        case (.matrix(let a), .matrix(let b)):
            // Two columns next to each other are a dot product.
            if a[0].count == 1, b[0].count == 1, a.count == b.count, a.count > 1 {
                return .scalar(try zip(a, b).reduce(.zero) { try add($0, try multiply($1.0[0], $1.1[0])) })
            }
            return .matrix(try product(a, b))
        }
    }

    func product(_ a: [[Fraction]], _ b: [[Fraction]]) throws -> [[Fraction]] {
        guard a[0].count == b.count else { throw AlgebraFailure.undefined }
        return try a.map { row in
            guard !Deadline.isOver else { throw AlgebraFailure.tooLarge }
            return try b[0].indices.map { j in try row.indices.reduce(.zero) { try add($0, try multiply(row[$1], b[$1][j])) } }
        }
    }

    func determinant(_ rows: [[Fraction]]) throws -> Fraction {
        let n = rows.count
        guard n > 0, n <= 6, rows.allSatisfy({ $0.count == n }) else { throw AlgebraFailure.undefined }
        if n == 1 { return rows[0][0] }
        return try (0..<n).reduce(.zero) { sum, j in
            if rows[0][j].isZero { return sum }
            let minor = rows.dropFirst().map { row in row.indices.filter { $0 != j }.map { row[$0] } }
            let part = try multiply(rows[0][j], try determinant(minor))
            return try add(sum, j % 2 == 0 ? part : -part)
        }
    }

    /// `\begin{pmatrix}d&-b\\-c&a\end{pmatrix}`, which is the inverse times the determinant. It exists for every square matrix.
    func adjugate(_ rows: [[Fraction]]) throws -> [[Fraction]] {
        guard (2...5).contains(rows.count), rows.allSatisfy({ $0.count == rows.count }) else { throw AlgebraFailure.undefined }
        return try rows.indices.map { i in
            try rows.indices.map { j in
                let part = try determinant(rows.indices.filter { $0 != j }.map { row in rows.indices.filter { $0 != i }.map { rows[row][$0] } })
                return (i + j) % 2 == 0 ? part : -part
            }
        }
    }

    func inverse(_ rows: [[Fraction]]) throws -> [[Fraction]] {
        let n = rows.count
        guard rows.allSatisfy({ $0.count == n }) else { throw AlgebraFailure.undefined }
        let joined = zip(rows, Self.identity(n)).map { $0 + $1 }
        let (reduced, pivots) = try rowReduced(joined, columns: n)
        guard pivots.count == n else { throw AlgebraFailure.undefined }
        return reduced.map { Array($0[n...]) }
    }

    /// Reduced row echelon form and the columns of the pivots.
    func rowReduced(_ rows: [[Fraction]], columns: Int? = nil) throws -> (rows: [[Fraction]], pivots: [Int]) {
        var rows = rows, pivots: [Int] = [], at = 0
        for column in 0..<(columns ?? rows[0].count) where at < rows.count {
            guard let pivot = (at..<rows.count).first(where: { !rows[$0][column].isZero }) else { continue }
            rows.swapAt(at, pivot)
            let lead = rows[at][column]
            rows[at] = try rows[at].map { try divide($0, lead) }
            for i in rows.indices where i != at && !rows[i][column].isZero {
                guard !Deadline.isOver else { throw AlgebraFailure.tooLarge }
                let factor = rows[i][column]
                rows[i] = try zip(rows[i], rows[at]).map { try subtract($0, try multiply(factor, $1)) }
            }
            pivots.append(column)
            at += 1
        }
        return (rows, pivots)
    }
}
