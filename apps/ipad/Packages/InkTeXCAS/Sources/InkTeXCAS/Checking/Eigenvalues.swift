import Foundation

/// The identity matrix, and the way from a matrix over its characteristic polynomial to the eigenvalues.
extension Judge {
    // MARK: The identity matrix

    /// `I`, `E`, `I_{2}` and `\mathbf{1}`
    private func isIdentityName(_ name: String) -> Bool {
        guard state.scope.values[name] == nil else { return false }
        let base = name.range(of: "_{").map { String(name[..<$0.lowerBound]) } ?? name
        return ["I", "E", "\\mathbf{1}", "\\mathbb{1}", "\\mathbf{I}", "\\mathbb{I}", "\\mathbf{E}"].contains(base)
    }

    /// With everything put in that is known. Next to a matrix with entries, `A-\lambda I` takes `\lambda` away on the diagonal.
    func resolved(_ chain: Chain) -> Chain {
        var plain = Chain(chain.sides.map { $0.map { Side(state.scope.resolve($0.expr), latex: $0.latex) } }, chain.relations)
        if isFormula(chain) { plain.sides[0] = chain.left }
        guard plain.exprs.contains(where: \.hasMatrix), chain.left?.expr.name == nil else { return plain }
        // \lambda A = \begin{pmatrix}3&6\\9&12\end{pmatrix} after \lambda = 3
        let names = plain.exprs.variables.filter { !isIdentityName($0) }
        if !names.isEmpty, names.allSatisfy({ state.found[$0] != nil }), plain.exprs.contains(where: \.variables.isEmpty) { plain.sides = plain.sides.map { $0.map { Side($0.expr.replacing(state.found), latex: $0.latex) } } }
        // The parser reads a single I next to other capitals as 1 already.
        let marked = plain.sides.map { side in side.map { $0.latex.contains("I") || $0.expr.variables.contains(where: isIdentityName) } ?? false }
        guard marked.contains(true), !plain.exprs.contains(where: { $0.contains(where: isRowSum) }) else { return plain }
        let sides = plain.sides.map { $0?.expr.map { node in node.name.map(isIdentityName) == true ? .one : node } }
        let size = sides.lazy.compactMap { $0.flatMap(self.size) }.first
        return Chain(plain.sides.indices.map { i in
            guard let side = plain.sides[i], let e = sides[i] else { return nil }
            guard marked[i] else { return side }
            let whole = e.map { node -> Expr in
                guard case .sum(let all) = node, let n = all.lazy.compactMap(self.size).first else { return node }
                return .sum(all.map { $0.hasMatrix ? $0 : diagonal($0, n) })
            }
            return Side(whole.hasMatrix ? whole : size.map { diagonal(whole, $0) } ?? whole, latex: side.latex)
        }, plain.relations)
    }

    /// `A\mathbf{1}` adds up the rows: next to a matrix, `\mathbf{1}` is a column of ones.
    private func isRowSum(_ e: Expr) -> Bool {
        guard case .product(let all) = e else { return false }
        return all.contains { $0.name == "\\mathbf{1}" } && all.contains(where: \.hasMatrix)
    }

    /// The size of a square matrix.
    private func size(_ e: Expr) -> Int? {
        guard e.hasMatrix, case .matrix(let rows)? = try? algebra.value(e), rows.count == rows[0].count else { return nil }
        return rows.count
    }

    private func diagonal(_ e: Expr, _ n: Int) -> Expr {
        if case .negative(let a) = e { return .negative(diagonal(a, n)) }
        return .matrix((0..<n).map { i in (0..<n).map { $0 == i ? e : .zero } })
    }

    // MARK: Eigenvalues

    /// Remembers the square matrices on the page.
    mutating func noteMatrices(_ claim: Claim) {
        for e in claim.exprs {
            e.visit { node in
                guard case .matrix(let rows) = node, (2...4).contains(rows.count), rows.allSatisfy({ $0.count == rows.count && $0.allSatisfy(\.variables.isEmpty) }), !state.matrices.contains(rows) else { return }
                let isIdentity = rows.indices.allSatisfy { i in rows.indices.allSatisfy { rows[i][$0] == (i == $0 ? .one : .zero) } }
                if !isIdentity { state.matrices = state.matrices.suffix(5) + [rows] }
            }
        }
    }

    /// `\begin{vmatrix}2-\lambda&1\\1&2-\lambda\end{vmatrix}`
    private func characteristic(_ m: [[Expr]], _ x: String) -> Expr {
        .determinant(.matrix(m.indices.map { i in m.indices.map { $0 != i ? m[i][$0] : m[i][i].isZero ? .negative(.variable(x)) : m[i][i] - .variable(x) } }))
    }

    /// The degree of a polynomial in one letter with numbers as coefficients, and its leading coefficient.
    private func degree(_ e: Expr, _ x: String) -> (n: Int, top: Rational)? {
        guard let f = algebra.form(e), f.isPolynomial else { return nil }
        let c = f.top.coefficients(in: algebra.atom(.variable(x)))
        guard c.count > 1, c.allSatisfy({ $0.constant != nil }), let top = c[c.count - 1].constant else { return nil }
        return (c.count - 1, top)
    }

    /// A line about `\lambda` below a matrix or its characteristic polynomial: that polynomial is zero.
    mutating func seekEigenvalues(_ claim: Claim) {
        guard let x = claim.variables.sorted().first(where: { $0.hasPrefix("\\lambda") || $0.hasPrefix("\\mu") }).map({ $0.hasPrefix("\\mu") ? "\\mu" : "\\lambda" }), claim.variables.allSatisfy({ $0 == x || $0.hasPrefix(x + "_{") }),
              claim.chains.allSatisfy(\.isEquation), state.claim?.written.variables.contains(x) != true else { return }
        if let old = state.expression, old.written.variables == [x], degree(old.written, x)?.n ?? 0 > 1 {
            let slips = ScalarSlips(algebra: algebra)
            func atZero(_ e: Expr) -> Claim { .chain(Chain(e.hasMatrix ? slips.expanded(e) : e, .equal, .zero)) }
            state.claim = Strand(written: atZero(old.written), truth: old.truth.map(atZero), fault: old.fault, line: old.line)
            state.origin = state.claim?.written
            return
        }
        let values = claim.chains.compactMap { chain in chain.left?.expr.name != nil ? chain.right?.expr : nil }
        let isList = values.count == claim.chains.count && values.count > 1
        var fitting: [[Expr]]?
        for m in state.matrices {
            let p = characteristic(m, x)
            if let chain = claim.chain, !isList {
                guard let f = degree(chain.exprs[0] - chain.exprs[1], x), f.n == m.count, f.top.magnitude.isOne else { continue }
                if state.matrices.count == 1 || isZero(p, x, like: chain) { fitting = m }
            } else if isList, values.count == m.count {
                guard state.matrices.count == 1 || values.allSatisfy({ identity.compare(p.replacing(x, with: $0), .zero, explains: false).isEqual }) else { continue }
                fitting = m
            }
        }
        guard let m = fitting else { return }
        let left = characteristic(m, x), claim = Claim.chain(Chain(ScalarSlips(algebra: algebra).expanded(left), .equal, .zero))
        begin(claim)
        state.source = .init(claim: claim, left: left, right: .zero, matrix: m)
    }

    private func isZero(_ p: Expr, _ x: String, like chain: Chain) -> Bool {
        guard case .scalar(let f)? = try? algebra.value(p), let g = algebra.form(chain.exprs[0] - chain.exprs[1]) else { return false }
        return f == g || f == -g
    }

    /// `\chi_{A}(\lambda) = \lambda^{2}-4\lambda+3` or `p(\lambda) = (2-\lambda)^{2}-1` below a matrix.
    mutating func characteristicPolynomial(_ chain: Chain) -> Finding? {
        guard !state.matrices.isEmpty, chain.sides.count > 1, chain.relations[0] == .equal, case .apply(let name, 0, let arguments)? = chain.left?.expr, arguments.count == 1, let x = arguments[0].name,
              name.hasPrefix("\\chi") || ["\\lambda", "\\mu"].contains(x) && ["p", "P", "f", "q", "c"].contains(name.prefix { $0 != "_" }), let right = chain.sides[1]?.expr, let f = algebra.form(right), let (n, top) = degree(right, x), top.magnitude.isOne else { return nil }
        let all = state.matrices.filter { $0.count == n }
        for m in all {
            if case .scalar(let p)? = try? algebra.value(characteristic(m, x)), p == f || p == -f { return chain.sides.count == 2 ? noted(chain, x, .correct()) : nil }
        }
        guard all.count == 1, state.matrices.count == 1 else { return nil }
        let left = characteristic(all[0], x), sign = n % 2 == 1 && top.isOne ? Expr.negative(left) : left
        guard case .scalar(let p)? = try? algebra.value(sign) else { return nil }
        var best: Mistake?
        for slip in ScalarSlips(algebra: algebra).slips(sign) where slip.mistake.weight > best?.weight ?? 0 && algebra.form(slip.value) == f { best = slip.mistake }
        return noted(chain, x, .wrong(best ?? coefficients(all[0], right, x), correction: Chain(chain.left!.expr, .equal, algebra.expr(p)).latex), truth: algebra.expr(p))
    }

    private mutating func noted(_ chain: Chain, _ x: String, _ finding: Finding, truth: Expr? = nil) -> Finding {
        define(.chain(chain))
        state.expression = chain.sides[chain.sides.count - 1].map { Strand(written: $0.expr, truth: truth, fault: truth == nil ? nil : line, line: line) }
        state.claim = nil
        return finding
    }

    /// Which coefficient of a characteristic polynomial is off.
    func coefficients(_ m: [[Expr]], _ written: Expr, _ x: String) -> Mistake {
        let rule = "The characteristic polynomial is $\\det(A-\(x) I)$"
        guard m.count == 2, let f = algebra.form(written), case let c = f.top.coefficients(in: algebra.atom(.variable(x))), c.count == 3, let top = c[2].constant, let linear = c[1].constant, let last = c[0].constant,
              let trace = algebra.form(m[0][0] + m[1][1])?.constant, let product = algebra.form(m[0][0] * m[1][1] - m[0][1] * m[1][0])?.constant else { return Mistake(.determinant, rule + ". Check how it is worked out.", weight: 3) }
        let whole = rule + ", for a $2\\times 2$ matrix $\(x)^{2}-(a+d)\(x)+(ad-bc)$. "
        if linear == -trace * top { return Mistake(.determinant, whole + "Check $ad-bc$.", weight: 5) }
        if last == product * top { return Mistake(.determinant, whole + (linear == trace * top ? "The sum of the diagonal is taken away." : "Check the sum of the diagonal."), weight: 5) }
        return Mistake(.determinant, whole.trimmingCharacters(in: .whitespaces), weight: 3)
    }

    /// Eigenvalues that do not belong to the matrix: their sum and product show it.
    func eigenvalues(_ m: [[Expr]], _ values: [Expr]) -> Mistake? {
        guard values.count == m.count, let trace = algebra.form(.sum(m.indices.map { m[$0][$0] }))?.constant, let sum = algebra.form(.sum(values)) else { return nil }
        if sum.constant != trace { return Mistake(.differentSolution, "The eigenvalues of a matrix add up to the sum of its diagonal, here $\(trace)$.", weight: 5) }
        guard case .scalar(let d)? = try? algebra.value(.determinant(.matrix(m))), let product = algebra.form(.product(values)), product != d else { return nil }
        return Mistake(.differentSolution, "Multiplied with each other, the eigenvalues of a matrix give its determinant, here $\(algebra.expr(d).latex)$.", weight: 5)
    }
}
