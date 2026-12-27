import Foundation

/// Sums and integrals without an end that stand on the page, for words such as "diverges" further down.
struct Endless: Equatable {
    struct Entry: Equatable {
        /// `\sum_{n=1}^{\infty}\frac{1}{n}`, an improper integral, or a limit
        var expr: Expr
        var line: Int
    }

    private(set) var all: [Entry] = []
    /// The last limit. What it says about a sum is only a test.
    private(set) var limit: Entry?
    /// How many of them words have been said about.
    var answered = 0

    mutating func add(_ entry: Entry) {
        guard !all.contains(where: { $0.expr == entry.expr }) else { return }
        if all.count > 7 { (all, answered) = (Array(all.dropFirst()), max(0, answered - 1)) }
        all.append(entry)
    }

    mutating func note(_ limit: Entry) { self.limit = limit }
}

/// `\text{diverges}`, `\text{converges by the ratio test}`
extension Judge {
    /// Notes the infinite sums, the improper integrals and the limits in a line.
    mutating func noteEndless(_ claim: Claim) {
        for e in claim.exprs where e.usesCalculus || e.hasLongSum {
            e.visit { node in
                switch node {
                case .series(let a, let k, _, .infinity, false): if a.depends(on: k) { state.endless.add(.init(expr: withFormulas(node), line: line)) }
                case .integral(_, _, let from?, let to?) where node.variables.isEmpty:
                    if from.isInfinite || to.isInfinite || node.hasPoleAtBound { state.endless.add(.init(expr: node, line: line)) }
                case .limit(let a, let x, let to, _) where !node.hasLongSum && (!to.isZero || a.variables == [x]): state.endless.note(.init(expr: withFormulas(node), line: line))
                default: break
                }
            }
        }
    }

    /// The words are about what stands in front of them, or about the sum or integral further up. If it is not clear which one, there is nothing to say.
    mutating func judge(_ verdict: SeriesVerdict, _ step: Step) -> Finding {
        let page = state.endless, own = verdict.isBehind ? page.all.filter { $0.line == line } : [], open = Array(page.all.dropFirst(page.answered))
        let about = !own.isEmpty ? own : !open.isEmpty ? open : page.all
        state.endless.answered = page.all.count
        guard let last = about.last else { return aboutSequence(verdict) }
        let found = about.map { endings($0.expr, verdict) }
        guard let first = found.last ?? nil, found.allSatisfy({ $0?.isRight == first.isRight }) else { return .silent }
        if step.claim != .undefined, first.isRight, case .chain(let chain) = step.claim {
            // The series converges to 2
            state.expression = Strand(written: last.expr, line: line)
            return self.chain(chain, step)
        }
        if first.isRight { return .correct() }
        // A slip above may have led to it.
        guard !state.hasGap, state.expression?.fault == nil, state.claim?.fault == nil else { return .silent }
        return .wrong(Mistake(first.kind, first.reason, weight: 6))
    }

    /// Whether the words are right about it. `nil` if that is not plain.
    private func endings(_ e: Expr, _ verdict: SeriesVerdict) -> (isRight: Bool, reason: String, kind: MistakeKind)? {
        guard case .series(let a, let k, _, _, _) = e else {
            guard let (converges, reason) = identity.areaEnds(e) else { return nil }
            return (converges == verdict.converges, reason, .integral)
        }
        guard verdict.isAbsolute || verdict.isConditional else { return Convergence(a, k, algebra).map { ($0.converges == verdict.converges, $0.reason(a), .series) } }
        guard let sizes = Convergence.size(a, k), let known = Convergence(sizes, k, algebra) else { return nil }
        if verdict.isAbsolute { return (known.converges == verdict.converges, known.reason(sizes), .series) }
        if known.converges { return (false, "Here the sum of the sizes \(sizes.inline) converges as well, so it converges absolutely.", .series) }
        return Convergence(a, k, algebra).map { ($0.converges, $0.reason(a), .series) }
    }

    /// Nothing but a limit or the formula of a sequence is on the page.
    private func aboutSequence(_ verdict: SeriesVerdict) -> Finding {
        guard !verdict.isAbsolute, !verdict.isConditional else { return .silent }
        if let limit = state.endless.limit, let (a, x, to, side) = limit.expr.asLimit {
            let converges: Bool
            switch a.approach(by: x, to: to, side: side, algebra) {
            case .value(let value): converges = !value.isInfinite
            case .split, .swings: converges = false
            case .unknown: return .silent
            }
            if converges == verdict.converges { return .correct() }
            // \lim_{n\to\infty}\frac{n}{n+1} = 1, "diverges": that may be about the sum of these terms.
            let isAlone = verdict.isAboutSequence || verdict.isBehind && limit.line == line || state.expression?.written == limit.expr
            guard isAlone, !state.hasGap else { return .silent }
            return .wrong(Mistake(.limit, converges ? "This limit exists: \(a.inline) goes to a number." : "\(a.inline) does not go to a number.", weight: 5))
        }
        guard state.scope.sequences.count == 1, let sequence = state.scope.sequences.values.first, !sequence.needsTerms, sequence.index.name == sequence.letter else { return .silent }
        let ends: Bool
        switch sequence.body.approach(by: sequence.letter, to: .infinity, side: 0, algebra) {
        case .value(let value): ends = !value.isInfinite
        case .split, .swings: ends = false
        case .unknown: return .silent
        }
        // The sum of the terms may be meant.
        guard verdict.isAboutSequence || Convergence(sequence.body, sequence.letter, algebra)?.converges == ends else { return .silent }
        if ends == verdict.converges { return .correct() }
        guard !state.hasGap else { return .silent }
        return .wrong(Mistake(.limit, ends ? "This sequence has a limit: \(sequence.body.inline) goes to a number." : "\(sequence.body.inline) does not go to a number.", weight: 5))
    }
}

extension Expr {
    /// `\int_{0}^{1}\frac{1}{\sqrt{x}}\,dx`: the integrand has no value at one of the bounds.
    fileprivate var hasPoleAtBound: Bool {
        guard case .integral(let a, let x, let from?, let to?) = self, a.variables == [x] else { return false }
        return [from, to].contains { !a.number([x: $0.number()]).isFinite } || divergence != nil
    }
}
