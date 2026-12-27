import Foundation

/// An equation with one letter that is still to be solved: `2x = 6` when `3y = 9` stands below it, before `x = 3` and `y = 3`.
struct OpenEquation: Equatable {
    let claim: Claim, line: Int
}

extension Judge {
    /// Remembers `2x = 6` when the equation for another letter comes next.
    mutating func leaveOpen(_ current: Strand<Claim>, for new: Claim) {
        if let y = single(new) { state.stillOpen[y] = nil }
        guard let x = single(current.written), single(new) != x, current.fault == nil, state.origin == current.written, !isSolved(current.written), current.written.chain?.isEquation == true else { return }
        state.stillOpen[x] = OpenEquation(claim: current.written, line: current.line)
    }

    /// `x = 3`, or `x = 3, y = 3`, below `2x = 6` and `3y = 9`
    mutating func solvesOpen(_ new: Claim, _ current: Strand<Claim>, _ step: Step) -> Finding? {
        guard !state.stillOpen.isEmpty else { return nil }
        let parts: [Claim]
        if case .all(let all) = new { parts = all } else { parts = [new] }
        let names = parts.compactMap { isSolved($0) ? single($0) : nil }, last = single(current.written)
        guard names.count == parts.count, Set(names).count == names.count, names.contains(where: { $0 != last && state.stillOpen[$0] != nil }), names.allSatisfy({ $0 == last && !isSolved(current.written) || state.stillOpen[$0].map { line - $0.line < 12 } == true }) else { return nil }
        var findings: [Finding] = []
        for (x, part) in zip(names, parts) {
            var judge = self
            judge.state.stillOpen = [:]
            if x != last, let old = state.stillOpen[x] { judge.begin(old.claim) }
            let finding = judge.followed(part, step)
            // Another value for a letter may as well be given for something else.
            guard finding.rank == 1 || finding.rank == 3 else { return nil }
            findings.append(finding)
        }
        for x in names { state.stillOpen[x] = nil }
        if isSolved(current.written) || names.contains(where: { $0 == last }) { state.claim = Strand(written: new, line: line) }
        state.known += new.facts
        state.found.merge(plainValues(new)) { $1 }
        return findings.dropFirst().reduce(findings[0]) { Finding.worse($0, $1) }
    }
}
