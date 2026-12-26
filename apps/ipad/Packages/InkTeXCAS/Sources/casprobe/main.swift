import Foundation
import InkTeXCAS

// Checks working from standard input: one page per line, with `;;` between its lines and `|` before other readings of the ink.
//
//     echo '2(x+3)=14 ;; 2x+3=14' | swift run casprobe
//     casprobe --time < pages.txt
//
// `-w :: 2(x+3)=14 ;; 2x+3=14` states the marks that are expected; then only what differs is shown (all with --all).

let milliseconds = CommandLine.arguments.firstIndex(of: "--budget").flatMap { Double(CommandLine.arguments[$0 + 1]) }
let isTiming = CommandLine.arguments.contains("--time"), isShort = CommandLine.arguments.contains("--short"), showsAll = CommandLine.arguments.contains("--all")

func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e6 }

var times: [Double] = [], checked = 0, failed = 0
setvbuf(stdout, nil, _IOLBF, 0)
while var text = readLine() {
    guard !text.isEmpty else { continue }
    if text.hasPrefix("#") {
        print(text)
        continue
    }
    var expected: String?
    if let range = text.range(of: " :: ") {
        expected = String(text[..<range.lowerBound])
        text = String(text[range.upperBound...])
    }
    let lines = text.components(separatedBy: ";;").map { part -> MathLine in
        let readings = part.components(separatedBy: " | ").map { $0.trimmingCharacters(in: .whitespaces) }
        return MathLine(latex: readings[0], alternatives: Array(readings.dropFirst()))
    }
    if CommandLine.arguments.contains("--read") {
        for line in lines { print(line.obstacle.map(\.rawValue) ?? "ok", line.latex, separator: "\t") }
        continue
    }
    let checker = StepChecker(milliseconds: milliseconds), start = now()
    let marks = checker.check(lines)
    let time = now() - start
    times.append(time / Double(max(1, lines.count)))
    let verdict = marks.map { mark -> String in
        switch mark?.level {
        case nil: return "-"
        case .correct?: return "c"
        case .wrong?: return "w"
        case .incomplete?: return "i"
        case .misread?: return "m"
        }
    }.joined()
    if let expected {
        checked += 1
        if expected != verdict { failed += 1 } else if !showsAll { continue }
    }
    print(expected.map { $0 == verdict ? "" : "expected \($0), got " } ?? "", terminator: "")
    print(verdict, text, isTiming ? String(format: "  %.2f ms", time) : "")
    if isShort { continue }
    for (i, mark) in marks.enumerated() {
        guard let mark, mark.hint != nil || mark.note != nil else { continue }
        let parts = [mark.hint, mark.correction.map { "=> \($0)" }, mark.note.map { "note: \($0)" }, mark.follows.map { "follows line \($0 + 1)" }].compactMap { $0 }
        print("    \(i + 1): [\(mark.kind?.title ?? "")]", parts.joined(separator: "  "))
    }
}
if isTiming, !times.isEmpty {
    times.sort()
    func quantile(_ p: Double) -> Double { times[min(times.count - 1, Int(p * Double(times.count)))] }
    print(String(format: "ms per line: p50 %.3f  p95 %.3f  p99 %.3f  max %.3f", quantile(0.5), quantile(0.95), quantile(0.99), times[times.count - 1]))
}
if checked > 0 { print("\(checked - failed) of \(checked) as expected") }
