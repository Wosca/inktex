import Foundation
#if DEBUG
@testable import InkTeXCAS
#else
import InkTeXCAS
#endif

// Checks working from standard input: one page per line, with `;;` between its lines and `|` before other readings of the ink.
//
//     echo '2(x+3)=14 ;; 2x+3=14' | swift run casprobe
//     casprobe --time < pages.txt
//
// `-w :: 2(x+3)=14 ;; 2x+3=14 ## also $3$` states the marks that are expected and a part of the text next to them;
// then only what differs is shown.
//
// --all          shows all pages, also those that are as expected
// --short        only marks, no texts
// --kind         names of the kinds instead of their titles
// --budget 100   milliseconds for each line
// --pace 20      microseconds that every look at the clock takes, in place of the real time (debug builds)
// --time         adds how long each page took, and the quantiles at the end
// --read         only tells which lines can be read
// --about        tells what the lines without a mark are
// --prepare      builds all tables before the first page, as the app does

let milliseconds = CommandLine.arguments.firstIndex(of: "--budget").flatMap { CommandLine.arguments.dropFirst($0 + 1).first.flatMap(Double.init) }
let isTiming = CommandLine.arguments.contains("--time"), isShort = CommandLine.arguments.contains("--short"), showsAll = CommandLine.arguments.contains("--all")

func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e6 }

func run() {
    #if DEBUG
    if let at = CommandLine.arguments.firstIndex(of: "--pace"), let pace = CommandLine.arguments.dropFirst(at + 1).first.flatMap(UInt64.init) { Deadline.pace = pace * 1000 }
    #endif
    if CommandLine.arguments.contains("--prepare") { StepChecker.prepare() }
    var times: [Double] = [], checked = 0, failed = 0
    setvbuf(stdout, nil, _IOLBF, 0)
    while var text = readLine() {
        guard !text.isEmpty else { continue }
        if text.hasPrefix("#") {
            print(text)
            continue
        }
        var expected: String?, words: String?
        if let range = text.range(of: " ## ") {
            words = String(text[range.upperBound...])
            text = String(text[..<range.lowerBound])
        }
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
        let isSaid = words.map { words in marks.contains { [$0?.hint, $0?.correction, $0?.note, $0?.kind?.title].contains { $0?.contains(words) == true } } } ?? true
        if let expected {
            checked += 1
            if expected != verdict || !isSaid { failed += 1 } else if !showsAll { continue }
        }
        print(expected.map { $0 == verdict ? "" : "expected \($0), got " } ?? "", isSaid ? "" : "expected \"\(words!)\" in ", separator: "", terminator: "")
        print(verdict, text, isTiming ? String(format: "  %.2f ms", time) : "")
        if isShort { continue }
        if CommandLine.arguments.contains("--about") { for (i, (line, mark)) in zip(lines, marks).enumerated() where mark == nil { print("    \(i + 1): about: \(checker.about(line))") } }
        for (i, mark) in marks.enumerated() {
            guard let mark, mark.hint != nil || mark.note != nil else { continue }
            let parts = [mark.hint, mark.correction.map { "=> \($0)" }, mark.note.map { "note: \($0)" }, mark.follows.map { "follows line \($0 + 1)" }].compactMap { $0 }
            print("    \(i + 1): [\((CommandLine.arguments.contains("--kind") ? mark.kind?.rawValue : mark.kind?.title) ?? "")]", parts.joined(separator: "  "))
        }
    }
    if isTiming, !times.isEmpty {
        times.sort()
        func quantile(_ p: Double) -> Double { times[min(times.count - 1, Int(p * Double(times.count)))] }
        print(String(format: "ms per line: p50 %.3f  p95 %.3f  p99 %.3f  max %.3f", quantile(0.5), quantile(0.95), quantile(0.99), times[times.count - 1]))
    }
    if checked > 0 { print("\(checked - failed) of \(checked) as expected") }
}

run()
