import Foundation
import InkTeXCAS
import XCTest

/// How long a step and a page take. The limits are for a release build: `swift test -c release -Xswiftc -enable-testing`. A debug build is about
/// ten times slower and only shows its times.
final class SpeedTests: XCTestCase {
    private func quantiles(_ times: [Double]) -> (p50: Double, p95: Double, p99: Double, max: Double) {
        let times = times.sorted()
        func at(_ p: Double) -> Double { times[min(times.count - 1, Int(p * Double(times.count)))] }
        return (at(0.5), at(0.95), at(0.99), times[times.count - 1])
    }

    private func report(_ name: String, _ times: [Double]) -> (p50: Double, p95: Double, p99: Double, max: Double) {
        let q = quantiles(times)
        print(String(format: "%@: %d, p50 %.3f ms, p95 %.3f ms, p99 %.3f ms, max %.1f ms", name, times.count, q.p50, q.p95, q.p99, q.max))
        return q
    }

    private func milliseconds(_ body: () -> Void) -> Double {
        let start = DispatchTime.now().uptimeNanoseconds
        body()
        return Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
    }

    private func assert(_ time: Double, below limit: Double, line: UInt = #line) {
        #if !DEBUG
        XCTAssertLessThan(time, limit, line: line)
        #endif
    }

    func testStepsAndPages() throws {
        let pages = try Page.sample(every: 1, inDebug: 41)
        for page in pages.prefix(50) { _ = StepChecker().check(page.lines) }
        var steps: [Double] = [], whole: [Double] = [], again: [Double] = []
        for page in pages {
            // Line by line, as it is written: only the last one is new.
            let checker = StepChecker()
            for n in 1...page.lines.count {
                let lines = Array(page.lines.prefix(n))
                steps.append(milliseconds { _ = checker.check(lines) })
                again.append(milliseconds { _ = checker.check(lines) })
            }
            whole.append(milliseconds { _ = StepChecker().check(page.lines) })
        }
        let step = report("new step", steps), page = report("page of \(pages.map(\.lines.count).reduce(0, +) / pages.count) lines on average", whole), known = report("page without changes", again)
        assert(step.p50, below: 2)
        assert(step.p99, below: 50)
        assert(page.p50, below: 10)
        assert(known.p99, below: 1)
    }

    /// Pages that are opened, so that every line is new. A page of working has five lines on average.
    func testAFullPage() throws { assert(try newPages(of: 10).p50, below: 10) }

    /// The hardest case: as many lines as fit on a page, from ten different exercises without a heading, where many lines are compared with all of those above them.
    /// The app does not wait for this, but it should be done within two frames.
    func testACrowdedPage() throws { assert(try newPages(of: 30).p50, below: 33) }

    private func newPages(of count: Int) throws -> (p50: Double, p95: Double, p99: Double, max: Double) {
        var lines: [MathLine] = [], times: [Double] = []
        for page in try Page.sample(every: 1, inDebug: 23) {
            lines += page.lines
            guard lines.count >= count else { continue }
            let full = Array(lines.prefix(count))
            times.append(milliseconds { _ = StepChecker().check(full) })
            lines = []
        }
        return report("page of \(count) new lines", times)
    }

    func testGraphs() {
        let axes: [[CGPoint]] = [(0...80).map { CGPoint(x: 5 * Double($0), y: 200) }, (0...80).map { CGPoint(x: 200, y: 5 * Double($0)) }]
        let curve = (-50...50).map { CGPoint(x: 200 + 2 * Double($0), y: 200 - Double($0 * $0) / 20) }
        let times = (0..<60).map { i in milliseconds { _ = GraphChecker.check(ink: axes + [curve.map { CGPoint(x: $0.x + Double(i % 7), y: $0.y) }], labels: [.init(id: 1, bounds: CGRect(x: 300, y: 60, width: 70, height: 30), latex: i % 2 == 0 ? "y=x^{2}" : "y=\\cos x")]) } }
        assert(report("graph with one label", times).p50, below: 10)
    }
}
