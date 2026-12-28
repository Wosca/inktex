import PencilKit
import SwiftUI
import XCTest
@testable import InkTeX

@MainActor
final class DemoTests: ShellTestCase {
    private func demos() throws -> [InkDemo] { try DemoLibrary.load(from: XCTUnwrap(DemoLibrary.bundledFolder)) }

    private func demo(_ strokes: [[[Double]]], width: Double = 200, height: Double = 100) -> InkDemo {
        InkDemo(
            id: "test", title: "Test", subtitle: "", mode: .equation, width: width, height: height, attribution: "",
            expected: [], strokes: strokes)
    }

    /// Puts a canvas on screen and collects what it reports.
    private func show(_ controller: PencilCanvasController, onChange: @escaping ([RawStroke]) -> Void = { _ in }) throws -> UIWindow {
        let scene = try XCTUnwrap(UIApplication.shared.connectedScenes.first as? UIWindowScene)
        let window = UIWindow(windowScene: scene)
        window.rootViewController = UIHostingController(
            rootView: PencilCanvasView(controller: controller, pencilOnly: false, isDark: false, onDrawingChanged: onChange))
        window.isHidden = false
        window.layoutIfNeeded()
        return window
    }

    func testBundledDemos() throws {
        let demos = try demos()
        XCTAssertEqual(demos.map(\.id), [
            "algebra-mistakes", "notebook-exercises", "calculus-mistakes", "graph-labels", "derivative-rules", "carried-slip", "fractions-logs", "nested-fractions",
            "fourier-integral", "matrix", "relativity-notes", "integral-flowchart",
        ])
        for demo in demos {
            XCTAssertFalse(demo.expected.isEmpty, demo.id)
            XCTAssertTrue(demo.attribution.contains("CC BY"), demo.id)
            let times = demo.rawStrokes.flatMap(\.points).compactMap(\.timeMs)
            XCTAssertEqual(times.first, 0, demo.id)
            XCTAssertEqual(times, times.sorted(), demo.id)
        }
    }

    func testBrokenDemosAreRefused() throws {
        try Data(#"["a.json"]"#.utf8).write(to: root.appendingPathComponent("index.json"))
        let json = #"{"id":"a","title":"","subtitle":"","mode":"page","width":1,"height":1,"attribution":"","expected":[],"strokes":[[[1,2]]]}"#
        try Data(json.utf8).write(to: root.appendingPathComponent("a.json"))
        XCTAssertThrowsError(try DemoLibrary.load(from: root))
    }

    func testTimelineFitsTheCanvas() throws {
        let demo = demo([[[0, 0, 0], [200, 100, 50]]])
        let same = DemoTimeline(demo: demo, canvas: CGSize(width: 200, height: 100), endMs: 1000)
        XCTAssertEqual(same.strokes[0].points.map(\.x), [0, 200])
        XCTAssertEqual(same.strokes[0].points.map(\.timeMs), [950, 1000])
        let larger = DemoTimeline(demo: demo, canvas: CGSize(width: 400, height: 200), endMs: 1000)
        XCTAssertEqual(larger.strokes[0].points.map(\.x), [100, 300], "centred, not enlarged")
        let smaller = DemoTimeline(demo: demo, canvas: CGSize(width: 100, height: 100), endMs: 1000)
        XCTAssertEqual(smaller.strokes[0].points.map(\.y), [25, 75])
    }

    func testTimelinePositions() {
        let demo = demo([[[0, 0, 0], [1, 1, 10], [2, 2, 20]], [[5, 5, 100], [6, 6, 110]]])
        let timeline = DemoTimeline(demo: demo, canvas: CGSize(width: 200, height: 100), endMs: 5000)
        XCTAssertEqual(timeline.durationMs, 110)
        let expected: [(Double, Int, Int)] = [(0, 0, 1), (15, 0, 2), (20, 1, 0), (99, 1, 0), (105, 1, 1), (110, 2, 0), (900, 2, 0)]
        for (time, finished, partial) in expected {
            XCTAssertEqual(timeline.position(at: time), .init(finished: finished, partialPoints: partial), "\(time)")
        }
        XCTAssertEqual(timeline.position(at: 105, after: 1), .init(finished: 1, partialPoints: 1))
    }

    func testFinishedStrokesComeBackExactly() async throws {
        for demo in try demos() {
            let controller = PencilCanvasController()
            var reported: [RawStroke] = []
            let window = try show(controller) { reported = $0 }
            defer { window.isHidden = true }
            let timeline = DemoTimeline(demo: demo, canvas: CGSize(width: 1100, height: 1200), endMs: 1_800_000_000_000)
            for stroke in timeline.strokes { controller.addStrokes([stroke]) }
            XCTAssertEqual(controller.extractRawStrokes(), timeline.strokes, demo.id)
            XCTAssertFalse(controller.hasUserInk)
            try await wait("the change reaches the view") { reported == timeline.strokes }
            try await wait("the stroke count") { controller.strokeCount == demo.strokes.count }
        }
    }

    func testTheInkOutlivesItsView() async throws {
        let controller = PencilCanvasController()
        var window: UIWindow? = try show(controller)
        controller.addStrokes([RawStroke(points: [.init(x: 1, y: 2, timeMs: 3), .init(x: 4, y: 5, timeMs: 6)])])
        window?.isHidden = true
        window = nil
        window = try show(controller)
        XCTAssertEqual(controller.extractRawStrokes().count, 1)
        XCTAssertEqual(controller.canvasView?.window, window)
        window?.isHidden = true
    }

    func testCanvasesDoNotShareUndo() async throws {
        let first = PencilCanvasController(), second = PencilCanvasController()
        let windows = [try show(first), try show(second)]
        defer { windows.forEach { $0.isHidden = true } }
        XCTAssertNotNil(first.canvasView?.undoManager)
        XCTAssertFalse(first.canvasView?.undoManager === second.canvasView?.undoManager)
    }

    func testPlaybackWritesAtRecordedSpeed() async throws {
        let controller = PencilCanvasController(), player = DemoPlayer()
        var reports: [Int] = [], penDowns = 0
        controller.onPenDown = { penDowns += 1 }
        let window = try show(controller) { reports.append($0.count) }
        defer { window.isHidden = true }
        let demo = demo([[[0, 0, 0], [50, 50, 300]], [[60, 0, 600], [90, 50, 900]]])

        let start = Date()
        player.play(demo, on: controller)
        XCTAssertEqual(controller.canvasView?.drawingGestureRecognizer.isEnabled, false)
        try await wait("first stroke") { controller.extractRawStrokes().count == 1 }
        XCTAssertEqual(player.state, .playing)
        try await wait("end") { player.state == .finished }
        let seconds = Date().timeIntervalSince(start)
        print(String(format: "SHELL a 0.90 s demo played in %.2f s", seconds))
        XCTAssertGreaterThan(seconds, 0.85)
        XCTAssertEqual(controller.extractRawStrokes().count, 2)
        XCTAssertEqual(controller.canvasView?.drawingGestureRecognizer.isEnabled, true)
        XCTAssertEqual(penDowns, 2)
        try await wait("live reports") { reports.contains(1) && reports.last == 2 }
    }

    func testPauseSkipAndStop() async throws {
        let controller = PencilCanvasController(), player = DemoPlayer()
        let window = try show(controller)
        defer { window.isHidden = true }
        let demo = demo([[[0, 0, 0], [50, 50, 200]], [[60, 0, 60_000], [90, 50, 60_100]]])
        player.play(demo, on: controller)
        try await wait("first stroke") { controller.extractRawStrokes().count == 1 }
        player.togglePause()
        XCTAssertEqual(player.state, .paused)
        player.togglePause()
        XCTAssertEqual(player.state, .playing)
        player.togglePause()
        player.skipToEnd()
        XCTAssertEqual(player.state, .finished)
        XCTAssertEqual(controller.extractRawStrokes().count, 2)

        player.play(demo, on: controller)
        XCTAssertEqual(controller.extractRawStrokes().count, 0)
        try await wait("first stroke again") { controller.extractRawStrokes().count == 1 }
        player.stop()
        XCTAssertEqual(player.state, .idle)
        XCTAssertEqual(controller.extractRawStrokes().count, 1, "stopping keeps what was written")
    }
}
