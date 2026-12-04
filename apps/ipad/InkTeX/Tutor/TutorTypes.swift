import Foundation

/// One recognised line of the student's work.
struct TutorLine: Sendable {
    var index: Int            // 1-based, top to bottom
    var latex: String
    var strokeIndices: [Int]  // into the page's stroke array
    var box: TBox
}

struct TutorVerdict: Codable, Equatable, Sendable {
    enum Status: String, Codable, Sendable { case correct, error, incomplete }
    enum Region: String, Codable, Sendable { case right, left, whole }

    var status: Status
    var errorLine: Int
    var errorRegion: Region
    var hintMath: String
    var hintWords: String
    var explanation: String
}

enum TutorInkRole: String, Sendable {
    case underline, arrow, hintMath, hintWords, check
}

/// A stroke the tutor writes on the page: view-space points with a timestamp (ms from the start of playback).
struct TutorInkStroke: Sendable {
    var points: [TPoint]
    var times: [Double]
    var role: TutorInkRole
    var startMs: Double { times.first ?? 0 }
    var endMs: Double { times.last ?? 0 }
}

/// Handwriting for one word or symbol, in InkForge glyph units (x right, y down, origin at the ink's top-left).
struct WordInk: Sendable {
    var strokes: [TStroke]
    var times: [[Double]]?   // pre-timed (cached words); nil -> timed at layout time
    var body: Double         // letter-body size used to scale words consistently
}

/// Pre-written vocabulary shipped with the app (`tutor_word_ink.json`, built by apps/ipad/tools/build_word_ink.py).
final class WordInkCache: @unchecked Sendable {
    let words: [String: WordInk]
    var vocabulary: [String] { words.keys.filter { $0 != "?" }.sorted() }

    init(words: [String: WordInk]) { self.words = words }

    static func load(from url: URL) throws -> WordInkCache {
        let data = try Data(contentsOf: url)
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let entries = root["words"] as? [String: Any] else {
            throw NSError(domain: "InkTeX.Tutor", code: 10,
                          userInfo: [NSLocalizedDescriptionKey: "tutor_word_ink.json is malformed"])
        }
        var out: [String: WordInk] = [:]
        for (word, value) in entries {
            guard let e = value as? [String: Any], let strokes = e["strokes"] as? [[[Double]]] else { continue }
            let pts = strokes.map { $0.map { TPoint($0[0], $0[1]) } }
            let times = strokes.map { $0.map { $0.count > 2 ? $0[2] : 0 } }
            out[word] = WordInk(strokes: pts, times: times, body: (e["body"] as? Double) ?? 1.0)
        }
        return WordInkCache(words: out)
    }

    static func loadBundled() -> WordInkCache? {
        guard let url = Bundle.main.url(forResource: "tutor_word_ink", withExtension: "json") else { return nil }
        return try? load(from: url)
    }
}
