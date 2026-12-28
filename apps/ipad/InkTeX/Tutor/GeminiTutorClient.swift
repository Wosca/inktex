import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

/// Gemini REST client for the tutor. The API key is passed in per call (it lives in the Keychain) and is
/// never logged, stored elsewhere, or included in error messages.
final class GeminiTutorClient: @unchecked Sendable {
    struct GeminiError: LocalizedError {
        let message: String
        let status: Int
        var errorDescription: String? { message }
    }

    struct Answer {
        var verdict: TutorVerdict
        var modelUsed: String
        var elapsedMs: Double
        var repaired: Bool
        var fallbacks: [String]
    }

    // Chosen from the free-tier quotas: Flash-Lite allows 15 RPM / 500 requests a day, Flash only 5 RPM / 20 a day.
    static let defaultModel = "gemini-3.1-flash-lite"
    static let fallbackChain = ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemini-3-flash-preview", "gemini-3.6-flash"]
    static let modelChoices = fallbackChain + ["gemini-3.8-flash"]

    private let session: URLSession
    private var unhealthyUntil: [String: Date] = [:]
    private let lock = NSLock()

    init(session: URLSession = .shared) { self.session = session }

    // MARK: - prompt

    static func systemPrompt(vocabulary: [String]) -> String {
        let vocab = vocabulary.isEmpty ? "" : """

        Write hint_words using ONLY these words (they are pre-written in the tutor's handwriting; anything else has
        to be written live and is slow): \(vocabulary.joined(separator: " "))
        """
        return #"""
        You are a concise, Socratic math tutor looking over a student's handwritten work on an iPad.
        The student's lines were transcribed from handwriting by a recogniser, so expect small transcription noise
        (e.g. 'Z' vs 'z', missing braces); judge the mathematics, not the typesetting.

        Your hint will be HANDWRITTEN in the page margin next to the mistake, like a good teacher's pencil note.
        It must be short, but it must make sense on its own and point at THIS specific mistake:
        - hint_math: either "" or ONE short standard LaTeX expression (at most ~16 tokens) that isolates the exact
          piece of work to redo (e.g. the term whose derivative went wrong), WITHOUT giving the final answer.
          Standard LaTeX only: no \text, no \displaystyle, no \left / \right, no \boxed, no \mathrm, no $ delimiters.
        - hint_words: ONE short, natural Socratic question (3 to 5 lowercase words, ending in "?") that names what
          went wrong in the student's own terms and makes them look again, without stating the answer. It is read
          together with hint_math, so it may refer to it ("this", "that term").
          Good: "where is the minus now?", "what about the minus?", "is x constant here?",
                "what is inside the root?", "did you divide both sides?", "does this power drop by one?"
          Bad (too vague or generic, never use these): "watch the sign?", "check the sign", "check again",
                "be careful", "chain rule?", "check exponent", "looks wrong".
          Use short everyday words of at most 7 letters each (say "minus" not "negative", "power" not "exponent").
          Plain ASCII lowercase letters and spaces only, plus the final "?". No digits, symbols or math in hint_words.
        - Never do the step for them: no computed results, no corrected expressions, no numbers worked out.

        Examples (different problems from the student's, showing the style):
        - "f(t)=5-t^{2}" then "f'(t)=2t"  ->  hint_math "\frac{d}{dt}(-t^{2})", hint_words "where is the minus now?"
        - "(x+2)^{2}=x^{2}+4"            ->  hint_math "(x+2)(x+2)", hint_words "what about the middle term?"
        - "y=\sin(3x)" then "y'=\cos(3x)" ->  hint_math "\frac{d}{dx}(3x)", hint_words "what about the inside?"
        - "2x+3=11" then "2x=14"          ->  hint_math "2x+3-3", hint_words "add or take away three?"

        Decide status:
        - "error": some line is mathematically wrong given the earlier lines. error_line is the 1-based index of the
          FIRST wrong line. error_region says where on that line the mistake is: "right" (right-hand side, after '='),
          "left" (left-hand side), or "whole".
        - "correct": the work so far is mathematically valid (a correct step, a correct final answer, or a valid identity).
        - "incomplete": only a problem statement / definition with no attempted step yet. Use hint_words for a gentle
          short question (e.g. "what do you want to find?") and hint_math "".
        For "correct" and "incomplete", set error_line to 0 and error_region to "whole".
        explanation: one or two plain-text sentences for the teacher's debug drawer (may name the fix).
        """# + vocab
    }

    static let schema: [String: Any] = [
        "type": "OBJECT",
        "properties": [
            "status": ["type": "STRING", "enum": ["correct", "error", "incomplete"]],
            "error_line": ["type": "INTEGER"],
            "error_region": ["type": "STRING", "enum": ["right", "left", "whole"]],
            "hint_math": ["type": "STRING"],
            "hint_words": ["type": "STRING"],
            "explanation": ["type": "STRING"],
        ],
        "required": ["status", "error_line", "error_region", "hint_math", "hint_words", "explanation"],
        "propertyOrdering": ["status", "error_line", "error_region", "hint_math", "hint_words", "explanation"],
    ]

    // MARK: - validation

    private static func matches(_ s: String, _ pattern: String) -> Bool {
        s.range(of: pattern, options: .regularExpression) != nil
    }

    static func sanitize(_ raw: [String: Any], lineCount: Int) -> TutorVerdict {
        let status = TutorVerdict.Status(rawValue: raw["status"] as? String ?? "") ?? .incomplete
        var line = (raw["error_line"] as? Int) ?? Int((raw["error_line"] as? Double) ?? 0)
        let region = TutorVerdict.Region(rawValue: raw["error_region"] as? String ?? "") ?? .whole
        var hm = (raw["hint_math"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        hm = hm.trimmingCharacters(in: CharacterSet(charactersIn: "$")).trimmingCharacters(in: .whitespaces)
        hm = hm.replacingOccurrences(of: #"\\(left|right)\b"#, with: "", options: .regularExpression)
        hm = hm.replacingOccurrences(of: #"\\(displaystyle|boxed)\s*"#, with: "", options: .regularExpression)
        if matches(hm, #"\\(text|mathrm|displaystyle|left|right|boxed|operatorname|mbox)\b"#) || hm.count > 90 { hm = "" }
        var hw = (raw["hint_words"] as? String ?? "").lowercased()
        hw = String(hw.unicodeScalars.filter { ("a"..."z").contains($0) || $0 == " " || $0 == "?" || $0 == "'" })
        hw = hw.split(separator: " ").prefix(6).joined(separator: " ")
        if status == .error {
            if !(1...max(1, lineCount)).contains(line) { line = lineCount }
        } else {
            line = 0
        }
        return TutorVerdict(status: status, errorLine: line, errorRegion: region, hintMath: hm, hintWords: hw,
                            explanation: String((raw["explanation"] as? String ?? "").prefix(600)))
    }

    /// Reasons a hint would read badly in the margin (used for one cheap repair round-trip).
    static func hintProblems(_ v: TutorVerdict, vocabulary: Set<String>) -> [String] {
        guard v.status == .error else { return [] }
        var out: [String] = []
        let words = v.hintWords.replacingOccurrences(of: "?", with: "").split(separator: " ").map(String.init)
        let long = words.filter { $0.count > 7 }
        if !long.isEmpty { out.append("hint_words uses long words (\(long.joined(separator: ", "))); use everyday words of at most 7 letters") }
        if !(3...5).contains(words.count) { out.append("hint_words must be 3 to 5 words") }
        if matches(v.hintWords, #"^(watch|check|be careful|careful|look again|recheck|chain rule|sign|what is the sign)\b"#)
            || !v.hintWords.hasSuffix("?") {
            out.append("hint_words must be a specific question about this mistake ending in '?', not a generic warning")
        }
        if !vocabulary.isEmpty {
            let outside = words.filter { !vocabulary.contains($0) }
            if !outside.isEmpty { out.append("hint_words may only use the listed words (not: \(outside.joined(separator: ", ")))") }
        }
        return out
    }

    // MARK: - transport

    private func post(_ body: [String: Any], model: String, key: String, timeout: TimeInterval) async throws -> ([String: Any], Double) {
        guard model.range(of: #"^[a-z0-9][a-z0-9.\-]{2,63}$"#, options: .regularExpression) != nil,
              let url = URL(string: "https://generativelanguage.googleapis.com/v1beta/models/\(model):generateContent") else {
            throw GeminiError(message: "Invalid Gemini model name", status: 400)
        }
        var req = URLRequest(url: url, timeoutInterval: timeout)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue(key, forHTTPHeaderField: "x-goog-api-key")
        req.httpBody = try JSONSerialization.data(withJSONObject: body)
        let t0 = Date()
        let data: Data
        let response: URLResponse
        do {
            (data, response) = try await session.data(for: req)
        } catch let e as URLError where e.code == .timedOut {
            throw GeminiError(message: "Gemini (\(model)) timed out", status: 504)
        } catch {
            throw GeminiError(message: "Gemini request failed (\((error as NSError).code))", status: 502)
        }
        let elapsed = Date().timeIntervalSince(t0) * 1000
        let code = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard code == 200 else {
            var msg = ""
            if let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let err = obj["error"] as? [String: Any] {
                msg = err["message"] as? String ?? ""
            }
            msg = String(msg.replacingOccurrences(of: key, with: "***").prefix(300))
            if code == 400, msg.lowercased().contains("thinking"),
               var gc = body["generationConfig"] as? [String: Any], gc["thinkingConfig"] != nil {
                gc.removeValue(forKey: "thinkingConfig")
                var b2 = body
                b2["generationConfig"] = gc
                return try await post(b2, model: model, key: key, timeout: timeout)
            }
            if code == 429 { throw GeminiError(message: "Gemini rate limit reached (\(model)). Wait a moment or pick another model.", status: 429) }
            throw GeminiError(message: "Gemini error \(code) (\(model)): \(msg)", status: [400, 403, 404, 503].contains(code) ? code : 502)
        }
        guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let cands = obj["candidates"] as? [[String: Any]],
              let content = cands.first?["content"] as? [String: Any],
              let parts = content["parts"] as? [[String: Any]] else {
            throw GeminiError(message: "Gemini returned no candidates", status: 502)
        }
        let text = parts.filter { ($0["thought"] as? Bool) != true }.compactMap { $0["text"] as? String }.joined()
        if let d = text.data(using: .utf8), let raw = try? JSONSerialization.jsonObject(with: d) as? [String: Any] {
            return (raw, elapsed)
        }
        if let open = text.firstIndex(of: "{"), let close = text.lastIndex(of: "}"),
           let d = String(text[open...close]).data(using: .utf8),
           let raw = try? JSONSerialization.jsonObject(with: d) as? [String: Any] {
            return (raw, elapsed)
        }
        throw GeminiError(message: "Gemini returned non-JSON output", status: 502)
    }

    func checkWork(lines: [String], model: String, key: String, vocabulary: [String],
                   timeout: TimeInterval) async throws -> (TutorVerdict, Double, Bool) {
        let numbered = lines.isEmpty ? "(empty page)"
            : lines.enumerated().map { "Line \($0.offset + 1): \($0.element)" }.joined(separator: "\n")
        var gen: [String: Any] = ["responseMimeType": "application/json", "responseSchema": Self.schema,
                                  "temperature": 0.2, "maxOutputTokens": 1024]
        if !model.contains("lite") { gen["thinkingConfig"] = ["thinkingLevel": "low"] }
        var body: [String: Any] = [
            "systemInstruction": ["parts": [["text": Self.systemPrompt(vocabulary: vocabulary)]]],
            "contents": [["role": "user", "parts": [["text": "Student's handwritten work (top to bottom):\n\(numbered)"]]]],
            "generationConfig": gen,
        ]
        let (raw, elapsed) = try await post(body, model: model, key: key, timeout: timeout)
        var verdict = Self.sanitize(raw, lineCount: lines.count)
        let vocabSet = Set(vocabulary)
        let problems = Self.hintProblems(verdict, vocabulary: vocabSet)
        var total = elapsed
        var repaired = false
        if !problems.isEmpty {  // one cheap repair round-trip (Flash-Lite allows 500 requests a day)
            var contents = body["contents"] as! [[String: Any]]
            let rawText = String(data: (try? JSONSerialization.data(withJSONObject: raw)) ?? Data(), encoding: .utf8) ?? "{}"
            contents.append(["role": "model", "parts": [["text": rawText]]])
            contents.append(["role": "user", "parts": [["text": "Rewrite the hint: " + problems.joined(separator: "; ")
                                                            + ". Keep status, error_line and error_region."]]])
            body["contents"] = contents
            if let second = try? await post(body, model: model, key: key, timeout: timeout) {
                total += second.1
                let v2 = Self.sanitize(second.0, lineCount: lines.count)
                if Self.hintProblems(v2, vocabulary: vocabSet).count < problems.count && v2.status == verdict.status {
                    verdict = v2
                    repaired = true
                }
            }
        }
        return (verdict, total, repaired)
    }

    /// Ask the requested model; retired / overloaded / rate-limited models fall back through the chain and are
    /// skipped for a while afterwards.
    func ask(lines: [String], requested: String?, key: String, vocabulary: [String]) async throws -> Answer {
        let first = requested ?? Self.defaultModel
        var chain = [first] + Self.fallbackChain.filter { $0 != first }
        let healthy = healthyModels(chain)
        chain = healthy + chain.filter { !healthy.contains($0) }
        var tried: [String] = []
        var last: GeminiError? = nil
        for (i, m) in chain.enumerated() {
            try Task.checkCancellation()
            do {
                let (v, ms, rep) = try await checkWork(lines: lines, model: m, key: key, vocabulary: vocabulary,
                                                       timeout: i < chain.count - 1 ? 10 : 25)
                setUnhealthy(m, until: nil)
                return Answer(verdict: v, modelUsed: m, elapsedMs: ms, repaired: rep, fallbacks: tried)
            } catch let e as GeminiError {
                last = e
                tried.append("\(m): \(e.status)")
                guard [404, 429, 500, 502, 503, 504].contains(e.status) else { break }
                setUnhealthy(m, until: Date().addingTimeInterval(e.status == 404 ? 3600 : 300))
            }
        }
        throw last ?? GeminiError(message: "Gemini unavailable", status: 502)
    }

    private func healthyModels(_ chain: [String]) -> [String] {
        lock.lock()
        defer { lock.unlock() }
        let now = Date()
        return chain.filter { (unhealthyUntil[$0] ?? .distantPast) < now }
    }

    private func setUnhealthy(_ model: String, until: Date?) {
        lock.lock()
        defer { lock.unlock() }
        unhealthyUntil[model] = until
    }
}
