import CoreGraphics
import Foundation

/// One object on the page: a group of strokes, and for an equation also its readings.
struct PageObject: Identifiable, Sendable, Equatable {
    /// Fingerprint of the strokes, so an untouched object keeps its identity while the rest of the page changes.
    let id: UInt64
    let kind: PageObjectKind
    let strokes: [RawStroke]
    let bounds: CGRect
    var greedy: EquationReading?
    var refined: EquationReading?
    /// LaTeX typed by the user. It wins until the strokes change.
    var edit: String?
    var readingFailed = false

    init(kind: PageObjectKind, strokes: [RawStroke]) {
        id = strokes.fingerprint
        self.kind = kind
        self.strokes = strokes
        bounds = strokes.bounds
    }

    var reading: EquationReading? { refined ?? greedy }
    var latex: String? { edit ?? reading?.latex }
}

/// Objects in writing order, and relations as indices into them.
struct PageContent: Sendable, Equatable {
    struct Relation: Sendable, Hashable {
        var from: Int
        var to: Int
        var kind: PageRelationKind
    }

    var objects: [PageObject] = []
    var relations: [Relation] = []

    init(objects: [PageObject] = [], relations: [Relation] = []) {
        self.objects = objects
        self.relations = relations
    }

    init(_ analysis: PageAnalysis, strokes: [RawStroke]) {
        objects = analysis.groups.map { group in PageObject(kind: group.kind, strokes: group.strokes.map { strokes[$0] }) }
        // A box around an equation yields both `encloses` and `labels` for the pair. Saying it once is enough.
        let enclosed = Set(analysis.relations.filter { $0.kind == .encloses }.map { [$0.from, $0.to] })
        relations = analysis.relations
            .filter { $0.kind != .labels || !enclosed.contains([$0.to, $0.from]) && !enclosed.contains([$0.from, $0.to]) }
            .map { Relation(from: $0.from, to: $0.to, kind: $0.kind) }
    }

    var equations: [PageObject] { objects.filter { $0.kind == .equation } }
}

extension [RawStroke] {
    /// Depends only on the points of these strokes and their order, not on pen timing or other strokes.
    var fingerprint: UInt64 {
        var hash: UInt64 = 0xcbf2_9ce4_8422_2325
        func mix(_ value: UInt64) {
            hash = (hash ^ value) &* 0x9e37_79b9_7f4a_7c15
            hash ^= hash >> 32
        }
        for stroke in self {
            mix(UInt64(stroke.points.count))
            for point in stroke.points {
                mix(point.x.bitPattern)
                mix(point.y.bitPattern)
            }
        }
        return hash
    }

    var bounds: CGRect {
        var (left, top, right, bottom) = (Double.infinity, Double.infinity, -Double.infinity, -Double.infinity)
        for stroke in self {
            for point in stroke.points {
                left = Swift.min(left, point.x)
                right = Swift.max(right, point.x)
                top = Swift.min(top, point.y)
                bottom = Swift.max(bottom, point.y)
            }
        }
        return left <= right ? CGRect(x: left, y: top, width: right - left, height: bottom - top) : .null
    }
}

extension CGRect {
    /// Shortest distance between the edges of two rectangles; 0 if they touch.
    func gap(to other: CGRect) -> CGFloat {
        hypot(max(0, other.minX - maxX, minX - other.maxX), max(0, other.minY - maxY, minY - other.maxY))
    }
}
