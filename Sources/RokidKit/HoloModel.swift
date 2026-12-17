// The Revit model in holo mode: what has arrived, where it hangs, and what
// the line of sight touches.
//
// Messages follow Claude-Skydive's docs/holo.md. Geometry arrives in Revit's
// axes (Z up) in metres, relative to `origin`; the pose turns that into the
// renderer's world (Y up, -Z ahead, metres from the eye). No graphics API
// here, so all of it is unit-tested.

import Foundation
import simd

public final class HoloModel: @unchecked Sendable {
    public struct Piece: Sendable {
        public let id: Int64
        public let rgba: SIMD4<Float>
        public let positions: [SIMD3<Float>]
        public let indices: [UInt16]
        public let lo: SIMD3<Float>
        public let hi: SIMD3<Float>
    }

    public struct Meta: Sendable {
        public let category: String
        public let name: String
        public let level: String?
        public var label: String {
            [category, name].filter { !$0.isEmpty }.joined(separator: " · ") + (level.map { " · \($0)" } ?? "")
        }
    }

    private let lock = NSLock()
    private var rev = 0
    private var pieces: [Int64: [Piece]] = [:]
    private var meta: [Int64: Meta] = [:]
    private var _selected: Set<Int64> = []
    /// Bumped whenever the geometry changes, so the renderer knows to rebuild.
    public private(set) var generation = 0

    public private(set) var origin = SIMD3<Float>(0, 0, 0)
    /// Bounding box in metres, relative to `origin`.
    public private(set) var lo = SIMD3<Float>(-1, -1, 0)
    public private(set) var hi = SIMD3<Float>(1, 1, 1)
    public private(set) var title = ""
    public private(set) var complete = false
    public private(set) var truncated = false
    public private(set) var triangles = 0
    public private(set) var lastError: String?

    public init() {}

    public var selected: Set<Int64> { lock.lock(); defer { lock.unlock() }; return _selected }
    public var elementCount: Int { lock.lock(); defer { lock.unlock() }; return pieces.count }
    public var hasGeometry: Bool { lock.lock(); defer { lock.unlock() }; return !pieces.isEmpty }

    public func meta(for id: Int64) -> Meta? { lock.lock(); defer { lock.unlock() }; return meta[id] }

    public func setSelected(_ ids: Set<Int64>) {
        lock.lock(); _selected = ids; lock.unlock()
    }

    public func clear() {
        lock.lock()
        pieces.removeAll(); meta.removeAll(); _selected.removeAll()
        complete = false; truncated = false; triangles = 0; lastError = nil; title = ""
        generation += 1
        lock.unlock()
    }

    /// Every piece, and the generation they belong to.
    public func snapshot() -> (generation: Int, pieces: [Piece]) {
        lock.lock(); defer { lock.unlock() }
        return (generation, pieces.values.flatMap { $0 })
    }

    /// Take one message. Returns true if it was a holo model message.
    @discardableResult
    public func apply(_ m: [String: Any]) -> Bool {
        guard let t = m["t"] as? String else { return false }
        let mrev = (m["rev"] as? NSNumber)?.intValue
        lock.lock(); defer { lock.unlock() }
        switch t {
        case "holo-begin":
            rev = mrev ?? rev + 1
            pieces.removeAll(); meta.removeAll()
            complete = false; truncated = false; triangles = 0; lastError = nil
            if let o = Self.vector(m["origin"]) { origin = o }
            if let b = m["bbox"] as? [NSNumber], b.count == 6 {
                let f = b.map { $0.floatValue }
                lo = SIMD3(f[0], f[1], f[2]) - origin
                hi = SIMD3(f[3], f[4], f[5]) - origin
            }
            title = [m["doc"] as? String, m["view"] as? String].compactMap { $0 }.joined(separator: " — ")
            generation += 1
        case "holo-mesh":
            guard mrev == nil || mrev == rev,
                  let id = (m["id"] as? NSNumber)?.int64Value,
                  let v = (m["v"] as? String).flatMap({ Data(base64Encoded: $0) }),
                  let i = (m["i"] as? String).flatMap({ Data(base64Encoded: $0) }),
                  let piece = Self.piece(id: id, rgba: m["rgba"], vertices: v, indices: i) else { return true }
            pieces[id, default: []].append(piece)
            triangles += piece.indices.count / 3
            generation += 1
        case "holo-meta":
            guard mrev == nil || mrev == rev, let id = (m["id"] as? NSNumber)?.int64Value else { return true }
            meta[id] = Meta(category: m["cat"] as? String ?? "", name: m["name"] as? String ?? "",
                            level: m["level"] as? String)
        case "holo-del":
            guard mrev == nil || mrev == rev else { return true }
            for id in (m["ids"] as? [NSNumber] ?? []).map({ $0.int64Value }) {
                if let gone = pieces.removeValue(forKey: id) {
                    triangles -= gone.reduce(0) { $0 + $1.indices.count / 3 }
                }
                meta.removeValue(forKey: id)
            }
            generation += 1
        case "holo-end":
            guard mrev == nil || mrev == rev else { return true }
            complete = true
            truncated = m["truncated"] as? Bool ?? false
        case "holo-selected":
            _selected = Set((m["ids"] as? [NSNumber] ?? []).map { $0.int64Value })
        case "holo-error":
            lastError = m["msg"] as? String ?? "error"
        default:
            return false
        }
        return true
    }

    private static func vector(_ any: Any?) -> SIMD3<Float>? {
        guard let a = any as? [NSNumber], a.count == 3 else { return nil }
        return SIMD3(a[0].floatValue, a[1].floatValue, a[2].floatValue)
    }

    /// Decode one piece: float32 LE xyz triples and uint16 LE indices.
    static func piece(id: Int64, rgba: Any?, vertices: Data, indices: Data) -> Piece? {
        guard vertices.count % 12 == 0, indices.count % 6 == 0, !vertices.isEmpty, !indices.isEmpty else { return nil }
        let count = vertices.count / 12
        var positions = [SIMD3<Float>](repeating: .zero, count: count)
        vertices.withUnsafeBytes { raw in
            for k in 0..<count {
                let x = Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: k * 12, as: UInt32.self)))
                let y = Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: k * 12 + 4, as: UInt32.self)))
                let z = Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: k * 12 + 8, as: UInt32.self)))
                positions[k] = SIMD3(x, y, z)
            }
        }
        guard positions.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }) else { return nil }
        var list = [UInt16](repeating: 0, count: indices.count / 2)
        indices.withUnsafeBytes { raw in
            for k in 0..<list.count { list[k] = UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: k * 2, as: UInt16.self)) }
        }
        guard list.allSatisfy({ Int($0) < count }) else { return nil }
        var lo = positions[0], hi = positions[0]
        for p in positions { lo = simd_min(lo, p); hi = simd_max(hi, p) }
        let c = (rgba as? [NSNumber])?.map { $0.floatValue } ?? [0.8, 0.8, 0.8, 1]
        let colour = c.count == 4 ? SIMD4(c[0], c[1], c[2], c[3]) : SIMD4<Float>(0.8, 0.8, 0.8, 1)
        return Piece(id: id, rgba: simd_clamp(colour, .zero, SIMD4(repeating: 1)), positions: positions, indices: list, lo: lo, hi: hi)
    }

    /// The element the ray meets first, in model space (Revit axes, metres from origin), ignoring
    /// anything above the section height.
    public func pick(origin o: SIMD3<Float>, direction d: SIMD3<Float>, sectionZ: Float = .infinity) -> Int64? {
        lock.lock(); defer { lock.unlock() }
        var best: (t: Float, id: Int64)?
        let inv = SIMD3<Float>(1 / d.x, 1 / d.y, 1 / d.z)
        for (id, list) in pieces {
            for piece in list {
                // Slab test against the piece's box first.
                let t0 = (piece.lo - o) * inv, t1 = (piece.hi - o) * inv
                let tmin = simd_reduce_max(simd_min(t0, t1)), tmax = simd_reduce_min(simd_max(t0, t1))
                guard tmax >= max(tmin, 0), best.map({ tmin < $0.t }) ?? true else { continue }
                var k = 0
                while k + 2 < piece.indices.count {
                    let a = piece.positions[Int(piece.indices[k])], b = piece.positions[Int(piece.indices[k + 1])],
                        c = piece.positions[Int(piece.indices[k + 2])]
                    k += 3
                    if let t = Self.intersect(o, d, a, b, c), best.map({ t < $0.t }) ?? true {
                        let hit = o + d * t
                        if hit.z <= sectionZ { best = (t, id) }
                    }
                }
            }
        }
        return best?.id
    }

    /// Möller–Trumbore, both faces.
    static func intersect(_ o: SIMD3<Float>, _ d: SIMD3<Float>, _ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>) -> Float? {
        let e1 = b - a, e2 = c - a
        let p = simd_cross(d, e2)
        let det = simd_dot(e1, p)
        guard abs(det) > 1e-9 else { return nil }
        let invDet = 1 / det
        let s = o - a
        let u = simd_dot(s, p) * invDet
        guard u >= 0, u <= 1 else { return nil }
        let q = simd_cross(s, e1)
        let v = simd_dot(d, q) * invDet
        guard v >= 0, u + v <= 1 else { return nil }
        let t = simd_dot(e2, q) * invDet
        return t > 1e-6 ? t : nil
    }
}

/// Where the hologram hangs and how it is turned. World space is the renderer's: Y up, -Z ahead,
/// metres from the eye.
public struct HoloPose: Sendable {
    /// Facing direction at placement (yaw only, so the model stands upright).
    public var anchor = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
    public var distance: Float = 1.0
    public var drop: Float = 0.08
    /// Turntable spin and tilt toward you, radians.
    public var yaw: Float = 0
    public var pitch: Float = -0.35
    /// Metres of hologram per metre of building.
    public var scale: Float = 0.01
    /// Slid by two hands, metres, in the anchor's frame.
    public var offset = SIMD3<Float>(0, 0, 0)
    /// 1 = whole model; lower cuts it from the top.
    public var section: Float = 1

    public init() {}

    /// Place the model in front of the head at a size where its longest side is `size` metres.
    public mutating func place(head: simd_quatf, lo: SIMD3<Float>, hi: SIMD3<Float>, size: Float = 0.45) {
        let forward = head.act(SIMD3<Float>(0, 0, -1))
        let heading = atan2(-forward.x, -forward.z)
        anchor = simd_quatf(angle: heading, axis: SIMD3(0, 1, 0))
        let extent = simd_reduce_max(hi - lo)
        scale = extent > 1e-3 ? size / extent : 1
        yaw = 0; pitch = -0.35; offset = .zero; section = 1
    }

    /// Revit axes (Z up) to the renderer's (Y up): (x, y, z) -> (x, z, -y).
    public static let revitToWorld = simd_float4x4(columns: (
        SIMD4(1, 0, 0, 0), SIMD4(0, 0, -1, 0), SIMD4(0, 1, 0, 0), SIMD4(0, 0, 0, 1)))

    public func modelMatrix(centre: SIMD3<Float>) -> simd_float4x4 {
        let position = anchor.act(SIMD3(offset.x, -drop + offset.y, -distance + offset.z))
        let t = simd_float4x4(columns: (SIMD4(1, 0, 0, 0), SIMD4(0, 1, 0, 0), SIMD4(0, 0, 1, 0), SIMD4(position, 1)))
        let r = simd_float4x4(anchor) * simd_float4x4(simd_quatf(angle: pitch, axis: SIMD3(1, 0, 0)))
            * simd_float4x4(simd_quatf(angle: yaw, axis: SIMD3(0, 1, 0)))
        let s = simd_float4x4(diagonal: SIMD4(scale, scale, scale, 1))
        // Turn about the model's own middle.
        let c = simd_float4x4(columns: (SIMD4(1, 0, 0, 0), SIMD4(0, 1, 0, 0), SIMD4(0, 0, 1, 0), SIMD4(-centre, 1)))
        return t * r * s * Self.revitToWorld * c
    }

    /// The section height in model space for a box from lo to hi.
    public func sectionZ(lo: SIMD3<Float>, hi: SIMD3<Float>) -> Float {
        section >= 0.999 ? .infinity : lo.z + section * (hi.z - lo.z)
    }

    public mutating func applyGesture(_ kind: String, _ a: Float, _ b: Float) {
        switch kind {
        case "rotate":
            yaw += a
            pitch = min(max(pitch + b, -1.4), 1.4)
        case "twist": yaw -= a
        case "scale": scale = min(max(scale * a, 1e-5), 50)
        case "move":
            offset.x += a * 1.2
            offset.y -= b * 1.2
        case "section": section = min(max(section + a, 0.02), 1)
        default: break
        }
    }
}
