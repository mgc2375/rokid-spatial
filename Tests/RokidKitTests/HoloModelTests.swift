import XCTest
import simd
@testable import RokidKit

final class HoloModelTests: XCTestCase {
    static func b64(_ floats: [Float]) -> String {
        var d = Data(); for f in floats { var le = f.bitPattern.littleEndian; d.append(Data(bytes: &le, count: 4)) }
        return d.base64EncodedString()
    }
    static func b64i(_ ints: [UInt16]) -> String {
        var d = Data(); for i in ints { var le = i.littleEndian; d.append(Data(bytes: &le, count: 2)) }
        return d.base64EncodedString()
    }
    /// A 2 x 2 m quad at height z, as one piece.
    static func quad(id: Int64, z: Float, rev: Int = 1) -> [String: Any] {
        ["t": "holo-mesh", "rev": rev, "id": id, "rgba": [1, 0.5, 0.25, 1],
         "v": b64([-1, -1, z, 1, -1, z, 1, 1, z, -1, 1, z] as [Float]), "i": b64i([0, 1, 2, 0, 2, 3] as [UInt16])]
    }
    static let begin: [String: Any] = ["t": "holo-begin", "rev": 1, "doc": "Tower", "view": "{3D}",
                                       "origin": [10, 20, 0], "bbox": [9, 19, 0, 11, 21, 6], "elements": 2]

    func testStreamDeleteAndOldRevisions() {
        let m = HoloModel()
        m.apply(Self.begin)
        XCTAssertEqual(m.lo, SIMD3(-1, -1, 0)); XCTAssertEqual(m.hi, SIMD3(1, 1, 6))
        m.apply(Self.quad(id: 1, z: 0)); m.apply(Self.quad(id: 2, z: 3))
        m.apply(["t": "holo-meta", "rev": 1, "id": 2, "cat": "Floors", "name": "Slab 200", "level": "Level 2"])
        m.apply(["t": "holo-end", "rev": 1, "tris": 4, "truncated": false])
        XCTAssertEqual(m.elementCount, 2); XCTAssertEqual(m.triangles, 4); XCTAssertTrue(m.complete)
        XCTAssertEqual(m.meta(for: 2)?.label, "Floors · Slab 200 · Level 2")
        XCTAssertEqual(m.title, "Tower — {3D}")
        m.apply(Self.quad(id: 3, z: 1, rev: 0))       // an old export's piece: ignored
        XCTAssertEqual(m.elementCount, 2)
        m.apply(["t": "holo-del", "rev": 1, "ids": [1]])
        XCTAssertEqual(m.elementCount, 1); XCTAssertEqual(m.triangles, 2)
        let piece = m.snapshot().pieces[0]
        XCTAssertEqual(piece.rgba, SIMD4(1, 0.5, 0.25, 1))
        XCTAssertEqual(piece.positions[2], SIMD3(1, 1, 3))
    }

    func testBadPiecesAreRefused() {
        let m = HoloModel(); m.apply(Self.begin)
        var bad = Self.quad(id: 1, z: 0); bad["i"] = Self.b64i([0, 1, 9] as [UInt16])   // index past the vertices
        m.apply(bad)
        XCTAssertFalse(m.hasGeometry)
    }

    func testPickFindsTheNearestAndRespectsTheSection() {
        let m = HoloModel(); m.apply(Self.begin)
        m.apply(Self.quad(id: 1, z: 0)); m.apply(Self.quad(id: 2, z: 3))
        // Looking straight down from above: the upper slab is first...
        XCTAssertEqual(m.pick(origin: SIMD3(0.2, 0.1, 10), direction: SIMD3(0, 0, -1)), 2)
        // ...unless the section cuts it away.
        XCTAssertEqual(m.pick(origin: SIMD3(0.2, 0.1, 10), direction: SIMD3(0, 0, -1), sectionZ: 2), 1)
        XCTAssertNil(m.pick(origin: SIMD3(5, 5, 10), direction: SIMD3(0, 0, -1)))
    }

    func testThePoseStandsTheModelUpInFrontAndGesturesTurnIt() {
        var pose = HoloPose()
        pose.place(head: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), lo: SIMD3(-10, -10, 0), hi: SIMD3(10, 10, 6))
        XCTAssertEqual(pose.scale, 0.45 / 20, accuracy: 1e-6)
        let m = pose.modelMatrix(centre: SIMD3(0, 0, 3))
        let centre = m * SIMD4<Float>(0, 0, 3, 1)
        XCTAssertEqual(centre.z, -1, accuracy: 1e-4)        // a metre ahead
        XCTAssertLessThan(centre.y, 0)                       // a little below the eyes
        // Revit's up (Z) is the world's up (Y), give or take the tilt toward you.
        let up = simd_normalize((m * SIMD4<Float>(0, 0, 1, 0)).xyz3)
        XCTAssertGreaterThan(up.y, 0.9)
        pose.applyGesture("scale", 2, 0); XCTAssertEqual(pose.scale, 0.045, accuracy: 1e-6)
        pose.applyGesture("section", -0.5, 0); XCTAssertEqual(pose.section, 0.5, accuracy: 1e-6)
        XCTAssertEqual(pose.sectionZ(lo: SIMD3(0, 0, 0), hi: SIMD3(0, 0, 6)), 3, accuracy: 1e-5)
        pose.applyGesture("rotate", 0.3, 5); XCTAssertEqual(pose.pitch, 1.4, accuracy: 1e-6)  // tilt is limited
    }
}

private extension SIMD4 where Scalar == Float { var xyz3: SIMD3<Float> { SIMD3(x, y, z) } }
