import XCTest
import simd
@testable import RokidKit

final class GazeHitTests: XCTestCase {
    /// The gaze hit is the inverse of surfacePoint: looking at a point of
    /// the screen gives back that point's texture coordinates.
    private func roundTrip(curved: Bool, anchorYaw: Float) {
        let screen = VirtualScreen()
        screen.curved = curved
        screen.distance = 2.5
        screen.diagonal = 2.6
        screen.verticalOffset = 0.1
        screen.mode = .anchored
        let anchor = simd_quatf(angle: anchorYaw, axis: SIMD3(0, 1, 0))
        screen.recenter(head: anchor)
        let aspect: Float = 16 / 9
        for (u, v) in [(0.5, 0.5), (0.1, 0.2), (0.9, 0.85), (0.02, 0.98)] as [(Float, Float)] {
            let local = screen.surfacePoint(u: u, v: v, aspect: aspect)
            let world = anchor.act(simd_normalize(local))
            // A head orientation whose -Z points at that spot.
            let head = simd_quatf(from: SIMD3(0, 0, -1), to: world)
            guard let hit = screen.gazeHit(head: head, aspect: aspect) else {
                return XCTFail("no hit for \(u), \(v) (curved \(curved))")
            }
            XCTAssertEqual(hit.x, u, accuracy: 1e-3, "u (curved \(curved))")
            XCTAssertEqual(hit.y, v, accuracy: 1e-3, "v (curved \(curved))")
        }
    }

    func testFlatScreen() { roundTrip(curved: false, anchorYaw: 0) }
    func testCurvedScreen() { roundTrip(curved: true, anchorYaw: 0) }
    func testScreenPinnedToTheSide() { roundTrip(curved: true, anchorYaw: 0.6); roundTrip(curved: false, anchorYaw: -0.4) }

    func testLookingAwayMissesTheScreen() {
        let screen = VirtualScreen()
        screen.recenter(head: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1))
        let behind = simd_quatf(angle: .pi, axis: SIMD3(0, 1, 0))
        XCTAssertNil(screen.gazeHit(head: behind, aspect: 16 / 9))
        screen.curved = true
        XCTAssertNil(screen.gazeHit(head: behind, aspect: 16 / 9))
    }
}
