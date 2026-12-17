// Finds the remote PC's picture inside the remote-desktop window.
//
// The viewer window carries a title bar (unless it is full screen) and
// letterboxes the PC's screen with black bars whenever the window's shape
// differs from the PC's. Both are cut away, so the floating screen is the PC
// and nothing else — and so a gaze point on it is a point on the PC's own
// screen, with no further mapping.

import CoreVideo
import simd

enum RemoteCrop {
    /// Height of a standard macOS title bar, in points.
    static let titleBarPoints: Float = 28

    /// The PC picture as (u0, v0, u1, v1) fractions of the captured window.
    ///
    /// - topPoints: points cut from the top before looking for black bars
    ///   (title bar plus any viewer toolbar), already scaled by the caller
    ///   from points to this buffer's pixels via `pointsPerPixel`.
    static func analyze(_ buffer: CVPixelBuffer, topPoints: Float, pointsPerPixel: Float) -> SIMD4<Float>? {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard CVPixelBufferGetPixelFormatType(buffer) == kCVPixelFormatType_32BGRA,
              let base = CVPixelBufferGetBaseAddress(buffer) else { return nil }
        let width = CVPixelBufferGetWidth(buffer)
        let height = CVPixelBufferGetHeight(buffer)
        let stride = CVPixelBufferGetBytesPerRow(buffer)
        guard width > 64, height > 64 else { return nil }
        let pixels = base.assumingMemoryBound(to: UInt8.self)

        // Near-black, allowing for compression noise in the remote video.
        func dark(_ x: Int, _ y: Int) -> Bool {
            let p = pixels + y * stride + x * 4
            return max(p[0], p[1], p[2]) < 14
        }
        let samples = 48
        func rowIsBlack(_ y: Int, _ x0: Int, _ x1: Int) -> Bool {
            for i in 0..<samples where !dark(x0 + (x1 - x0 - 1) * i / (samples - 1), y) { return false }
            return true
        }
        func columnIsBlack(_ x: Int, _ y0: Int, _ y1: Int) -> Bool {
            for i in 0..<samples where !dark(x, y0 + (y1 - y0 - 1) * i / (samples - 1)) { return false }
            return true
        }

        var top = min(height / 2, Int((topPoints / max(pointsPerPixel, 0.01)).rounded()))
        var bottom = height
        var left = 0
        var right = width
        while top < bottom - 32, rowIsBlack(top, left, right) { top += 1 }
        while bottom - 1 > top + 32, rowIsBlack(bottom - 1, left, right) { bottom -= 1 }
        while left < right - 32, columnIsBlack(left, top, bottom) { left += 1 }
        while right - 1 > left + 32, columnIsBlack(right - 1, top, bottom) { right -= 1 }
        // All black (a PC screen saver, a session still connecting): keep
        // the plain window minus its bar rather than collapsing to nothing.
        if bottom - top < height / 4 || right - left < width / 4 {
            top = min(height / 2, Int((topPoints / max(pointsPerPixel, 0.01)).rounded()))
            bottom = height; left = 0; right = width
        }
        return SIMD4(Float(left) / Float(width), Float(top) / Float(height),
                     Float(right) / Float(width), Float(bottom) / Float(height))
    }
}
