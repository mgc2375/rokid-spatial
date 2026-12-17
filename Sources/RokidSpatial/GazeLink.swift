// The local link to Claude-Skydive's webcam end, on this same Mac.
//
// Loopback UDP only, never the network. Out, at the render rate, to
// 127.0.0.1:7312: "G <seq> <u> <v> <on>" — where the head ray meets the
// remote PC's picture, 0…1 from its top-left; on is 0 when the ray misses
// it. In, on 127.0.0.1:7313: "A <u> <v> <state>" — where Skydive is about to
// put the PC's pointer (head aim plus hand nudge), so the glasses can draw it
// at once instead of waiting for the remote-desktop video to show the real
// cursor. State: 0 hover, 1 held (pinching / dragging), 2 laser, 3 hand only.

import Foundation
import Darwin
import simd

final class GazeLink: @unchecked Sendable {
    static let gazePort: UInt16 = 7312
    static let aimPort: UInt16 = 7313

    struct Aim {
        var uv: SIMD2<Float>
        var state: Int
        var at: CFAbsoluteTime
    }

    private let sendSocket: Int32
    private var receiveSocket: Int32 = -1
    private var source: DispatchSourceRead?
    private var gazeAddress = sockaddr_in()
    private var seq: Int64 = 0
    private let lock = NSLock()
    private var latestAim: Aim?

    init() {
        sendSocket = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP)
        if sendSocket >= 0 {
            // Never let the render thread block on a send.
            let flags = fcntl(sendSocket, F_GETFL)
            _ = fcntl(sendSocket, F_SETFL, flags | O_NONBLOCK)
        }
        gazeAddress = Self.loopback(port: Self.gazePort)
        startReceiving()
    }

    deinit {
        source?.cancel()
        if sendSocket >= 0 { close(sendSocket) }
    }

    private static func loopback(port: UInt16) -> sockaddr_in {
        var address = sockaddr_in()
        address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        address.sin_family = sa_family_t(AF_INET)
        address.sin_port = port.bigEndian
        address.sin_addr.s_addr = inet_addr("127.0.0.1")
        return address
    }

    /// The last gaze point that was on the screen; render thread only.
    private(set) var lastGaze: SIMD2<Float>?

    /// Called from the render thread once a frame.
    func sendGaze(_ uv: SIMD2<Float>?) {
        if let uv, (0...1).contains(uv.x), (0...1).contains(uv.y) { lastGaze = uv } else { lastGaze = nil }
        guard sendSocket >= 0 else { return }
        seq += 1
        let on = uv.map { (0...1).contains($0.x) && (0...1).contains($0.y) } ?? false
        let u = uv.map { min(max($0.x, 0), 1) } ?? 0
        let v = uv.map { min(max($0.y, 0), 1) } ?? 0
        let text = String(format: "G %lld %.5f %.5f %d", seq, u, v, on ? 1 : 0)
        var address = gazeAddress
        text.withCString { pointer in
            withUnsafePointer(to: &address) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                    _ = sendto(sendSocket, pointer, strlen(pointer), 0, $0,
                               socklen_t(MemoryLayout<sockaddr_in>.size))
                }
            }
        }
    }

    /// The newest aim from Skydive, if it is fresh.
    func aim(maxAge: CFAbsoluteTime = 0.25) -> Aim? {
        lock.lock(); defer { lock.unlock() }
        guard let latestAim, CFAbsoluteTimeGetCurrent() - latestAim.at <= maxAge else { return nil }
        return latestAim
    }

    private func startReceiving() {
        let fd = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP)
        guard fd >= 0 else { return }
        var reuse: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, socklen_t(MemoryLayout<Int32>.size))
        var address = Self.loopback(port: Self.aimPort)
        let bound = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard bound == 0 else {
            AppLog.append("gaze: could not listen for the aim on 127.0.0.1:\(Self.aimPort) (errno \(errno))")
            close(fd)
            return
        }
        receiveSocket = fd
        let source = DispatchSource.makeReadSource(
            fileDescriptor: fd, queue: DispatchQueue(label: "gaze-aim", qos: .userInteractive))
        source.setEventHandler { [weak self] in self?.readAim() }
        source.setCancelHandler { close(fd) }
        source.resume()
        self.source = source
    }

    private func readAim() {
        var buffer = [UInt8](repeating: 0, count: 128)
        while true {
            let count = recv(receiveSocket, &buffer, buffer.count - 1, MSG_DONTWAIT)
            guard count > 0 else { return }
            guard let text = String(bytes: buffer[0..<count], encoding: .ascii) else { continue }
            let parts = text.split(separator: " ")
            guard parts.count == 4, parts[0] == "A",
                  let u = Float(parts[1]), let v = Float(parts[2]), let state = Int(parts[3]),
                  u.isFinite, v.isFinite else { continue }
            lock.lock()
            latestAim = Aim(uv: SIMD2(min(max(u, 0), 1), min(max(v, 0), 1)),
                            state: state, at: CFAbsoluteTimeGetCurrent())
            lock.unlock()
        }
    }
}
