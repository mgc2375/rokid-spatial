// The loopback link to Claude-Skydive's webcam end for holo mode.
//
// Skydive writes ~/.local/share/ClaudeSkydive/holo-local.json (port and a
// per-run secret, readable only by this user). We connect to 127.0.0.1 on
// that port, send the secret first, then exchange newline-delimited JSON:
// the Revit model streams in (holo-begin / holo-mesh / holo-meta / holo-end /
// holo-del / holo-selected / holo-error) and hand gestures (holo-g); we send
// holo on/off and picks (holo-select). Message formats: Claude-Skydive's
// docs/holo.md.

import Foundation
import Darwin

final class HoloClient: @unchecked Sendable {
    /// Called on the client's own thread for every message.
    var onMessage: (([String: Any]) -> Void)?
    /// Called on the client's own thread when the link comes up or drops.
    var onConnection: ((Bool) -> Void)?

    private let lock = NSLock()
    private var fd: Int32 = -1
    private var running = false
    private var thread: Thread?

    static var infoPath: String {
        (NSHomeDirectory() as NSString).appendingPathComponent(".local/share/ClaudeSkydive/holo-local.json")
    }

    var isConnected: Bool { lock.lock(); defer { lock.unlock() }; return fd >= 0 }

    func start() {
        lock.lock()
        guard !running else { lock.unlock(); return }
        running = true
        lock.unlock()
        let thread = Thread { [weak self] in self?.loop() }
        thread.name = "holo-link"
        thread.qualityOfService = .userInitiated
        self.thread = thread
        thread.start()
    }

    func stop() {
        lock.lock()
        running = false
        let s = fd
        fd = -1
        lock.unlock()
        if s >= 0 { Darwin.shutdown(s, SHUT_RDWR); close(s) }
    }

    /// Send one message; dropped quietly when not connected.
    func send(_ message: [String: Any]) {
        guard var data = try? JSONSerialization.data(withJSONObject: message) else { return }
        data.append(0x0A)
        lock.lock()
        let s = fd
        lock.unlock()
        guard s >= 0 else { return }
        data.withUnsafeBytes { raw in
            var offset = 0
            while offset < raw.count {
                let n = Darwin.send(s, raw.baseAddress! + offset, raw.count - offset, 0)
                if n <= 0 { break }
                offset += n
            }
        }
    }

    private var shouldRun: Bool { lock.lock(); defer { lock.unlock() }; return running }

    private func loop() {
        while shouldRun {
            guard let (port, secret) = readInfo(), let s = connect(port: port) else {
                Thread.sleep(forTimeInterval: 2)
                continue
            }
            lock.lock(); fd = s; lock.unlock()
            send(["t": "auth", "secret": secret])
            onConnection?(true)
            AppLog.append("holo: connected to Claude-Skydive on 127.0.0.1:\(port)")
            readLines(s)
            lock.lock(); if fd == s { fd = -1 }; lock.unlock()
            close(s)
            onConnection?(false)
            if shouldRun { Thread.sleep(forTimeInterval: 1) }
        }
    }

    private func readInfo() -> (UInt16, String)? {
        guard let data = FileManager.default.contents(atPath: Self.infoPath),
              let info = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let port = info["port"] as? Int, port > 0, port < 65536,
              let secret = info["secret"] as? String else { return nil }
        return (UInt16(port), secret)
    }

    private func connect(port: UInt16) -> Int32? {
        let s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP)
        guard s >= 0 else { return nil }
        var address = sockaddr_in()
        address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        address.sin_family = sa_family_t(AF_INET)
        address.sin_port = port.bigEndian
        address.sin_addr.s_addr = inet_addr("127.0.0.1")
        let ok = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.connect(s, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard ok == 0 else { close(s); return nil }
        var one: Int32 = 1
        setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, socklen_t(MemoryLayout<Int32>.size))
        setsockopt(s, SOL_SOCKET, SO_NOSIGPIPE, &one, socklen_t(MemoryLayout<Int32>.size))
        return s
    }

    private func readLines(_ s: Int32) {
        var pending = Data()
        var buffer = [UInt8](repeating: 0, count: 256 * 1024)
        while shouldRun {
            let n = recv(s, &buffer, buffer.count, 0)
            if n <= 0 { return }
            pending.append(buffer, count: n)
            while let newline = pending.firstIndex(of: 0x0A) {
                let line = pending[pending.startIndex..<newline]
                pending.removeSubrange(pending.startIndex...newline)
                if line.isEmpty { continue }
                if let object = try? JSONSerialization.jsonObject(with: line) as? [String: Any] {
                    onMessage?(object)
                }
            }
            if pending.count > 1 << 20 { pending.removeAll() } // no line is that long
        }
    }
}
