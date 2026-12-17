// Captures the desktop display with ScreenCaptureKit.
//
// Our own overlay window is excluded from the capture. Without that the
// glasses would show the desktop containing the glasses' own output, which
// recurses until the frame is mush.

import Foundation
import ScreenCaptureKit
import CoreVideo
import CoreMedia

final class ScreenCapture: NSObject, SCStreamOutput, SCStreamDelegate {
    /// Called on a background queue for every captured frame.
    var onFrame: ((CVPixelBuffer) -> Void)?
    /// Called on the main queue if the stream dies unexpectedly.
    var onStop: ((Error) -> Void)?
    /// Called on the capture queue for every sample, idle ones included —
    /// proof the stream is alive when the captured content is simply still.
    /// A remote PC's window can sit unchanged for minutes.
    var onHeartbeat: (() -> Void)?

    private var stream: SCStream?
    private let queue = DispatchQueue(label: "com.rokidspatial.capture", qos: .userInteractive)

    /// What `start` was given, kept so the filter can be rebuilt in place on a
    /// live stream. A captured virtual display's stream freezes when a
    /// fullscreen-video Space engages; re-pushing an identically built filter
    /// wakes it without the visible gap a stop/start leaves. See
    /// `refreshContentFilter()`.
    private var startedConfig: SCStreamConfiguration?
    private var startedDisplayID: CGDirectDisplayID?
    private var startedExcludingWindowNumber: Int?
    private var startedShowsCursor = true
    private var startedMaxWidth = 3008

    private(set) var pixelWidth = 0
    private(set) var pixelHeight = 0

    /// The desktop's width in *points*, not pixels.
    ///
    /// This is what governs perceived sharpness. Text is laid out in points, so
    /// legibility depends on how many panel pixels each point gets — comparing
    /// against the Retina pixel count instead would demand a virtual screen
    /// wider than the panel itself, which is not a target that exists.
    private(set) var pointWidth = 0

    enum CaptureError: Error, CustomStringConvertible {
        case displayNotShareable
        case windowNotFound(String)

        var description: String {
            switch self {
            case .displayNotShareable:
                return "ScreenCaptureKit does not list the desktop display as shareable. "
                    + "Grant Screen Recording permission in System Settings → Privacy & Security."
            case .windowNotFound(let app):
                return "No \(app) window to show. Open your remote session in \(app) first, then press Start."
            }
        }
    }

    /// The remote-desktop window being captured, when capturing one.
    private(set) var windowID: CGWindowID?
    /// That window's frame in global points (top-left origin), as last seen.
    private(set) var windowFrame = CGRect.zero
    private var startedAppName: String?

    /// The biggest normal window of the app whose name contains `appName`.
    static func findWindow(appName: String) async throws -> SCWindow? {
        let content = try await SCShareableContent.excludingDesktopWindows(
            true, onScreenWindowsOnly: false)
        let needle = appName.lowercased()
        return content.windows
            .filter {
                $0.windowLayer == 0
                && $0.frame.width >= 320 && $0.frame.height >= 200
                && ($0.owningApplication?.applicationName.lowercased().contains(needle) ?? false)
            }
            .max { $0.frame.width * $0.frame.height < $1.frame.width * $1.frame.height }
    }

    /// Capture one app's window on its own — the remote PC, nothing else of
    /// the Mac. A desktop-independent window filter keeps delivering the
    /// window's content even while it sits under the overlay.
    func startWindow(appName: String, frameRate: Int, maxWidth: Int = 3008) async throws {
        guard let window = try await Self.findWindow(appName: appName) else {
            throw CaptureError.windowNotFound(appName)
        }
        let filter = SCContentFilter(desktopIndependentWindow: window)
        let scale = CGFloat(filter.pointPixelScale)
        var width = Int(window.frame.width * scale)
        var height = Int(window.frame.height * scale)
        if width > maxWidth {
            height = Int(Double(height) * Double(maxWidth) / Double(width))
            width = maxWidth
        }
        pixelWidth = width
        pixelHeight = height
        pointWidth = Int(window.frame.width)
        AppLog.append("capture: window '\(window.title ?? "")' of \(window.owningApplication?.applicationName ?? appName), "
            + "\(Int(window.frame.width))×\(Int(window.frame.height)) pt → \(width)×\(height) px @ \(frameRate) Hz")

        let config = SCStreamConfiguration()
        config.width = width
        config.height = height
        config.pixelFormat = kCVPixelFormatType_32BGRA
        config.minimumFrameInterval = CMTime(value: 1, timescale: CMTimeScale(frameRate))
        config.queueDepth = 4
        config.showsCursor = false
        config.colorSpaceName = CGColorSpace.sRGB
        config.ignoreShadowsSingleWindow = true

        let stream = SCStream(filter: filter, configuration: config, delegate: self)
        try stream.addStreamOutput(self, type: .screen, sampleHandlerQueue: queue)
        try await stream.startCapture()
        self.stream = stream
        startedConfig = config
        startedDisplayID = nil
        startedAppName = appName
        windowID = window.windowID
        windowFrame = window.frame
    }

    /// True if the captured window moved, resized or went away since the
    /// stream started — the caller restarts the capture to follow it.
    func windowChanged() async -> Bool {
        guard let startedAppName, let windowID else { return false }
        guard let window = try? await Self.findWindow(appName: startedAppName) else { return true }
        return window.windowID != windowID
            || abs(window.frame.width - windowFrame.width) > 1
            || abs(window.frame.height - windowFrame.height) > 1
    }

    /// `excludingWindowNumber` narrows the self-exclusion to a single window.
    /// Glasses-only mode needs this: it captures the same display the overlay
    /// covers, and excluding the whole app would also hide the settings window
    /// from the one place the user can still see it.
    func start(displayID: CGDirectDisplayID, frameRate: Int,
               excludingWindowNumber: Int? = nil,
               showsCursor: Bool = true,
               maxWidth: Int = 3008) async throws {
        let filter = try await makeContentFilter(
            displayID: displayID, excludingWindowNumber: excludingWindowNumber
        )

        // Capture at the display's true pixel size so text stays crisp once
        // it is projected, but cap it — beyond this we are paying for detail
        // the 50° field of view cannot resolve anyway. The hiDPI virtual
        // desktop raises the cap: its 2× backing exists precisely to be
        // captured whole and minified by the renderer.
        let mode = CGDisplayCopyDisplayMode(displayID)
        let nativeWidth = mode?.pixelWidth ?? Int(CGDisplayPixelsWide(displayID))
        let nativeHeight = mode?.pixelHeight ?? Int(CGDisplayPixelsHigh(displayID))
        let scale = nativeWidth > maxWidth ? Double(maxWidth) / Double(nativeWidth) : 1
        pixelWidth = Int(Double(nativeWidth) * scale)
        pixelHeight = Int(Double(nativeHeight) * scale)
        pointWidth = Int(CGDisplayPixelsWide(displayID))
        AppLog.append("capture: \(pixelWidth)×\(pixelHeight) px"
            + (scale < 1 ? " (capped from \(nativeWidth)×\(nativeHeight))" : "")
            + " @ \(frameRate) Hz from display \(displayID)")

        let config = SCStreamConfiguration()
        config.width = pixelWidth
        config.height = pixelHeight
        config.pixelFormat = kCVPixelFormatType_32BGRA
        config.minimumFrameInterval = CMTime(value: 1, timescale: CMTimeScale(frameRate))
        config.queueDepth = 4
        config.showsCursor = showsCursor
        config.colorSpaceName = CGColorSpace.sRGB

        let stream = SCStream(filter: filter, configuration: config, delegate: self)
        try stream.addStreamOutput(self, type: .screen, sampleHandlerQueue: queue)
        try await stream.startCapture()
        self.stream = stream

        startedConfig = config
        startedAppName = nil
        windowID = nil
        startedDisplayID = displayID
        startedExcludingWindowNumber = excludingWindowNumber
        startedShowsCursor = showsCursor
        startedMaxWidth = maxWidth
    }

    /// Build the content filter `start` uses. Factored out so
    /// `refreshContentFilter()` produces a filter identical by construction,
    /// not merely by resemblance.
    private func makeContentFilter(displayID: CGDirectDisplayID,
                                   excludingWindowNumber: Int?) async throws -> SCContentFilter {
        var content = try await SCShareableContent.excludingDesktopWindows(
            false, onScreenWindowsOnly: true
        )

        // The narrow exclusion needs the overlay window in the shareable
        // list, and a window created moments ago may not be enumerated yet.
        // Falling back silently used to exclude the whole app instead — which
        // also erased the settings window from the capture, the one place a
        // glasses-only user can see it ("Settings won't open", seen live).
        // Give enumeration a moment to catch up before accepting that.
        if let number = excludingWindowNumber {
            for _ in 0..<3 where !content.windows.contains(
                where: { $0.windowID == CGWindowID(number) }) {
                try await Task.sleep(nanoseconds: 700_000_000)
                content = try await SCShareableContent.excludingDesktopWindows(
                    false, onScreenWindowsOnly: true
                )
            }
        }

        guard let display = content.displays.first(where: { $0.displayID == displayID }) else {
            throw CaptureError.displayNotShareable
        }

        // Exclude ourselves so the overlay never feeds back into the capture.
        let ourPID = ProcessInfo.processInfo.processIdentifier
        let ourApp = content.applications.first { $0.processID == ourPID }

        if let number = excludingWindowNumber,
           let overlay = content.windows.first(where: { $0.windowID == CGWindowID(number) }) {
            return SCContentFilter(display: display, excludingWindows: [overlay])
        }
        if excludingWindowNumber != nil {
            AppLog.append("capture: overlay window never enumerated — "
                + "excluding the whole app (settings will be invisible)")
        }
        return SCContentFilter(
            display: display,
            excludingApplications: ourApp.map { [$0] } ?? [],
            exceptingWindows: []
        )
    }

    /// Re-push a freshly built filter and the stored configuration onto the
    /// *live* stream.
    ///
    /// This is the vendor's recovery for the fullscreen-video freeze: when a
    /// fullscreen Space engages over a captured virtual display, the window
    /// server keeps handing us the last frame forever. Updating the filter in
    /// place re-seats the stream against current content without the black gap
    /// — and the dropped frame clock — of a stop/start bounce.
    func refreshContentFilter() async {
        guard let stream, let displayID = startedDisplayID else { return }
        do {
            let filter = try await makeContentFilter(
                displayID: displayID,
                excludingWindowNumber: startedExcludingWindowNumber
            )
            try await stream.updateContentFilter(filter)
            if let config = startedConfig {
                try await stream.updateConfiguration(config)
            }
            AppLog.append("capture: content filter refreshed")
        } catch {
            AppLog.append("capture: filter refresh failed: \(error)")
        }
    }

    func stop() async {
        guard let stream else { return }
        try? await stream.stopCapture()
        self.stream = nil
    }

    // MARK: SCStreamOutput

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer,
                of type: SCStreamOutputType) {
        guard type == .screen, sampleBuffer.isValid else { return }
        onHeartbeat?()

        // A frame arrives even when nothing changed on screen; those carry a
        // status other than .complete and no usable surface.
        guard let attachments = CMSampleBufferGetSampleAttachmentsArray(
                sampleBuffer, createIfNecessary: false) as? [[SCStreamFrameInfo: Any]],
              let raw = attachments.first?[.status] as? Int,
              SCFrameStatus(rawValue: raw) == .complete,
              let pixelBuffer = sampleBuffer.imageBuffer
        else { return }

        onFrame?(pixelBuffer)
    }

    // MARK: SCStreamDelegate

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        DispatchQueue.main.async { [weak self] in
            self?.onStop?(error)
        }
    }

    // macOS 15.2 and later only. Whether these even fire on the
    // fullscreen-video freeze is itself the question — the logging answers it.
    @available(macOS 15.2, *)
    func streamDidBecomeActive(_ stream: SCStream) {
        AppLog.append("capture: stream became active")
    }

    @available(macOS 15.2, *)
    func streamDidBecomeInactive(_ stream: SCStream) {
        AppLog.append("capture: stream became inactive")
        Task { [weak self] in await self?.refreshContentFilter() }
    }
}
