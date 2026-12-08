import AVFoundation
import Combine
import ImageIO
import ReplayKit
import UIKit

@MainActor
final class DemoRecorder: NSObject, ObservableObject, RPScreenRecorderDelegate {
    enum Phase { case idle, starting, recording, finishing }

    @Published private(set) var phase: Phase = .idle
    @Published private(set) var lastMovieURL: URL?
    @Published var errorMessage: String?

    private let recorder = RPScreenRecorder.shared()
    private let directory = URL.documentsDirectory.appending(path: "Demo Clips", directoryHint: .isDirectory)
    private var movie: DemoMovieWriter?
    private var stopRequested = false
    private var interruption: String?
    private var backgroundTask = UIBackgroundTaskIdentifier.invalid
    private var backgroundObserver: AnyCancellable?

    override init() {
        super.init()
        let files = (try? FileManager.default.contentsOfDirectory(at: directory,
            includingPropertiesForKeys: [.isRegularFileKey], options: .skipsHiddenFiles)) ?? []
        lastMovieURL = files.filter { $0.pathExtension == "mp4" && $0.lastPathComponent.hasPrefix("Afterfield-") }
            .max { $0.lastPathComponent < $1.lastPathComponent }
        backgroundObserver = NotificationCenter.default.publisher(for: UIApplication.didEnterBackgroundNotification)
            .sink { [weak self] _ in
                Task { @MainActor in self?.stop() }
            }
    }

    func start() {
        guard phase == .idle else { return }
        errorMessage = nil
        guard recorder.isAvailable, !recorder.isRecording else {
            errorMessage = "Screen recording is unavailable. Stop any other recording or screen mirroring, then try again."
            return
        }

        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        } catch {
            errorMessage = "Couldn’t create the recordings folder. \(error.localizedDescription)"
            return
        }
        let date = Date().ISO8601Format().replacingOccurrences(of: ":", with: "-")
        let name = "Afterfield-\(date)-\(UUID().uuidString.prefix(8)).mp4"
        let session = DemoMovieWriter(destination: directory.appending(path: name))
        movie = session
        stopRequested = false
        interruption = nil
        phase = .starting
        recorder.delegate = self
        recorder.isMicrophoneEnabled = false
        recorder.isCameraEnabled = false

        recorder.startCapture(handler: { [weak self] sample, type, error in
            if let error {
                Task { @MainActor in self?.interrupt(session, reason: error.localizedDescription) }
            } else if type == .video, let failure = session.append(sample) {
                Task { @MainActor in self?.interrupt(session, reason: failure.localizedDescription) }
            }
        }, completionHandler: { [weak self] error in
            Task { @MainActor in
                guard let self, self.movie === session, self.phase == .starting else { return }
                if let error {
                    session.cancel()
                    self.complete(session, result: .failure(error))
                } else {
                    self.phase = .recording
                    if self.stopRequested { self.stop() }
                }
            }
        })
    }

    private func interrupt(_ session: DemoMovieWriter, reason: String) {
        guard movie === session, phase == .starting || phase == .recording else { return }
        interruption = reason
        stop()
    }

    nonisolated func screenRecorder(_ screenRecorder: RPScreenRecorder,
                                    didStopRecordingWith previewViewController: RPPreviewViewController?,
                                    error: Error?) {
        let reason = error?.localizedDescription ?? "The system stopped screen recording."
        Task { @MainActor in
            guard self.phase == .recording, !self.recorder.isRecording else { return }
            self.interruption = reason
            self.finishCapture(alreadyStopped: true)
        }
    }

    func stop() {
        if phase == .starting {
            // The system consent sheet may still be on screen. Stop as soon as consent resolves.
            stopRequested = true
            return
        }
        finishCapture(alreadyStopped: false)
    }

    private func finishCapture(alreadyStopped: Bool) {
        guard phase == .recording, let session = movie else { return }
        phase = .finishing
        backgroundTask = UIApplication.shared.beginBackgroundTask(withName: "Finish demo movie") { [weak self] in
            Task { @MainActor in self?.endBackgroundTask() }
        }
        // Close the file immediately, even if ReplayKit is busy stopping after a lock or interruption.
        let group = DispatchGroup()
        var result: Result<URL, Error>?
        group.enter()
        session.finish { final in
            DispatchQueue.main.async { result = final; group.leave() }
        }
        if !alreadyStopped {
            group.enter()
            recorder.stopCapture { [weak self] error in
                Task { @MainActor in
                    if let error, self?.movie === session, self?.interruption == nil {
                        self?.interruption = error.localizedDescription
                    }
                    group.leave()
                }
            }
        }
        group.notify(queue: .main) { [weak self] in
            if let result { self?.complete(session, result: result) }
        }
    }

    private func complete(_ session: DemoMovieWriter, result: Result<URL, Error>) {
        guard movie === session else { return }
        switch result {
        case .success(let url):
            lastMovieURL = url
            if let interruption { errorMessage = "Recording was interrupted. Your clip was saved. \(interruption)" }
        case .failure(let error):
            let nsError = error as NSError
            if nsError.domain == RPRecordingErrorDomain && nsError.code == RPRecordingErrorCode.userDeclined.rawValue {
                errorMessage = "Screen recording was canceled."
            } else {
                errorMessage = "Couldn’t save this recording. \(interruption ?? error.localizedDescription)"
            }
        }
        endBackgroundTask()
        recorder.delegate = nil
        movie = nil
        phase = .idle
    }

    private func endBackgroundTask() {
        let task = backgroundTask
        backgroundTask = .invalid
        if task != .invalid { UIApplication.shared.endBackgroundTask(task) }
    }
}

/// The ReplayKit sample is borrowed for the duration of the callback. Append synchronously on
/// one writer queue and drop backpressured frames instead of retaining screen-sized buffers.
private final class DemoMovieWriter: @unchecked Sendable {
    private let destination: URL
    private let temporary: URL
    private let queue = DispatchQueue(label: "Afterfield.demo.movie", qos: .userInitiated)
    private var writer: AVAssetWriter?
    private var input: AVAssetWriterInput?
    private var lastTime: CMTime?
    private var lastArrival = 0.0
    private var closing = false
    private var failure: Error?

    init(destination: URL) {
        self.destination = destination
        temporary = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString + ".mp4")
    }

    func append(_ sample: CMSampleBuffer) -> Error? {
        queue.sync {
            let time = CMSampleBufferGetPresentationTimeStamp(sample)
            guard !closing, failure == nil, time.isNumeric, CMSampleBufferDataIsReady(sample),
                  let image = CMSampleBufferGetImageBuffer(sample) else { return nil }
            // ReplayKit timestamps can jitter around the nominal frame boundary.
            if let lastTime, CMTimeGetSeconds(time - lastTime) < 1.0 / 30.0 - 0.001 { return nil }
            do {
                if writer == nil { try prepare(sample, image: image, time: time) }
                guard let input, let writer else { throw ClipError.encoder }
                guard writer.status == .writing else { throw writer.error ?? ClipError.encoder }
                if input.isReadyForMoreMediaData {
                    guard input.append(sample) else { throw writer.error ?? ClipError.encoder }
                    lastTime = time
                    lastArrival = ProcessInfo.processInfo.systemUptime
                }
                return nil
            } catch {
                failure = error
                return error
            }
        }
    }

    private func prepare(_ sample: CMSampleBuffer, image: CVPixelBuffer, time: CMTime) throws {
        let w = CVPixelBufferGetWidth(image), h = CVPixelBufferGetHeight(image)
        guard w > 0, h > 0 else { throw ClipError.encoder }
        let ratio = min(1, 1920.0 / Double(max(w, h)), 1080.0 / Double(min(w, h)))
        let width = max(2, Int(Double(w) * ratio / 2) * 2)
        let height = max(2, Int(Double(h) * ratio / 2) * 2)
        let settings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: width, AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: [
                AVVideoAverageBitRateKey: min(12_000_000, max(2_000_000, width * height * 6)),
                AVVideoExpectedSourceFrameRateKey: 30,
                AVVideoMaxKeyFrameIntervalDurationKey: 2,
                AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel
            ]
        ]
        let writer = try AVAssetWriter(outputURL: temporary, fileType: .mp4)
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings,
                                      sourceFormatHint: CMSampleBufferGetFormatDescription(sample))
        input.expectsMediaDataInRealTime = true
        if let orientation = CMGetAttachment(sample, key: RPVideoSampleOrientationKey as CFString,
                                              attachmentModeOut: nil) as? NSNumber {
            let exif = CGImagePropertyOrientation(rawValue: orientation.uint32Value) ?? .up
            let w = CGFloat(width), h = CGFloat(height)
            switch exif {
            case .right: input.transform = CGAffineTransform(a: 0, b: 1, c: -1, d: 0, tx: h, ty: 0)
            case .left: input.transform = CGAffineTransform(a: 0, b: -1, c: 1, d: 0, tx: 0, ty: w)
            case .down: input.transform = CGAffineTransform(a: -1, b: 0, c: 0, d: -1, tx: w, ty: h)
            case .upMirrored: input.transform = CGAffineTransform(a: -1, b: 0, c: 0, d: 1, tx: w, ty: 0)
            case .downMirrored: input.transform = CGAffineTransform(a: 1, b: 0, c: 0, d: -1, tx: 0, ty: h)
            case .leftMirrored: input.transform = CGAffineTransform(a: 0, b: 1, c: 1, d: 0, tx: 0, ty: 0)
            case .rightMirrored: input.transform = CGAffineTransform(a: 0, b: -1, c: -1, d: 0, tx: h, ty: w)
            default: break
            }
        }
        guard writer.canAdd(input) else { throw ClipError.encoder }
        writer.shouldOptimizeForNetworkUse = true
        writer.add(input)
        guard writer.startWriting() else { throw writer.error ?? ClipError.encoder }
        writer.startSession(atSourceTime: time)
        self.writer = writer
        self.input = input
    }

    func finish(_ complete: @escaping (Result<URL, Error>) -> Void) {
        queue.async { [self] in
            closing = true
            guard let writer, writer.status == .writing, let lastTime else {
                cancelLocked()
                complete(.failure(failure ?? writer?.error ?? ClipError.noFrames))
                return
            }
            let duration = max(1.0 / 30.0, ProcessInfo.processInfo.systemUptime - lastArrival)
            writer.endSession(atSourceTime: lastTime + CMTime(seconds: duration, preferredTimescale: 600))
            input?.markAsFinished()
            writer.finishWriting { [self] in
                do {
                    guard writer.status == .completed else { throw writer.error ?? ClipError.encoder }
                    try FileManager.default.moveItem(at: temporary, to: destination)
                    complete(.success(destination))
                } catch {
                    try? FileManager.default.removeItem(at: temporary)
                    complete(.failure(error))
                }
            }
        }
    }

    func cancel() { queue.sync { cancelLocked() } }

    private func cancelLocked() {
        closing = true
        if writer?.status == .writing { writer?.cancelWriting() }
        try? FileManager.default.removeItem(at: temporary)
    }

    private enum ClipError: LocalizedError {
        case noFrames, encoder

        var errorDescription: String? {
            switch self {
            case .noFrames: return "No video frames were captured."
            case .encoder: return "The video encoder couldn’t write the captured frames."
            }
        }
    }
}
