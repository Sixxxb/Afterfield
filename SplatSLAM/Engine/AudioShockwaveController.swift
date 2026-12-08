import Accelerate
import Foundation

/// Peak above an adaptive background level. Output is the displacement amplitude in metres.
struct ShockwaveOnsetDetector {
    private var noiseFloor: Float = 0.012
    private var lastTrigger = -Double.infinity

    mutating func amplitude(channel: UnsafePointer<Float>, frames: Int, stride: Int, at time: Double) -> Float? {
        guard frames > 0, stride > 0 else { return nil }
        var rms: Float = 0
        vDSP_rmsqv(channel, vDSP_Stride(stride), &rms, vDSP_Length(frames))
        return amplitude(rms: rms, at: time)
    }

    mutating func amplitude(rms: Float, at time: Double) -> Float? {
        guard time.isFinite, rms.isFinite, rms >= 0 else { return nil }
        noiseFloor = 0.92 * noiseFloor + 0.08 * rms
        guard rms > max(noiseFloor * 3.5, 0.04), time - lastTrigger > 0.18 else { return nil }
        lastTrigger = time
        return min(0.16, max(0.04, (rms - noiseFloor) * 0.6))
    }
}

#if os(iOS)
import AVFAudio
import QuartzCore
import UIKit

/// start/stop are main-thread actions. Session activation and engine setup run off the UI thread.
/// A nil status means the microphone is listening. A message leaves the manual wave available.
final class AudioShockwaveController {
    private let audioQueue = DispatchQueue(label: "Afterfield.shockwave.audio")
    private let input = MicrophoneInput()
    private var request: MicrophoneRequest?
    private var observers: [NSObjectProtocol] = []
    private var pulse: ((Float) -> Void)?
    private var status: ((String?) -> Void)?

    func start(onPulse: @escaping (Float) -> Void, onStatus: @escaping (String?) -> Void) {
        dispatchPrecondition(condition: .onQueue(.main))
        stop()
        let token = MicrophoneRequest()
        request = token
        pulse = onPulse
        status = onStatus

        let notifications = NotificationCenter.default
        observers.append(notifications.addObserver(forName: AVAudioSession.interruptionNotification,
                                                     object: nil, queue: .main) { [weak self] note in
            guard let self, self.request === token,
                  let raw = note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt,
                  let type = AVAudioSession.InterruptionType(rawValue: raw), type == .began else { return }
            self.suspend("Microphone interrupted. Tap to send a wave.")
        })
        observers.append(notifications.addObserver(forName: UIApplication.didEnterBackgroundNotification,
                                                     object: nil, queue: .main) { [weak self] _ in
            guard let self, self.request === token else { return }
            self.suspend("Microphone paused. Tap to send a wave.")
        })
        observers.append(notifications.addObserver(forName: AVAudioSession.mediaServicesWereResetNotification,
                                                     object: nil, queue: .main) { [weak self] _ in
            guard let self, self.request === token else { return }
            self.suspend("Audio input reset. Tap to send a wave.")
        })

        switch AVAudioApplication.shared.recordPermission {
        case .granted:
            begin(token)
        case .undetermined:
            onStatus("Allow microphone access to clap, or tap to send a wave.")
            AVAudioApplication.requestRecordPermission { [weak self] granted in
                DispatchQueue.main.async {
                    guard let self, self.request === token else { return }
                    if granted { self.begin(token) }
                    else { self.suspend("Microphone access is off. Tap to send a wave.") }
                }
            }
        default:
            suspend("Microphone access is off. Tap to send a wave.")
        }
    }

    func stop() {
        dispatchPrecondition(condition: .onQueue(.main))
        guard let request else { return }
        request.cancel()
        self.request = nil
        observers.forEach(NotificationCenter.default.removeObserver)
        observers.removeAll()
        pulse = nil
        status = nil
        audioQueue.async { [input] in input.stop() }
    }

    private func suspend(_ message: String) {
        let notify = status
        stop()
        notify?(message)
    }

    private func begin(_ token: MicrophoneRequest) {
        guard UIApplication.shared.applicationState != .background else {
            suspend("Microphone paused. Tap to send a wave.")
            return
        }
        status?("Starting microphone…")
        audioQueue.async { [weak self, input] in
            guard !token.isCancelled else { return }
            do {
                try input.start(request: token, onPulse: { [weak self] value in
                    DispatchQueue.main.async {
                        guard let self, self.request === token else { return }
                        self.pulse?(value)
                    }
                }, onInterruption: { [weak self] in
                    guard let self, self.request === token else { return }
                    self.suspend("Audio input changed. Tap to send a wave.")
                })
                guard !token.isCancelled else {
                    input.stop()
                    return
                }
                DispatchQueue.main.async {
                    guard let self, self.request === token else { return }
                    self.status?(nil)
                }
            } catch {
                input.stop()
                DispatchQueue.main.async {
                    guard let self, self.request === token else { return }
                    self.suspend("Microphone unavailable. Tap to send a wave.")
                }
            }
        }
    }

    deinit {
        request?.cancel()
        observers.forEach(NotificationCenter.default.removeObserver)
        audioQueue.async { [input] in input.stop() }
    }
}

/// Permission completion and queued hardware setup can both outlive the selected mode.
private final class MicrophoneRequest {
    private let lock = NSLock()
    private var cancelled = false

    var isCancelled: Bool {
        lock.lock()
        defer { lock.unlock() }
        return cancelled
    }

    func cancel() {
        lock.lock()
        cancelled = true
        lock.unlock()
    }
}

/// Only the serial audio queue touches the engine or changes the app's audio session.
private final class MicrophoneInput {
    private var engine: AVAudioEngine?
    private var configurationObserver: NSObjectProtocol?
    private var previousCategory: (AVAudioSession.Category, AVAudioSession.Mode, AVAudioSession.CategoryOptions)?
    private var sessionActive = false
    private let options: AVAudioSession.CategoryOptions = [.mixWithOthers, .defaultToSpeaker]

    func start(request: MicrophoneRequest, onPulse: @escaping (Float) -> Void,
               onInterruption: @escaping () -> Void) throws {
        let session = AVAudioSession.sharedInstance()
        previousCategory = (session.category, session.mode, session.categoryOptions)
        try session.setCategory(.playAndRecord, mode: .measurement, options: options)
        try session.setActive(true)
        sessionActive = true
        guard !request.isCancelled else { return }
        let engine = AVAudioEngine()
        let node = engine.inputNode
        let format = node.outputFormat(forBus: 0)
        guard session.isInputAvailable, format.sampleRate > 0, format.channelCount > 0,
              format.commonFormat == .pcmFormatFloat32 else {
            throw NSError(domain: "Afterfield.Microphone", code: 1)
        }
        var onset = ShockwaveOnsetDetector()
        node.installTap(onBus: 0, bufferSize: 1024, format: nil) { buffer, _ in
            guard buffer.frameLength > 0, let channel = buffer.floatChannelData?[0] else { return }
            if let value = onset.amplitude(channel: channel, frames: Int(buffer.frameLength),
                                           stride: buffer.stride, at: CACurrentMediaTime()) {
                onPulse(value)
            }
        }
        self.engine = engine
        engine.prepare()
        guard !request.isCancelled else { return }
        try engine.start()
        configurationObserver = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange, object: engine, queue: .main
        ) { [weak engine] _ in
            if let engine, !engine.isRunning { onInterruption() }
        }
    }

    func stop() {
        if let configurationObserver {
            NotificationCenter.default.removeObserver(configurationObserver)
            self.configurationObserver = nil
        }
        if let engine {
            engine.stop()
            engine.inputNode.removeTap(onBus: 0)
            self.engine = nil
        }
        guard let previous = previousCategory else { return }
        previousCategory = nil
        let session = AVAudioSession.sharedInstance()
        // Another capture client may have reconfigured the shared session in the meantime.
        if session.category == .playAndRecord && session.mode == .measurement && session.categoryOptions == options {
            let previouslyConfigured = previous.0 == .playAndRecord && previous.1 == .measurement && previous.2 == options
            if !previouslyConfigured {
                if sessionActive { try? session.setActive(false, options: .notifyOthersOnDeactivation) }
                try? session.setCategory(previous.0, mode: previous.1, options: previous.2)
            }
        }
        sessionActive = false
    }
}
#endif
