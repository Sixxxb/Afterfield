import Foundation
import ARKit
import AVFoundation
import simd

struct CaptureCounts {
    var depthRequests = 0
    var depthReturned = 0
    var depthAttached = 0
    var depthTimeouts = 0
    var lastInferenceMs = 0.0
    var photoRequests = 0
    var photosAdded = 0
    var lastPhotoWidth = 0
    var lastPhotoHeight = 0
    var smoothedKeyframes = 0
    var rawKeyframes = 0
    var trackingFrames = 0
    var captureWidth = 0
    var captureHeight = 0
    var captureFormatFPS = 0
    var echoRequests = 0
    var echoHits = 0
    var echoConfirmed = 0
}

/// Runs ARKit world tracking (VIO fused with LiDAR) and selects keyframes. Each keyframe gets
/// an ARAnchor; when ARKit refines its map (relocalisation / loop closure) it moves those anchors
/// and we forward the new poses so the trainer can rigidly correct the affected Gaussians.
final class ARSessionController: NSObject, ARSessionDelegate {
    let session = ARSession()
    weak var trainer: MapTrainer?
    private let mapping = Locked<Bool>(false)
    let captureCounts = Locked(CaptureCounts())
    private let captureMetrics = LiveScanMetrics.isRequested
    private var echoViews: [EchoObservation] = []
    private struct PendingEcho {
        let anchor: ARAnchor
        let deadline: TimeInterval
        let completion: (SIMD3<Float>?, Int, Bool) -> Void
        var position: SIMD3<Float>
    }
    private var pendingEcho: PendingEcho?
    let trackingText = Locked<String>("启动中")
    /// v5: due keyframes postponed because the frame's predicted motion blur was too large
    let blurSkipped = Locked<Int>(0)

    private let settings: Locked<SLAMSettings>
    private let queue = DispatchQueue(label: "SplatSLAM.ar", qos: .userInteractive)

    // delegate-queue state
    private var lastKFTransform: simd_float4x4?
    private var lastKFTime: TimeInterval = -1
    private var prevTransform: simd_float4x4?
    private var prevTime: TimeInterval = 0
    private var nextKeyframeId = 0
    private var dueSince: TimeInterval = -1      // v5 blur gate: when the pending keyframe became due
    private var anchorToKeyframe: [UUID: Int] = [:]
    private var keyframeAnchors: [ARAnchor] = []

    init(settings: Locked<SLAMSettings>) {
        self.settings = settings
        super.init()
        session.delegate = self
        session.delegateQueue = queue
    }

    static var isSupported: Bool {
        ARWorldTrackingConfiguration.isSupported &&
            ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth)
    }

    private func makeConfiguration() -> ARWorldTrackingConfiguration {
        let config = ARWorldTrackingConfiguration()
        var semantics: ARConfiguration.FrameSemantics = []
        if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) { semantics.insert(.sceneDepth) }
        if settings.get().useSmoothedDepth && ARWorldTrackingConfiguration.supportsFrameSemantics(.smoothedSceneDepth) { semantics.insert(.smoothedSceneDepth) }
        config.frameSemantics = semantics
        // Select a 60 Hz 4:3 video stream calibrated to LiDAR.
        func fitsLiveScan(_ format: ARConfiguration.VideoFormat) -> Bool {
            let size = format.imageResolution
            return format.framesPerSecond == 60 && size.width <= 2048 && size.height > 0 &&
                abs(size.width / size.height - 4.0 / 3.0) < 0.01
        }
        if !fitsLiveScan(config.videoFormat),
                  let format = ARWorldTrackingConfiguration.supportedVideoFormats.filter(fitsLiveScan)
                      .max(by: { $0.imageResolution.width < $1.imageResolution.width }) {
            config.videoFormat = format
        }
        config.worldAlignment = .gravity
        config.planeDetection = []
        config.environmentTexturing = .none
        return config
    }

    func run() {
        session.run(makeConfiguration(), options: [.resetTracking, .removeExistingAnchors])
    }

    func depthPreferenceChanged() {
        session.run(makeConfiguration())
    }

    func resume() {
        session.run(makeConfiguration())
    }

    func pause() {
        session.pause()
    }

    func clearKeyframeAnchors() {
        queue.sync {
            for a in self.keyframeAnchors { self.session.remove(anchor: a) }
            self.keyframeAnchors.removeAll()
            self.anchorToKeyframe.removeAll()
            self.lastKFTransform = nil
            self.echoViews.removeAll()
            self.clearPendingEcho()
            self.captureCounts.set(CaptureCounts())
            self.lastKFTime = -1
            self.dueSince = -1
        }
    }

    /// Locks exposure and white balance so all keyframes share one photometric response.
    /// Shorten a long shutter only as far as the available ISO can preserve the metered brightness.
    func setExposureLocked(_ locked: Bool, maxExposureMs: Float = 0) {
        guard let device = ARWorldTrackingConfiguration.configurableCaptureDeviceForPrimaryCamera else { return }
        do {
            try device.lockForConfiguration()
            if locked {
                let cur = CMTimeGetSeconds(device.exposureDuration)
                let maxS = Double(maxExposureMs) / 1000
                let fmt = device.activeFormat
                if maxS > 0, cur > maxS * 1.05, device.isExposureModeSupported(.custom),
                   let exposure = CaptureExposure.motionLimited(seconds: cur, iso: device.iso, targetSeconds: maxS,
                                                                minimumSeconds: CMTimeGetSeconds(fmt.minExposureDuration),
                                                                minimumISO: fmt.minISO, maximumISO: fmt.maxISO),
                   exposure.seconds < cur {
                    device.setExposureModeCustom(duration: CMTime(seconds: exposure.seconds, preferredTimescale: 1_000_000),
                                                 iso: exposure.iso, completionHandler: nil)
                } else if device.isExposureModeSupported(.locked) {
                    device.exposureMode = .locked
                }
                if device.isWhiteBalanceModeSupported(.locked) { device.whiteBalanceMode = .locked }
            } else {
                if device.isExposureModeSupported(.continuousAutoExposure) { device.exposureMode = .continuousAutoExposure }
                if device.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance) {
                    device.whiteBalanceMode = .continuousAutoWhiteBalance
                }
            }
            device.unlockForConfiguration()
        } catch {
            print("Exposure lock failed: \(error)")
        }
    }

    // MARK: ARSessionDelegate

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        guard mapping.get() else { return }
        let camera = frame.camera
        let T = camera.transform
        let t = frame.timestamp
        var angularSpeed: Float = 0
        var linearSpeed: Float = 0
        if let p = prevTransform, t > prevTime {
            let dt = Float(t - prevTime)
            angularSpeed = (p.inverse * T).rotationAngle / dt
            linearSpeed = simd_length(T.translation - p.translation) / dt
        }
        prevTransform = T
        prevTime = t

        guard case .normal = camera.trackingState else { return }
        if captureMetrics {
            captureCounts.update {
                if $0.trackingFrames == 0 {
                    $0.captureWidth = Int(camera.imageResolution.width)
                    $0.captureHeight = Int(camera.imageResolution.height)
                    $0.captureFormatFPS = session.configuration?.videoFormat.framesPerSecond ?? 0
                }
                $0.trackingFrames += 1
            }
        }
        let cfg = settings.get()
        let smoothed = cfg.useSmoothedDepth ? frame.smoothedSceneDepth : nil
        let depthData = smoothed ?? frame.sceneDepth
        guard let depth = depthData, let confidence = depth.confidenceMap else { return }
        if angularSpeed > cfg.kfMaxAngularSpeed || linearSpeed > cfg.kfMaxLinearSpeed { return }
        if let last = lastKFTransform {
            if t - lastKFTime < cfg.kfMinInterval { return }
            let rel = last.inverse * T
            if simd_length(rel.translation) < cfg.kfMinTranslation && rel.rotationAngle < cfg.kfMinRotation { return }
        }
        // v5 blur gate (VIO-predicted motion blur, cf. Seiskari et al., "Gaussian Splatting on the Move"):
        // image speed at the HR resolution x shutter time; a due keyframe waits for a sharper frame, the limit
        // relaxes while it waits
        if cfg.kfBlurGate && lastKFTransform != nil {
            let fxHR = camera.intrinsics[0][0] * Float(cfg.hrWidth) / Float(max(1, camera.imageResolution.width))
            let exposure = Float(camera.exposureDuration)
            let blurPx = exposure * fxHR * (angularSpeed + linearSpeed / 1.0)      // translation at ~1 m
            if dueSince < 0 { dueSince = t }
            let limit = cfg.kfMaxBlurPx + cfg.kfBlurRelaxPerSecond * Float(t - dueSince)
            if exposure > 0 && blurPx > limit {
                blurSkipped.update { $0 += 1 }
                return
            }
        }
        guard let trainer = trainer, trainer.canAcceptKeyframe else { return }
        dueSince = -1

        if enqueue(frame: frame, depth: depth, confidence: confidence, trainer: trainer, raw: smoothed == nil) {
            lastKFTransform = T
            lastKFTime = t
        }
    }

    func setMapping(_ on: Bool, resetCaptureCounts: Bool = true) {
        queue.sync {
            if !on {
                self.clearPendingEcho()
            } else if resetCaptureCounts {
                self.captureCounts.set(CaptureCounts())
            }
            self.prevTransform = nil
            self.mapping.set(on)
        }
    }

    func checkSurface(point: CGPoint, size: CGSize,
                      completion: @escaping (SIMD3<Float>?, Int, Bool) -> Void) {
        // Keep the exposure that was on screen when tapped. Reprojection uses its own intrinsics and pose.
        let frame = session.currentFrame
        queue.async { [weak self] in
            guard let self else { return }
            self.clearPendingEcho()
            self.captureCounts.update { $0.echoRequests += 1 }
            guard self.mapping.get(), let frame, let hit = SurfaceMeasurement.hit(frame: frame, point: point, size: size) else {
                completion(nil, 0, false)
                return
            }
            self.captureCounts.update { $0.echoHits += 1 }
            let angles = EchoObservation.distinctViews(of: hit.position, in: self.echoViews)
            completion(hit.position, angles, false)
            if angles < 2 {
                var transform = matrix_identity_float4x4
                transform.columns.3 = SIMD4(hit.position, 1)
                let anchor = ARAnchor(name: "Afterfield Echo", transform: transform)
                self.session.add(anchor: anchor)
                self.pendingEcho = PendingEcho(anchor: anchor, deadline: frame.timestamp + 8,
                                               completion: completion, position: hit.position)
                self.queue.asyncAfter(deadline: .now() + 8) { [weak self] in
                    guard let self, self.pendingEcho?.anchor.identifier == anchor.identifier else { return }
                    self.clearPendingEcho()
                }
            }
        }
    }

    func pickReviewSurface(_ ray: SurfacePickRay, completion: @escaping (SIMD3<Float>?) -> Void) {
        queue.async { [weak self] in
            var nearest: (position: SIMD3<Float>, distance: Float)?
            if let self {
                for observation in self.echoViews {
                    if let hit = observation.nearestHit(on: ray, before: nearest?.distance ?? .infinity) {
                        nearest = hit
                    }
                }
            }
            let result = nearest?.position
            DispatchQueue.main.async { completion(result) }
        }
    }

    func cancelEcho() { queue.async { self.clearPendingEcho() } }

    private func clearPendingEcho() {
        if let echo = pendingEcho { session.remove(anchor: echo.anchor) }
        pendingEcho = nil
    }

    private func checkPendingEcho(at timestamp: TimeInterval) {
        guard let echo = pendingEcho else { return }
        guard timestamp <= echo.deadline else { clearPendingEcho(); return }
        let angles = EchoObservation.distinctViews(of: echo.position, in: echoViews)
        if angles >= 2 {
            clearPendingEcho()
            captureCounts.update { $0.echoConfirmed += 1 }
            echo.completion(echo.position, angles, true)
        }
    }

    private func enqueue(frame: ARFrame, depth: ARDepthData, confidence: CVPixelBuffer,
                         trainer: MapTrainer, raw: Bool) -> Bool {
        let camera = frame.camera
        let rawImage = frame.capturedImage
        let width = CVPixelBufferGetWidth(rawImage), height = CVPixelBufferGetHeight(rawImage)
        let k = Intrinsics(arIntrinsics: camera.intrinsics, resolution: camera.imageResolution)
        // Copy before registering the anchor so failed allocations leave no unowned anchors.
        guard let image = Self.copyPixelBuffer(rawImage), let depthCopy = Self.copyPixelBuffer(depth.depthMap),
              let confCopy = Self.copyPixelBuffer(confidence) else { return false }
        let id = nextKeyframeId
        nextKeyframeId += 1
        let anchor = ARAnchor(name: "kf\(id)", transform: camera.transform)
        session.add(anchor: anchor)
        anchorToKeyframe[anchor.identifier] = id
        keyframeAnchors.append(anchor)
        var input = KeyframeInput(id: id, capturedImage: image, depthMap: depthCopy, confidenceMap: confCopy,
                                  arkitTransform: camera.transform, intrinsics: k.scaled(toWidth: width, height: height),
                                  timestamp: frame.timestamp)
        input.usesRawDepth = raw
        // Echo uses the same frame’s independent raw measurement even when the map uses smoothed depth.
        let echoDepth = raw ? depthCopy : frame.sceneDepth.flatMap { Self.copyPixelBuffer($0.depthMap) }
        let echoConfidence = raw ? confCopy : frame.sceneDepth?.confidenceMap.flatMap { Self.copyPixelBuffer($0) }
        if let echoDepth, let echoConfidence {
            if echoViews.count >= 16 { echoViews.removeFirst() }
            echoViews.append(EchoObservation(id: id, transform: camera.transform, k: input.intrinsics,
                                             depth: echoDepth, confidence: echoConfidence))
            checkPendingEcho(at: frame.timestamp)
        }
        if captureMetrics {
            captureCounts.update { counts in
                if raw { counts.rawKeyframes += 1 } else { counts.smoothedKeyframes += 1 }
            }
        }
        trainer.submit(input)
        return true
    }

    /// IOSurface-backed, Metal-compatible copy of a (planar or single-plane) pixel buffer.
    static func copyPixelBuffer(_ src: CVPixelBuffer) -> CVPixelBuffer? {
        let w = CVPixelBufferGetWidth(src)
        let h = CVPixelBufferGetHeight(src)
        let format = CVPixelBufferGetPixelFormatType(src)
        let attrs: [String: Any] = [kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](),
                                    kCVPixelBufferMetalCompatibilityKey as String: true]
        var out: CVPixelBuffer?
        guard CVPixelBufferCreate(kCFAllocatorDefault, w, h, format, attrs as CFDictionary, &out) == kCVReturnSuccess,
              let dst = out else { return nil }
        CVPixelBufferLockBaseAddress(src, .readOnly)
        CVPixelBufferLockBaseAddress(dst, [])
        defer {
            CVPixelBufferUnlockBaseAddress(dst, [])
            CVPixelBufferUnlockBaseAddress(src, .readOnly)
        }
        func copyRows(_ s: UnsafeMutableRawPointer?, _ d: UnsafeMutableRawPointer?, rows: Int, srcStride: Int, dstStride: Int) {
            guard let s = s, let d = d else { return }
            if srcStride == dstStride {
                memcpy(d, s, srcStride * rows)
            } else {
                let n = min(srcStride, dstStride)
                for y in 0..<rows { memcpy(d + y * dstStride, s + y * srcStride, n) }
            }
        }
        if CVPixelBufferIsPlanar(src) {
            for p in 0..<CVPixelBufferGetPlaneCount(src) {
                copyRows(CVPixelBufferGetBaseAddressOfPlane(src, p), CVPixelBufferGetBaseAddressOfPlane(dst, p),
                         rows: CVPixelBufferGetHeightOfPlane(src, p),
                         srcStride: CVPixelBufferGetBytesPerRowOfPlane(src, p),
                         dstStride: CVPixelBufferGetBytesPerRowOfPlane(dst, p))
            }
        } else {
            copyRows(CVPixelBufferGetBaseAddress(src), CVPixelBufferGetBaseAddress(dst), rows: h,
                     srcStride: CVPixelBufferGetBytesPerRow(src), dstStride: CVPixelBufferGetBytesPerRow(dst))
        }
        return dst
    }

    func session(_ session: ARSession, didUpdate anchors: [ARAnchor]) {
        var updates: [(Int, simd_float4x4)] = []
        for a in anchors {
            if a.identifier == pendingEcho?.anchor.identifier { pendingEcho?.position = a.transform.translation }
            if let id = anchorToKeyframe[a.identifier] {
                updates.append((id, a.transform))
                if let first = echoViews.first, id >= first.id, let i = echoViews.firstIndex(where: { $0.id == id }) { echoViews[i].transform = a.transform }
            }
        }
        if !updates.isEmpty { trainer?.submitAnchorUpdates(updates) }
    }

    func session(_ session: ARSession, cameraDidChangeTrackingState camera: ARCamera) {
        trackingText.set(ARSessionController.describe(camera.trackingState))
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        trackingText.set("AR 错误: \(error.localizedDescription)")
    }

    func sessionWasInterrupted(_ session: ARSession) {
        trackingText.set("会话中断")
    }

    func sessionInterruptionEnded(_ session: ARSession) {
        trackingText.set("恢复中")
    }

    static func describe(_ state: ARCamera.TrackingState) -> String {
        switch state {
        case .normal:
            return "正常"
        case .notAvailable:
            return "不可用"
        case .limited(let reason):
            switch reason {
            case .initializing: return "初始化"
            case .excessiveMotion: return "移动过快"
            case .insufficientFeatures: return "特征不足"
            case .relocalizing: return "重定位"
            @unknown default: return "受限"
            }
        }
    }
}
