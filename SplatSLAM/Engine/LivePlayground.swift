import CoreGraphics
import Metal
import simd
import SwiftUI
import UIKit

/// UI state and GPU handoff for the vehicle. Everything here is driven by display frames.
final class LivePlayground: ObservableObject {
    @Published private(set) var placed = false
    @Published private(set) var waitingForDrop = false
    @Published private(set) var message: String?
    @Published private(set) var scanPaused = false
    @Published private(set) var driverViewEnabled = false
    @Published private(set) var vehicleScale: Float = 1
    var driverCamera: CameraPose? {
        driverViewEnabled && placed ? CameraPose(camToWorld: car.cockpitTransform) : nil
    }

    func setDriverView(_ enabled: Bool) {
        driverViewEnabled = enabled && placed && !waitingForDrop
        driveStick = .zero
    }

    func setVehicleScale(_ scale: Float) {
        let previous = car.scale
        car.setScale(scale)
        guard car.scale != previous else { return }
        vehicleScale = car.scale
        probeGeneration += 1
        contacts = nil
    }

    private var driveStick = SIMD2<Float>.zero
    private var groundAxes: PlaygroundGroundAxes?

    /// Screen-right and screen-up are positive. Release, cancellation and reset send zero.
    func setDriveStick(_ direction: SIMD2<Float>) {
        guard direction.x.isFinite, direction.y.isFinite else { driveStick = .zero; return }
        driveStick = direction / max(1, simd_length(direction))
    }

    private var car = PlaygroundCarController()
    private var contacts: PlaygroundContacts?
    private var dropPoint: SIMD2<Float>?
    private var generation = 0
    private var probeGeneration = 0
    private var lastTime: Double?

    private(set) var probeSamples = 0
    var isGrounded: Bool { car.grounded }

    var needsFrame: Bool { placed || dropPoint != nil }

    func requestDrop(at p: CGPoint, in size: CGSize) {
        guard !waitingForDrop, size.width > 0, size.height > 0 else { return }
        let uv = SIMD2(Float(p.x / size.width), Float(p.y / size.height))
        guard uv.x >= 0 && uv.x < 1 && uv.y >= 0 && uv.y < 1 else { return }
        setDriverView(false)
        dropPoint = uv
        waitingForDrop = true
        message = "Finding ground…"
    }

    func setScanPaused(_ paused: Bool) { scanPaused = paused }

    func resetVehicle() {
        generation += 1
        probeGeneration += 1
        setDriverView(false)
        car = PlaygroundCarController()
        car.setScale(vehicleScale)
        contacts = nil
        dropPoint = nil
        lastTime = nil
        placed = false
        waitingForDrop = false
        message = nil
        driveStick = .zero
        groundAxes = nil
    }

    func boost() {
        guard placed else { return }
        car.boost()
    }

    func failCapture() {
        if waitingForDrop {
            waitingForDrop = false
            dropPoint = nil
            message = "Depth unavailable. Tap a nearby surface."
        }
    }

    func encode(_ cb: MTLCommandBuffer, gpu: PlaygroundGPU, params: MTLBuffer, count: Int, target: MTLTexture,
                depth: MTLTexture?, pose: CameraPose, intrinsics k: Intrinsics, camera: DisplayCamera, now: Double,
                screenToSensor: CGAffineTransform, crop: SIMD4<Float>) {
        let rayScale = SIMD2(Float(k.width) / (k.fx * crop.z), Float(k.height) / (k.fy * crop.w))
        if let axes = PlaygroundGroundAxes(cameraToWorld: pose.camToWorld.rotation3x3, screenToSensor: screenToSensor,
                                           rayScale: rayScale) {
            groundAxes = axes
        }
        if let uv = dropPoint {
            dropPoint = nil
            // The live pass is camera-sensor oriented. Use the compositor's exact UV transform.
            let sensor = CGPoint(x: CGFloat(uv.x), y: CGFloat(uv.y)).applying(screenToSensor)
            let rendered = SIMD2((Float(sensor.x) - crop.x) / crop.z, (Float(sensor.y) - crop.y) / crop.w)
            if let depth, rendered.x >= 0, rendered.x < 1, rendered.y >= 0, rendered.y < 1 {
                captureDrop(rendered, cb: cb, depth: depth, pose: pose, k: k, heading: groundAxes?.up)
            } else {
                failCapture()
            }
        }
        guard placed else { return }
        let dt = Float(now - (lastTime ?? now - 1.0 / 60))
        lastTime = now
        let priorImpact = car.impact
        let input = driverViewEnabled ? driveStick : (groundAxes?.direction(for: driveStick) ?? .zero)
        car.step(deltaTime: dt, drive: input, contacts: contacts, cockpit: driverViewEnabled)
        if car.impact > priorImpact && car.impact > 0.9 {
            UIImpactFeedbackGenerator(style: .light).impactOccurred()
        }
        let token = probeGeneration
        gpu.encodeProbes(commandBuffer: cb, gaussians: params, count: count, car: car) { [weak self] result in
            DispatchQueue.main.async {
                guard let self, self.probeGeneration == token else { return }
                self.contacts = result
                self.probeSamples += 1
            }
        }
        if !driverViewEnabled, let depth {
            gpu.drawCar(commandBuffer: cb, target: target, sceneDepth: depth, camera: camera, car: car)
        }
    }

    private func captureDrop(_ uv: SIMD2<Float>, cb: MTLCommandBuffer, depth: MTLTexture, pose: CameraPose, k: Intrinsics, heading: SIMD2<Float>?) {
        guard let pixel = depth.device.makeBuffer(length: 256, options: .storageModeShared),
              let blit = cb.makeBlitCommandEncoder() else { failCapture(); return }
        let x = min(k.width - 1, Int(uv.x * Float(k.width)))
        let y = min(k.height - 1, Int(uv.y * Float(k.height)))
        blit.copy(from: depth, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: x, y: y, z: 0),
                  sourceSize: MTLSize(width: 1, height: 1, depth: 1), to: pixel, destinationOffset: 0,
                  destinationBytesPerRow: 256, destinationBytesPerImage: 256)
        blit.endEncoding()
        generation += 1
        let token = generation
        cb.addCompletedHandler { [weak self] command in
            let z = pixel.contents().load(as: Float.self)
            DispatchQueue.main.async {
                guard let self, self.generation == token else { return }
                guard command.status == .completed, z.isFinite, z > 0.05, z < 100 else {
                    self.failCapture()
                    return
                }
                let local = SIMD4((Float(x) - k.cx) * z / k.fx, (Float(y) - k.cy) * z / k.fy, z, 1)
                let point = pose.camToWorld * local
                let direction = heading ?? SIMD2(0, -1)
                self.car.drop(at: SIMD3(point.x, point.y, point.z), heading: atan2(direction.x, direction.y))
                self.driveStick = .zero
                self.probeGeneration += 1
                self.contacts = nil
                self.lastTime = nil
                self.placed = true
                self.waitingForDrop = false
                self.message = nil
            }
        }
    }
}
