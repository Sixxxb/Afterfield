import CoreGraphics
import CoreVideo
import Metal
import QuartzCore
import simd
import SwiftUI
import Vision

enum SceneLighting: UInt32, CaseIterable, Identifiable {
    case original, warm, night, torch
    var id: Self { self }

    var title: String {
        switch self {
        case .original: "Original"
        case .warm: "Warm sun"
        case .night: "Neon night"
        case .torch: "Flashlight"
        }
    }
}

/// An editing session owns a private geometry snapshot. Texture indices point into the frozen map.
final class SpatialEditSession: ObservableObject {
    private struct History {
        let groups: [GroupTransform]
        let hidden: UInt32
        let selection: UInt32
        let selectedCount: Int
        let point: SIMD3<Float>?
        let clonedGroup: UInt32
    }

    @Published private(set) var isBusy = false
    @Published private(set) var selected: UInt32 = 0
    @Published private(set) var canUndo = false
    @Published private(set) var status: String?
    @Published var moveEnabled = false
    @Published var lighting: SceneLighting = .original
    @Published var ambient: Float = 0.55
    @Published var placeLight = false
    @Published private(set) var lightPoint: SIMD3<Float>?
    @Published var brushRadius: Float = 0.18

    let params: MTLBuffer
    let tex: MTLBuffer
    let meta: MTLBuffer
    let textureSource: MTLBuffer
    private(set) var count: Int

    private let ctx: MetalContext
    private let capacity: Int
    private let emptyMask: MTLTexture
    private let worker = DispatchQueue(label: "Afterfield.instanceMask", qos: .userInitiated)
    private var groups = Array(repeating: SpatialEditSession.transform(translation: .zero, yaw: 0), count: 32)
    private var yaw = Array(repeating: Float.zero, count: 32)
    private var hidden: UInt32 = 0
    private var discarded: UInt32 = 0
    private var nextGroup: UInt32 = 1
    private var selectedCount = 0
    private var selectedPoint: SIMD3<Float>?
    private var history: [History] = []
    private var adjustment = false
    private var requestedPoint: SIMD2<Float>?

    init?(ctx: MetalContext, map: GaussianMap) {
        precondition(MemoryLayout<SplatEditMeta>.stride == 4
                     && MemoryLayout<GroupTransform>.stride == 80
                     && MemoryLayout<EditAndLightUniforms>.stride == 2656
                     && MemoryLayout<EditAndLightUniforms>.alignment == 16
                     && MemoryLayout<SplatSelectionParams>.stride == 144)
        let base = map.snapshot()
        guard base.count > 0 else { return nil }
        self.ctx = ctx
        capacity = map.capacity
        count = base.count
        tex = base.tex
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r8Unorm, width: 1, height: 1, mipmapped: false)
        desc.storageMode = .shared
        desc.usage = .shaderRead
        guard let params = ctx.device.makeBuffer(length: capacity * MemoryLayout<GaussianParams>.stride, options: .storageModePrivate),
              let meta = ctx.device.makeBuffer(length: capacity * MemoryLayout<SplatEditMeta>.stride, options: .storageModePrivate),
              let textureSource = ctx.device.makeBuffer(length: capacity * MemoryLayout<UInt32>.stride, options: .storageModePrivate),
              let emptyMask = ctx.device.makeTexture(descriptor: desc),
              let cb = ctx.displayQueue.makeCommandBuffer(), let blit = cb.makeBlitCommandEncoder() else { return nil }
        self.params = params
        self.meta = meta
        self.textureSource = textureSource
        self.emptyMask = emptyMask
        var empty: UInt8 = 0
        emptyMask.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: &empty, bytesPerRow: 1)
        blit.copy(from: base.params, sourceOffset: 0, to: params, destinationOffset: 0,
                  size: base.count * MemoryLayout<GaussianParams>.stride)
        blit.endEncoding()
        guard let enc = cb.makeComputeCommandEncoder() else { return nil }
        enc.setBuffer(meta, offset: 0, index: 0)
        enc.setBuffer(textureSource, offset: 0, index: 1)
        enc.setValue(UInt32(count), index: 2)
        enc.dispatch1D(ctx.pipeline("initSplatEdits"), count: count)
        enc.endEncoding()
        cb.commit()
    }

    func uniforms(pose: CameraPose, time: Double, showSelection: Bool) -> EditAndLightUniforms {
        var u = EditAndLightUniforms()
        u.lightingMode = lighting.rawValue
        u.hiddenGroups = hidden | discarded
        u.cameraTime = SIMD4(pose.position, showSelection ? Float(time.truncatingRemainder(dividingBy: 1024)) : -1)
        withUnsafeMutableBytes(of: &u.groups) { storage in
            let list = storage.bindMemory(to: GroupTransform.self)
            for (i, group) in groups.enumerated() { list[i] = group }
        }
        let ambient = max(0.05, min(1, ambient))
        switch lighting {
        case .original: break
        case .warm:
            u.ambientTintIntensity = SIMD4(1, 0.96, 0.86, ambient)
            u.lightDirectionOuter = SIMD4(-0.47, -0.81, -0.35, 0)
            u.lightColorInner = SIMD4(1, 0.83, 0.62, 0)
            u.lightPositionIntensity.w = 0.55
        case .night:
            u.ambientTintIntensity = SIMD4(0.48, 0.61, 1, ambient * 0.56)
            u.lightDirectionOuter = SIMD4(0.21, -0.69, -0.69, 0)
            u.lightColorInner = SIMD4(0.22, 0.67, 1, 0)
            u.lightPositionIntensity.w = 0.68
        case .torch:
            u.lightKind = lightPoint == nil ? 2 : 1
            u.ambientTintIntensity = SIMD4(0.68, 0.79, 1, ambient * 0.22)
            u.lightPositionIntensity = SIMD4(lightPoint ?? pose.position, 2.4)
            u.lightDirectionOuter = SIMD4(pose.camToWorld.rotation3x3.columns.2, 0.82)
            u.lightColorInner = SIMD4(1, 0.92, 0.77, 0.96)
        }
        return u
    }

    func requestPick(at point: CGPoint, in size: CGSize) {
        guard !isBusy, size.width > 0, size.height > 0 else { return }
        let uv = SIMD2(Float(point.x / size.width), Float(point.y / size.height))
        guard uv.x >= 0 && uv.x < 1 && uv.y >= 0 && uv.y < 1 else { return }
        isBusy = true
        status = placeLight ? "Finding surface…" : "Finding object…"
        requestedPoint = uv
    }

    var needsPick: Bool { requestedPoint != nil }

    func failCapture() {
        requestedPoint = nil
        finishPick("Capture unavailable. Tap again.")
    }

    func capturePick(_ cb: MTLCommandBuffer, color: MTLTexture, depth: MTLTexture, pose: CameraPose, intrinsics k: Intrinsics) {
        guard let uv = requestedPoint else { return }
        requestedPoint = nil
        let isLight = placeLight
        let w = color.width, h = color.height
        let row = ((w * 8 + 255) / 256) * 256
        let pixel = SIMD2(min(w - 1, Int(uv.x * Float(w))), min(h - 1, Int(uv.y * Float(h))))
        guard let staging = ctx.device.makeBuffer(length: row * h + 256, options: .storageModeShared),
              let blit = cb.makeBlitCommandEncoder() else {
            finishPick("Capture unavailable. Tap again.")
            return
        }
        if !isLight {
            blit.copy(from: color, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(),
                      sourceSize: MTLSize(width: w, height: h, depth: 1), to: staging,
                      destinationOffset: 0, destinationBytesPerRow: row, destinationBytesPerImage: row * h)
        }
        blit.copy(from: depth, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: pixel.x, y: pixel.y, z: 0),
                  sourceSize: MTLSize(width: 1, height: 1, depth: 1), to: staging,
                  destinationOffset: row * h, destinationBytesPerRow: 256, destinationBytesPerImage: 256)
        blit.endEncoding()
        cb.addCompletedHandler { [weak self] command in
            guard let self else { return }
            guard command.status == .completed else {
                DispatchQueue.main.async { self.finishPick("Capture unavailable. Tap again.") }
                return
            }
            let z = staging.contents().load(fromByteOffset: row * h, as: Float.self)
            guard z.isFinite, z > 0.05, z < 100 else {
                DispatchQueue.main.async { self.finishPick("Tap a visible part of the map.") }
                return
            }
            let local = SIMD4((Float(pixel.x) - k.cx) * z / k.fx, (Float(pixel.y) - k.cy) * z / k.fy, z, 1)
            let world = pose.camToWorld * local
            let seed = SIMD3(world.x, world.y, world.z)
            if isLight {
                DispatchQueue.main.async {
                    // The lamp sits in front of the hit, so its light can reach the surface.
                    self.lightPoint = seed + 0.18 * simd_normalize(pose.position - seed)
                    self.placeLight = false
                    self.finishPick("Light placed.")
                }
                return
            }
            self.worker.async {
                let mask = Self.foregroundMask(staging, width: w, height: h, stride: row, uv: uv, device: self.ctx.device)
                DispatchQueue.main.async {
                    self.select(seed: seed, pose: pose, k: k, mask: mask)
                }
            }
        }
    }

    func useCameraLight() {
        lightPoint = nil
        placeLight = false
    }

    func clearSelection() {
        guard !isBusy else { return }
        setFlags(group: .max, set: 0, clear: 1)
        selected = 0
        selectedCount = 0
        selectedPoint = nil
        moveEnabled = false
        status = nil
    }

    func erase() {
        guard selected != 0, !isBusy else { return }
        saveHistory()
        hidden |= 1 << selected
        clearSelection()
        status = "Object erased."
    }

    func clone() {
        guard selected != 0, selectedCount > 0, !isBusy else { return }
        guard nextGroup < 32, selectedCount <= capacity - count else {
            status = "Duplicate capacity reached."
            return
        }
        guard let cb = ctx.displayQueue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder(),
              let result = ctx.device.makeBuffer(length: 4, options: .storageModeShared) else { return }
        isBusy = true
        let newGroup = nextGroup
        let source = selected, used = selectedCount
        result.contents().storeBytes(of: UInt32(0), as: UInt32.self)
        enc.setBuffer(params, offset: 0, index: 0)
        enc.setBuffer(meta, offset: 0, index: 1)
        enc.setBuffer(textureSource, offset: 0, index: 2)
        enc.setValue(SplatCloneParams(count: UInt32(count), capacity: UInt32(capacity), newGroup: newGroup,
                                     selectedCount: UInt32(used)), index: 3)
        enc.setBuffer(result, offset: 0, index: 4)
        enc.dispatch1D(ctx.pipeline("cloneSelectedSplats"), count: count)
        enc.endEncoding()
        cb.addCompletedHandler { [weak self] command in
            let written = Int(result.contents().load(as: UInt32.self))
            DispatchQueue.main.async {
                guard let self else { return }
                self.isBusy = false
                guard command.status == .completed, written == used else {
                    self.status = "Duplicate unavailable."
                    return
                }
                self.saveHistory(clonedGroup: newGroup)
                self.count += written
                self.nextGroup += 1
                self.groups[Int(newGroup)] = self.groups[Int(source)]
                self.groups[Int(newGroup)].column3.x += 0.15
                self.yaw[Int(newGroup)] = self.yaw[Int(source)]
                self.selected = newGroup
                self.selectedPoint = self.selectedPoint.map { $0 + SIMD3(0.15, 0, 0) }
                self.status = "Duplicate selected."
            }
        }
        cb.commit()
    }

    func beginAdjustment() {
        guard selected != 0, !isBusy, !adjustment else { return }
        adjustment = true
        saveHistory()
    }

    func endAdjustment() { adjustment = false }

    func move(x: CGFloat, y: CGFloat, pose: CameraPose, k: Intrinsics) {
        guard adjustment, let point = selectedPoint, selected != 0, !isBusy else { return }
        let depth = max(0.1, (pose.worldToCam * SIMD4(point, 1)).z)
        let axes = pose.camToWorld.rotation3x3.columns
        let shift = depth * (Float(x) / k.fx * axes.0 + Float(y) / k.fy * axes.1)
        groups[Int(selected)].column3 += SIMD4(shift, 0)
        selectedPoint = point + shift
    }

    func rotate(by amount: Float) {
        guard adjustment, let pivot = selectedPoint, selected != 0, !isBusy else { return }
        let i = Int(selected)
        let column = groups[i].column3
        let q = simd_quatf(angle: amount, axis: SIMD3(0, 1, 0))
        let newTranslation = pivot + q.act(SIMD3(column.x, column.y, column.z) - pivot)
        yaw[i] += amount
        groups[i] = Self.transform(translation: newTranslation, yaw: yaw[i])
    }

    func undo() {
        guard !isBusy, let previous = history.popLast() else { return }
        groups = previous.groups
        yaw = groups.map { 2 * atan2($0.rotationQuat.z, $0.rotationQuat.x) }
        hidden = previous.hidden
        if previous.clonedGroup > 0 { discarded |= 1 << previous.clonedGroup }
        setFlags(group: .max, set: 0, clear: 1)
        if previous.selection != 0 { setFlags(group: previous.selection, set: 1, clear: 0) }
        selected = previous.selection
        selectedCount = previous.selectedCount
        selectedPoint = previous.point
        canUndo = !history.isEmpty
        status = "Edit undone."
    }

    private func saveHistory(clonedGroup: UInt32 = 0) {
        history.append(History(groups: groups, hidden: hidden, selection: selected, selectedCount: selectedCount,
                               point: selectedPoint, clonedGroup: clonedGroup))
        if history.count > 32 { history.removeFirst() }
        canUndo = true
    }

    private func finishPick(_ message: String) {
        isBusy = false
        status = message
    }

    private func select(seed: SIMD3<Float>, pose: CameraPose, k: Intrinsics, mask: MTLTexture?) {
        guard let cb = ctx.displayQueue.makeCommandBuffer(),
              let store = ctx.device.makeBuffer(length: 12, options: .storageModeShared),
              let enc = cb.makeComputeCommandEncoder() else { finishPick("Selection unavailable."); return }
        var u = uniforms(pose: pose, time: 0, showSelection: true)
        store.contents().storeBytes(of: UInt32.max, as: UInt32.self)
        store.contents().storeBytes(of: UInt32(0), toByteOffset: 4, as: UInt32.self)
        store.contents().storeBytes(of: UInt32(0), toByteOffset: 8, as: UInt32.self)
        let (a, b, c) = pose.worldToCam.rowsWithTranslation
        let selection = SplatSelectionParams(row0: a, row1: b, row2: c, intrinsics: k.packed,
                                             seedRadius: SIMD4(seed, brushRadius),
                                             imageToMask0: SIMD4(1, 0, 0, 0), imageToMask1: SIMD4(0, 1, 0, 0),
                                             imageSize: SIMD2(UInt32(k.width), UInt32(k.height)), count: UInt32(count),
                                             newGroup: nextGroup, depthTolerance: 0.25, useMask: mask == nil ? 0 : 1,
                                             pad0: 0, pad1: 0)
        enc.setBuffer(params, offset: 0, index: 0)
        enc.setBuffer(meta, offset: 0, index: 1)
        enc.setBytes(&u, length: MemoryLayout<EditAndLightUniforms>.stride, index: 2)
        enc.setValue(selection, index: 3)
        enc.setBuffer(store, offset: 0, index: 4)
        enc.setBuffer(store, offset: 4, index: 5)
        enc.setTexture(mask ?? emptyMask, index: 0)
        enc.dispatch1D(ctx.pipeline("findSplatEditGroup"), count: count)
        enc.memoryBarrier(scope: .buffers)
        enc.dispatch1D(ctx.pipeline("selectSplatsByMask"), count: count)
        enc.endEncoding()
        cb.addCompletedHandler { [weak self] command in
            let found = Int(store.contents().load(fromByteOffset: 4, as: UInt32.self))
            let group = store.contents().load(fromByteOffset: 8, as: UInt32.self)
            DispatchQueue.main.async {
                guard let self else { return }
                if command.status == .completed, found > 0, group > 0, group < 32 {
                    if group == self.nextGroup { self.nextGroup += 1 }
                    self.selected = group
                    self.selectedCount = found
                    self.selectedPoint = seed
                    self.finishPick(mask == nil ? "3D brush selection." : "Object selected.")
                } else if mask != nil {
                    self.select(seed: seed, pose: pose, k: k, mask: nil)
                } else {
                    self.selected = 0
                    self.selectedCount = 0
                    self.selectedPoint = nil
                    self.moveEnabled = false
                    self.finishPick(self.nextGroup >= 32 ? "Object limit reached." : "No surface nearby. Tap again.")
                }
            }
        }
        cb.commit()
    }

    private func setFlags(group: UInt32, set: UInt32, clear: UInt32) {
        guard let cb = ctx.displayQueue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else { return }
        enc.setBuffer(meta, offset: 0, index: 0)
        enc.setValue(SplatFlagParams(count: UInt32(count), group: group, setFlags: set, clearFlags: clear), index: 1)
        enc.dispatch1D(ctx.pipeline("updateSplatEditFlags"), count: count)
        enc.endEncoding()
        cb.commit()
    }

    private static func transform(translation: SIMD3<Float>, yaw: Float) -> GroupTransform {
        let q = simd_quatf(angle: yaw, axis: SIMD3(0, 1, 0))
        let m = simd_float4x4(q)
        return GroupTransform(column0: m[0], column1: m[1], column2: m[2], column3: SIMD4(translation, 1),
                              rotationQuat: SIMD4(q.real, q.imag.x, q.imag.y, q.imag.z))
    }

    private static func foregroundMask(_ staging: MTLBuffer, width: Int, height: Int, stride: Int,
                                       uv: SIMD2<Float>, device: MTLDevice) -> MTLTexture? {
        let scale = min(1, 640 / Double(max(width, height)))
        let w = max(1, Int(Double(width) * scale)), h = max(1, Int(Double(height) * scale))
        var rgb = [UInt8](repeating: 0, count: w * h * 4)
        for y in 0..<h {
            let source = staging.contents().advanced(by: y * height / h * stride).assumingMemoryBound(to: Float16.self)
            for x in 0..<w {
                let src = 4 * (x * width / w)
                let dst = 4 * (y * w + x)
                for c in 0..<3 { rgb[dst + c] = UInt8(255 * max(0, min(1, Float(source[src + c])))) }
                rgb[dst + 3] = 255
            }
        }
        guard let provider = CGDataProvider(data: Data(rgb) as CFData),
              let image = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: 4 * w,
                                  space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                                  provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
        else { return nil }
        let request = VNGenerateForegroundInstanceMaskRequest()
        let handler = VNImageRequestHandler(cgImage: image, orientation: .up)
        guard (try? handler.perform([request])) != nil, let mask = request.results?.first?.instanceMask,
              CVPixelBufferGetPixelFormatType(mask) == kCVPixelFormatType_OneComponent8,
              CVPixelBufferLockBaseAddress(mask, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(mask, .readOnly) }
        guard let data = CVPixelBufferGetBaseAddress(mask)?.assumingMemoryBound(to: UInt8.self) else { return nil }
        let mw = CVPixelBufferGetWidth(mask), mh = CVPixelBufferGetHeight(mask)
        guard mw > 0, mh > 0 else { return nil }
        let pitch = CVPixelBufferGetBytesPerRow(mask)
        let label = data[min(mh - 1, Int(Float(mh) * uv.y)) * pitch + min(mw - 1, Int(Float(mw) * uv.x))]
        guard label != 0 else { return nil }
        var binary = [UInt8](repeating: 0, count: mw * mh)
        for y in 0..<mh {
            for x in 0..<mw where data[y * pitch + x] == label { binary[y * mw + x] = 255 }
        }
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r8Unorm, width: mw, height: mh, mipmapped: false)
        desc.storageMode = .shared
        desc.usage = .shaderRead
        guard let texture = device.makeTexture(descriptor: desc) else { return nil }
        binary.withUnsafeBytes {
            texture.replace(region: MTLRegionMake2D(0, 0, mw, mh), mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: mw)
        }
        return texture
    }
}
