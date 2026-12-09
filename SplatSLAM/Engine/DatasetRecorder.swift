import Foundation
import CoreImage
import CoreVideo
import ImageIO
import simd

/// Records every keyframe (JPEG at `datasetScale` of the camera image, LiDAR depth + confidence)
/// and on export writes
///   * a COLMAP text model (ARKit poses after loop-closure corrections, Gaussian centres as the
///     sparse cloud) — trains as-is in msplat / msplat-ios, gsplat, nerfstudio, Brush;
///   * frames.json + depth/ + conf/ — the raw RGB-D capture, which Tools/sim/prepare_dataset.py
///     ("splatslam") turns into a simulator dataset, so a scan can be replayed off-device.
///
///     Documents/Datasets/SplatSLAM_<date>/
///         images/kf_00012.jpg …
///         depth/kf_00012.f32     (float32 metres, LiDAR resolution, row major)
///         conf/kf_00012.u8       (ARConfidenceLevel 0/1/2)
///         frames.json            (intrinsics at the JPEG resolution, ARKit transforms)
///         map.ply                (the live map at export time)
///         sparse/0/cameras.txt, images.txt, points3D.txt
final class DatasetRecorder {
    private struct Entry {
        let id: Int
        let name: String
        let intrinsics: Intrinsics      // at the JPEG resolution, OpenCV convention
        let timestamp: TimeInterval
        let depthWidth: Int
        let depthHeight: Int
    }

    private let queue = DispatchQueue(label: "SplatSLAM.dataset", qos: .utility)
    private let ciContext = CIContext(options: [.cacheIntermediates: false])
    private let lock = NSLock()
    private var entries: [Entry] = []
    private var root: URL?

    /// Number of keyframes written in the current session.
    var count: Int {
        lock.lock()
        defer { lock.unlock() }
        return entries.count
    }

    /// Starts a new dataset folder with the next recorded keyframe.
    func reset() {
        queue.async {
            self.lock.lock()
            self.entries.removeAll()
            self.root = nil
            self.lock.unlock()
        }
    }

    private func sessionRoot() -> URL? {
        if let r = root { return r }
        let fmt = DateFormatter()
        fmt.dateFormat = "yyyyMMdd_HHmmss"
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let r = docs.appendingPathComponent("Datasets", isDirectory: true)
            .appendingPathComponent("SplatSLAM_\(fmt.string(from: Date()))", isDirectory: true)
        do {
            for sub in ["images", "depth", "conf"] {
                try FileManager.default.createDirectory(at: r.appendingPathComponent(sub, isDirectory: true),
                                                        withIntermediateDirectories: true)
            }
        } catch {
            print("Dataset folder: \(error)")
            return nil
        }
        root = r
        return r
    }

    /// Copies a single-plane pixel buffer row by row (drops row padding).
    private static func copyPlane(_ pb: CVPixelBuffer, bytesPerPixel: Int) -> (Data, Int, Int) {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        let stride = CVPixelBufferGetBytesPerRow(pb)
        var data = Data(count: w * h * bytesPerPixel)
        if let base = CVPixelBufferGetBaseAddress(pb) {
            data.withUnsafeMutableBytes { dst in
                for y in 0..<h {
                    memcpy(dst.baseAddress! + y * w * bytesPerPixel, base + y * stride, w * bytesPerPixel)
                }
            }
        }
        return (data, w, h)
    }

    /// Depth and confidence are copied right away (small) so ARKit gets its buffers back; the
    /// camera image is JPEG-encoded asynchronously.
    func record(id: Int, pixelBuffer: CVPixelBuffer, depthMap: CVPixelBuffer, confidenceMap: CVPixelBuffer,
                intrinsics: Intrinsics, timestamp: TimeInterval, scale: Float) {
        let s = max(0.1, min(1.0, scale))
        let w = max(16, Int((Float(intrinsics.width) * s).rounded()))
        let h = max(16, Int((Float(intrinsics.height) * s).rounded()))
        let K = intrinsics.scaled(toWidth: w, height: h)
        let (depth, dw, dh) = DatasetRecorder.copyPlane(depthMap, bytesPerPixel: 4)
        let (conf, _, _) = DatasetRecorder.copyPlane(confidenceMap, bytesPerPixel: 1)
        queue.async {
            self.lock.lock()
            let dir = self.sessionRoot()
            self.lock.unlock()
            guard let dir = dir else { return }
            let stem = String(format: "kf_%05ld", id)
            var image = CIImage(cvPixelBuffer: pixelBuffer)
            let ext = image.extent
            if ext.width > 0 && ext.height > 0 {
                let sx = CGFloat(w) / ext.width
                let sy = CGFloat(h) / ext.height
                image = image.applyingFilter("CILanczosScaleTransform",
                                             parameters: [kCIInputScaleKey: sy, kCIInputAspectRatioKey: sx / sy])
                image = image.cropped(to: CGRect(x: 0, y: 0, width: w, height: h))
            }
            let quality = CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String)
            guard let space = CGColorSpace(name: CGColorSpace.sRGB),
                  let data = self.ciContext.jpegRepresentation(of: image, colorSpace: space,
                                                               options: [quality: 0.92]) else { return }
            do {
                try data.write(to: dir.appendingPathComponent("images/\(stem).jpg"))
                try depth.write(to: dir.appendingPathComponent("depth/\(stem).f32"))
                try conf.write(to: dir.appendingPathComponent("conf/\(stem).u8"))
            } catch {
                print("Dataset keyframe: \(error)")
                return
            }
            self.lock.lock()
            self.entries.append(Entry(id: id, name: stem, intrinsics: K, timestamp: timestamp,
                                      depthWidth: dw, depthHeight: dh))
            self.lock.unlock()
        }
    }

    /// Writes frames.json + the COLMAP model next to the recorded data and returns a zip of the folder.
    /// `transforms`: current ARKit camera transform per keyframe id (incl. anchor corrections).
    /// v9.2 `rawTransforms`: ARKit's own transform (anchor corrections only, no refinement / track-before-map /
    /// loop closure), written as "arkitTransform" so the replay can start from what ARKit gave.
    func export(transforms: [Int: simd_float4x4], rawTransforms: [Int: simd_float4x4] = [:], gaussians: [GaussianParams],
                completion: @escaping (URL?) -> Void) {
        queue.async {        // serial: every pending keyframe has been written by now
            self.lock.lock()
            let dir = self.root
            let list = self.entries.sorted(by: { $0.id < $1.id })
            self.lock.unlock()
            guard let dir = dir, let first = list.first else {
                completion(nil)
                return
            }
            let sparse = dir.appendingPathComponent("sparse/0", isDirectory: true)
            do {
                try FileManager.default.createDirectory(at: sparse, withIntermediateDirectories: true)
                // ---- raw capture for the simulator ----
                var frames: [[String: Any]] = []
                for e in list {
                    guard let T = transforms[e.id] else { continue }
                    // row-major 4x4, ARKit camera -> world (x right, y up, z backwards)
                    var m: [Float] = []
                    for r in 0..<4 { for c in 0..<4 { m.append(T[c][r]) } }
                    // v5: per-frame intrinsics (ARKit's fx follows the autofocus, up to ~1.5 % between frames)
                    let Ke = e.intrinsics
                    var frame: [String: Any] = ["id": e.id, "timestamp": e.timestamp, "image": "images/\(e.name).jpg",
                                                "depth": "depth/\(e.name).f32", "confidence": "conf/\(e.name).u8",
                                                "transform": m, "intrinsics": [Ke.fx, Ke.fy, Ke.cx, Ke.cy]]
                    if let R = rawTransforms[e.id] {
                        var mr: [Float] = []
                        for r in 0..<4 { for c in 0..<4 { mr.append(R[c][r]) } }
                        frame["arkitTransform"] = mr
                    }
                    frames.append(frame)
                }
                let K = first.intrinsics
                let meta: [String: Any] = [
                    "format": "SplatSLAM capture 1",
                    "intrinsics": [K.fx, K.fy, K.cx, K.cy],     // OpenCV, pixel centres at integers
                    "width": K.width, "height": K.height,
                    "depthWidth": first.depthWidth, "depthHeight": first.depthHeight,
                    "frames": frames,
                ]
                let json = try JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted])
                try json.write(to: dir.appendingPathComponent("frames.json"))

                // ---- COLMAP text model ----
                var cameras = "# Camera list with one line of data per camera:\n"
                cameras += "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
                var images = "# Image list with two lines of data per image:\n"
                images += "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
                images += "#   POINTS2D[] as (X, Y, POINT3D_ID)\n"
                var written = 0
                for e in list {
                    guard let T = transforms[e.id] else { continue }
                    written += 1
                    let Ki = e.intrinsics
                    // COLMAP puts pixel centres at +0.5, OpenCV at integers
                    cameras += String(format: "%ld PINHOLE %ld %ld %.6f %.6f %.6f %.6f\n", written, Ki.width, Ki.height,
                                      Ki.fx, Ki.fy, Ki.cx + 0.5, Ki.cy + 0.5)
                    let w2c = CameraPose(arkitTransform: T).worldToCam
                    var q = simd_quatf(w2c.rotation3x3)
                    if q.real < 0 { q = simd_quatf(real: -q.real, imag: -q.imag) }
                    let t = w2c.translation
                    images += String(format: "%ld %.9f %.9f %.9f %.9f %.6f %.6f %.6f %ld ", written, q.real, q.imag.x,
                                     q.imag.y, q.imag.z, t.x, t.y, t.z, written) + "\(e.name).jpg\n\n"
                }
                var points = "# 3D point list with one line of data per point:\n"
                points += "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
                let step = max(1, gaussians.count / 300_000)
                var pid = 0
                var i = 0
                while i < gaussians.count {
                    let g = gaussians[i]
                    let r = Int((min(max(g.color.x, 0), 1) * 255).rounded())
                    let gg = Int((min(max(g.color.y, 0), 1) * 255).rounded())
                    let b = Int((min(max(g.color.z, 0), 1) * 255).rounded())
                    pid += 1
                    points += String(format: "%ld %.5f %.5f %.5f %ld %ld %ld 0\n", pid, g.posOpacity.x, g.posOpacity.y,
                                     g.posOpacity.z, r, gg, b)
                    i += step
                }
                try cameras.write(to: sparse.appendingPathComponent("cameras.txt"), atomically: true, encoding: .utf8)
                try images.write(to: sparse.appendingPathComponent("images.txt"), atomically: true, encoding: .utf8)
                try points.write(to: sparse.appendingPathComponent("points3D.txt"), atomically: true, encoding: .utf8)
                let readme = """
                SplatSLAM capture: \(written) keyframes.
                - images/ + sparse/0: COLMAP text model (ARKit poses after loop-closure anchor updates, \(pid)
                  Gaussian centres as the sparse cloud; world = ARKit, metres, +Y up). Train with msplat /
                  msplat-ios (pick this folder), gsplat, nerfstudio (colmap), Brush.
                - frames.json + depth/ (float32, metres) + conf/ (uint8): raw RGB-D for the desktop simulator:
                  python3 Tools/sim/prepare_dataset.py splatslam <this folder> <out dir>
                - map.ply: the phone's Gaussian map at export time (splatsim --ply map.ply --eval-only)

                """
                try readme.write(to: dir.appendingPathComponent("README.txt"), atomically: true, encoding: .utf8)
                // the live map itself, so the simulator can render exactly what the phone had
                try PLYExporter.write(gaussians, to: dir.appendingPathComponent("map.ply"))
            } catch {
                print("Dataset export: \(error)")
                completion(nil)
                return
            }
            completion(DatasetRecorder.zip(dir) ?? dir)
        }
    }

    /// Zips a folder with the system's file coordinator (no third-party code).
    private static func zip(_ folder: URL) -> URL? {
        var result: URL?
        var coordError: NSError?
        NSFileCoordinator().coordinate(readingItemAt: folder, options: [.forUploading], error: &coordError) { tmp in
            let dest = FileManager.default.temporaryDirectory.appendingPathComponent(folder.lastPathComponent + ".zip")
            try? FileManager.default.removeItem(at: dest)
            do {
                try FileManager.default.copyItem(at: tmp, to: dest)
                result = dest
            } catch {
                print("Dataset zip: \(error)")
            }
        }
        if let e = coordError { print("Dataset zip: \(e)") }
        return result
    }
}
