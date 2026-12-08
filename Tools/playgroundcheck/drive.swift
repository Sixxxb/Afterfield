import CoreGraphics
import Foundation
import Metal
import simd

func checkDynamics() {
    let table = PlaygroundContacts(wheelMM: SIMD4(repeating: 1000), centerMM: 1000, obstacles: 0)
    var car = PlaygroundCarController()
    car.drop(at: SIMD3(0,1,0), heading: 0)
    car.step(deltaTime: 1/60, drive: .zero, contacts: nil)
    precondition(car.position.y == 1.2)
    for _ in 0..<90 { car.step(deltaTime: 1/60, drive: .zero, contacts: table) }
    precondition(car.grounded && abs(car.position.y-1) < 0.001)
    var perched = table
    perched.wheelMM.x = 1200
    car.step(deltaTime: 1/60, drive: .zero, contacts: perched)
    precondition(car.grounded && abs(car.position.y-1) < 0.001, "One high return lifted all four wheels")
    for _ in 0..<40 { car.step(deltaTime: 1/60, drive: SIMD2(0, 1), contacts: table) }
    precondition(car.position.z > 0.05)
    var slope = table
    slope.wheelMM = SIMD4(1040,1040,1000,1000)
    for _ in 0..<18 { car.step(deltaTime: 1/60, drive: SIMD2(0, 1), contacts: slope) }
    precondition(car.grounded && abs(car.position.y-1.02)<0.001)
    precondition(car.bodyRotation.act(SIMD3(0,0,1)).y > 0.3)
    slope.obstacles = 6
    car.step(deltaTime: 1/60, drive: SIMD2(0, 1), contacts: slope)
    precondition(car.impact == 1 && car.speed < 0)
    car.boost()
    let before = car.position.y
    car.step(deltaTime: 1/60, drive: .zero, contacts: table)
    precondition(car.position.y > before && !car.grounded)
    let noWheels = PlaygroundContacts(wheelMM: SIMD4(repeating: PlaygroundContacts.missing),
                                      centerMM: 1000, obstacles: 0)
    for _ in 0..<60 { car.step(deltaTime: 1/60, drive: .zero, contacts: noWheels) }
    precondition(car.position.y < 0.65 && !car.grounded)
    let floor = PlaygroundContacts(wheelMM: SIMD4(repeating: -600), centerMM: -600, obstacles: 0)
    for _ in 0..<150 { car.step(deltaTime: 1/60, drive: .zero, contacts: floor) }
    precondition(abs(car.position.y + 0.6) < 0.001 && car.grounded)
    print("Drop, four-wheel incline, obstacle bounce, boost, ledge fall and landing passed.")
}

func checkDriveStick() {
    let x = SIMD3<Float>(1,0,0), y = SIMD3<Float>(0,1,0), z = SIMD3<Float>(0,0,1)
    let portrait = CGAffineTransform(a: 0,b: 0.64,c: -0.82,d: 0,tx: 0.9,ty: 0.1)
    let calibrations: [(simd_float3x3, CGAffineTransform, SIMD2<Float>)] = [
        (simd_float3x3(x,-y,-z), .identity, SIMD2(1,0)), // level
        (simd_float3x3(y,x,-z), portrait, SIMD2(1,0)), // same camera in portrait sensor coordinates
        (simd_float3x3(x,z,-y), .identity, SIMD2(1,0)), // directly above the tabletop
        (simd_float3x3(z,-y,x), .identity, SIMD2(0,1)) // camera walked around the map
    ]
    for (camera, affine, expected) in calibrations {
        let axes = PlaygroundGroundAxes(cameraToWorld: camera, screenToSensor: affine, rayScale: SIMD2(1.3,0.9))!
        precondition(simd_distance(axes.direction(for: SIMD2(1,0)), expected) < 1e-5)
        precondition(simd_distance(axes.direction(for: SIMD2(0,1)), SIMD2(expected.y,-expected.x)) < 1e-5)
        precondition(abs(simd_length(axes.direction(for: SIMD2(0.3,0.4))) - 0.5) < 1e-5)
    }
    precondition(PlaygroundGroundAxes(cameraToWorld: simd_float3x3(x,-z,y), screenToSensor: .identity,
                                      rayScale: SIMD2(repeating: 1)) == nil)

    let floor = PlaygroundContacts(wheelMM: .zero, centerMM: 0, obstacles: 0)
    var settled = PlaygroundCarController()
    settled.drop(at: .zero, heading: 0)
    for _ in 0..<90 { settled.step(deltaTime: 1/60, drive: .zero, contacts: floor) }
    var fullSpeed: Float = 0, haltDistance: Float = 0, haltTime: Float = 0
    for hz in [30,60,120] {
        let dt = 1 / Float(hz)
        for direction in [SIMD2<Float>(1,0),SIMD2(-1,0),SIMD2(0,-1),simd_normalize(SIMD2<Float>(1,1))] {
            var car = settled
            for _ in 0..<hz { car.step(deltaTime: dt, drive: direction, contacts: floor) }
            precondition(simd_dot(SIMD2(car.forward.x,car.forward.z), direction) > 0.997)
            precondition(simd_dot(SIMD2(car.position.x,car.position.z), direction) > 0.12)
            let held = car.position
            fullSpeed = car.speed
            precondition(fullSpeed > 0.51)
            var frames = 0
            while car.speed > 0 && frames <= hz {
                car.step(deltaTime: dt, drive: .zero, contacts: floor)
                frames += 1
            }
            haltTime = max(haltTime,Float(frames)*dt)
            haltDistance = max(haltDistance,simd_distance(held,car.position))
            precondition(car.speed == 0 && simd_distance(held,car.position) < 0.07)
        }
    }
    var fine = settled
    for _ in 0..<60 { fine.step(deltaTime: 1/60, drive: SIMD2(0,0.05), contacts: floor) }
    precondition(fine.position == settled.position)
    for _ in 0..<60 { fine.step(deltaTime: 1/60, drive: SIMD2(0,0.5), contacts: floor) }
    precondition(fine.speed > 0.2 && fine.speed < 0.26)
    var wall = floor
    wall.obstacles = 10
    wall.probeHeading = SIMD2(0,1)
    fine.step(deltaTime: 1/60, drive: SIMD2(0,1), contacts: wall)
    precondition(fine.speed < 0 && fine.impact == 1)
    var rebounces = 0
    for _ in 0..<90 {
        let priorImpact = fine.impact
        fine.step(deltaTime: 1/60, drive: SIMD2(0,1), contacts: wall)
        if fine.impact > priorImpact { rebounces += 1 }
    }
    precondition(fine.speed == 0 && rebounces == 0)
    for _ in 0..<60 { fine.step(deltaTime: 1/60, drive: SIMD2(1,0), contacts: wall) }
    precondition(fine.position.x > 0.18 && fine.speed > 0.45, "A stale front bumper hit blocked a turned car")
    print(String(format: "Screen-relative steering, dead zone and stop at 30/60/120 Hz. Full %.2f m/s; stop ≤%.3f s, %.3f m. Persistent wall produced %d repeat impacts.",fullSpeed,haltTime,haltDistance,rebounces))
}

func checkCockpitAndScale() {
    let table = PlaygroundContacts(wheelMM: .zero, centerMM: 0, obstacles: 0)
    var car = PlaygroundCarController()
    car.drop(at: .zero, heading: 0)
    for _ in 0..<100 { car.step(deltaTime: 1/60, drive: .zero, contacts: table) }
    let before = car.position
    car.setScale(8)
    precondition(car.scale == 2 && car.position == before)
    car.setScale(.nan)
    precondition(car.scale == 2)
    car.step(deltaTime: 1/60, drive: .zero, contacts: nil)
    precondition(car.position == before)
    let wheel = car.wheelPosition(0) - car.position
    precondition(abs(wheel.x - 0.07) < 1e-5 && abs(wheel.z - 0.078) < 1e-5)
    precondition(abs((car.bumper - car.position).z - 0.142) < 1e-5)
    let eye = car.cockpitTransform.columns.3
    precondition(abs(eye.y - before.y - 0.126) < 1e-5 && abs(eye.z - before.z - 0.036) < 1e-5)
    car.setScale(-1)
    precondition(car.scale == 0.6 && car.position == before)
    car.drop(at: .zero, heading: 0)
    precondition(car.scale == 0.6)
    for _ in 0..<100 { car.step(deltaTime: 1/60, drive: .zero, contacts: table) }
    for _ in 0..<30 { car.step(deltaTime: 1/60, drive: SIMD2(0,1), contacts: table, cockpit: true) }
    precondition(car.speed > 0.5 && car.position.z > 0.13)
    let oldCamera = car.cockpitTransform
    let oldRight = SIMD3(oldCamera.columns.0.x,oldCamera.columns.0.y,oldCamera.columns.0.z)
    let oldPosition = car.position
    for _ in 0..<15 { car.step(deltaTime: 1/60, drive: SIMD2(0.8,0.6), contacts: table, cockpit: true) }
    precondition(simd_dot(oldRight,car.forward) > 0.38 && simd_dot(car.position - oldPosition,oldRight) > 0.01)
    let m = car.cockpitTransform
    let f = SIMD3(m.columns.2.x,m.columns.2.y,m.columns.2.z)
    precondition(f.y < -0.08 && simd_dot(f,car.forward) > 0.99)
    precondition(abs(simd_determinant(m) - 1) < 1e-5)
    let turn = car.yaw
    for _ in 0..<45 { car.step(deltaTime: 1/60, drive: SIMD2(0,-1), contacts: table, cockpit: true) }
    precondition(car.speed < -0.26 && abs(car.yaw - turn) < 1e-5)
    precondition(simd_dot(car.bumperHeading, SIMD2(car.forward.x,car.forward.z)) < -0.99)
    var rear = table
    rear.obstacles = 8
    rear.probeHeading = car.bumperHeading
    car.step(deltaTime: 1/60, drive: SIMD2(0,-1), contacts: rear, cockpit: true)
    precondition(car.impact == 1 && car.speed > 0)
    let step = PlaygroundContacts(wheelMM: SIMD4(repeating: 60), centerMM: 60, obstacles: 0)
    var small = PlaygroundCarController()
    small.drop(at: SIMD3(0,-0.2,0), heading: 0)
    small.setScale(0.6)
    var large = small
    large.setScale(2)
    for _ in 0..<2 {
        small.step(deltaTime: 1/60, drive: .zero, contacts: step)
        large.step(deltaTime: 1/60, drive: .zero, contacts: step)
    }
    precondition(!small.grounded && large.grounded && abs(large.position.y - 0.06) < 0.001)
    print("Cockpit road pose, right turn, forward/reverse collision, scaled eye, wheels and 6 cm step passed.")
}

func checkProbes(_ device: MTLDevice, _ queue: MTLCommandQueue, _ gpu: PlaygroundGPU) {
    var car = PlaygroundCarController()
    car.drop(at: SIMD3(0,-0.6,0), heading: 0)
    func g(_ p: SIMD3<Float>, _ opacity: Float = 0.75) -> GaussianParams {
        var item = GaussianParams()
        item.posOpacity = SIMD4(p, log(opacity/(1-opacity)))
        return item
    }
    var map = [GaussianParams]()
    for i in 0..<4 {
        let p = car.wheelPosition(i)
        map.append(g(SIMD3(p.x,-0.42-Float(i)*0.001,p.z)))
        map.append(g(SIMD3(p.x,-0.39,p.z), 0.34))
        map.append(g(SIMD3(p.x,-0.18,p.z)))
    }
    map.append(g(SIMD3(0,-0.406,0)))
    for i in 0..<7 { map.append(g(car.bumper + SIMD3(Float(i)*0.001,0.08,0))) }
    map.append(g(car.bumper + SIMD3(0,0.15,0)))
    map.append(g(car.bumper + SIMD3(0.09,0.08,0)))
    // A sparse local neighbourhood embedded in a 300k-point live buffer.
    map.append(contentsOf: repeatElement(g(SIMD3(3,-0.4,4)), count: 300000-map.count))
    let b = map.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
    let first = queue.makeCommandBuffer()!, second = queue.makeCommandBuffer()!
    let pending = DispatchGroup()
    pending.enter()
    precondition(gpu.encodeProbes(commandBuffer: first, gaussians: b, count: map.count, car: car) { result in
        precondition(result.obstacles == 7 && result.wheelMM.x == -420 && result.probeHeading == SIMD2(0,1))
        pending.leave()
    })
    pending.enter()
    precondition(gpu.encodeProbes(commandBuffer: second, gaussians: b, count: 0, car: car) { result in
        precondition(result.obstacles == 0 && result.wheelMM.x == PlaygroundContacts.missing)
        pending.leave()
    })
    precondition(!gpu.encodeProbes(commandBuffer: first, gaussians: b, count: 0, car: car) { _ in
        preconditionFailure("Both staging slots were reserved")
    })
    second.commit(); first.commit()
    precondition(pending.wait(timeout: .now()+5) == .success)
    // Identical measured map. Only the enlarged wheels can reach the raised pads and wall.
    var footprintMap = [GaussianParams]()
    var scaled = PlaygroundCarController()
    scaled.drop(at: SIMD3(0,-0.20,0), heading: 0)
    scaled.setScale(2)
    for i in 0..<4 {
        let p = scaled.wheelPosition(i)
        footprintMap.append(g(SIMD3(p.x,0.060,p.z)))
    }
    for i in 0..<7 { footprintMap.append(g(SIMD3(Float(i)*0.002,0.12,0.145))) }
    let footprint = footprintMap.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
    for size: Float in [0.6, 2] {
        scaled.setScale(size)
        let cb = queue.makeCommandBuffer()!, ready = DispatchSemaphore(value: 0)
        precondition(gpu.encodeProbes(commandBuffer: cb, gaussians: footprint, count: footprintMap.count, car: scaled) { result in
            let expectedHeight: Int32 = size == 2 ? 60 : PlaygroundContacts.missing
            precondition(result.wheelMM == SIMD4(repeating: expectedHeight))
            precondition(result.obstacles == (size == 2 ? 7 : 0))
            ready.signal()
        })
        cb.commit()
        precondition(ready.wait(timeout: .now()+5) == .success)
    }
    print("Same measured geometry at 0.6× / 2×: coherent scaled wheel contacts and 0 / 7 bumper hits.")
    var times: [Double] = []
    for _ in 0..<20 {
        let cb = queue.makeCommandBuffer()!
        let semaphore = DispatchSemaphore(value: 0)
        precondition(gpu.encodeProbes(commandBuffer: cb,gaussians: b,count: map.count,car: car) { contacts in
            precondition(contacts.wheelMM == SIMD4(-420,-421,-422,-423))
            precondition(contacts.centerMM == -406 && contacts.obstacles == 7)
            semaphore.signal()
        })
        cb.commit()
        precondition(semaphore.wait(timeout: .now()+5) == .success)
        times.append(1000*(cb.gpuEndTime-cb.gpuStartTime))
    }
    let sorted = times.dropFirst(4).sorted()
    print(String(format: "Actual %@, 300k probes, sparse neighbourhood, median %.3f ms p90 %.3f ms.",
                 device.name, sorted[sorted.count/2], sorted[Int(Double(sorted.count-1)*0.9)]))
}
