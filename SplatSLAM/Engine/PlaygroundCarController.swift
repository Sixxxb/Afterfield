import CoreGraphics
import simd

/// Axle order: front-left, front-right, rear-left, rear-right. World Y is up, the local nose is +Z.
struct PlaygroundContacts {
    static let missing: Int32 = -100000
    var wheelMM: SIMD4<Int32>
    var centerMM: Int32
    var obstacles: Int32
    var probeHeading: SIMD2<Float>? = nil // World XZ direction in which the bumper was sampled.
}

/// A top-down driving compass built from the displayed camera axes, including sensor rotation.
/// Projecting both axes keeps the compass defined when the phone looks straight down or rolls.
struct PlaygroundGroundAxes {
    let right: SIMD2<Float>
    var up: SIMD2<Float> { SIMD2(right.y, -right.x) }

    init?(cameraToWorld: simd_float3x3, screenToSensor t: CGAffineTransform, rayScale: SIMD2<Float>) {
        // The affine columns are d(sensor UV)/d(screen UV). A stick's positive y points up.
        let screenRight = cameraToWorld * SIMD3(Float(t.a) * rayScale.x, Float(t.b) * rayScale.y, 0)
        let screenUp = cameraToWorld * SIMD3(-Float(t.c) * rayScale.x, -Float(t.d) * rayScale.y, 0)
        guard simd_length_squared(screenRight) > 1e-8, simd_length_squared(screenUp) > 1e-8 else { return nil }
        let r = simd_normalize(screenRight), u = simd_normalize(screenUp)
        let horizontal = SIMD2(r.x - u.z, r.z + u.x)
        // Looking straight up has no ground-facing compass. Keep the last valid orientation.
        guard simd_length_squared(horizontal) > 0.005 else { return nil }
        right = simd_normalize(horizontal)
    }

    func direction(for stick: SIMD2<Float>) -> SIMD2<Float> {
        right * stick.x + up * stick.y
    }
}

struct PlaygroundCarController {
    static let axleX: Float = 0.035
    static let axleZ: Float = 0.039
    static let tireRadius: Float = 0.014
    static let stepHeight: Float = 0.045
    static let offsets = [SIMD2(axleX, axleZ), SIMD2(-axleX, axleZ),
                          SIMD2(axleX, -axleZ), SIMD2(-axleX, -axleZ)]
    private(set) var position = SIMD3<Float>.zero // centre of the wheel contact plane
    private(set) var scale: Float = 1
    private(set) var yaw: Float = 0
    private(set) var isPlaced = false
    private(set) var grounded = false
    private(set) var speed: Float = 0
    private(set) var spin = SIMD4<Float>.zero
    private(set) var steeringAngle: Float = 0
    private(set) var impact: Float = 0
    private(set) var shadowHeight: Float?
    private var vertical: Float = 0
    private var pitch: Float = 0
    private var roll: Float = 0
    private var bounceCooldown: Float = 0
    private var haveTerrain = false
    private var probeSign: Float = 1

    var forward: SIMD3<Float> { SIMD3(sin(yaw), 0, cos(yaw)) }
    var left: SIMD3<Float> { SIMD3(cos(yaw), 0, -sin(yaw)) }
    var bodyRotation: simd_quatf {
        simd_quatf(angle: yaw, axis: SIMD3(0, 1, 0)) *
        simd_quatf(angle: -pitch, axis: SIMD3(1, 0, 0)) *
        simd_quatf(angle: roll + 0.045 * impact, axis: SIMD3(0, 0, 1))
    }

    func wheelPosition(_ index: Int) -> SIMD3<Float> {
        let p = Self.offsets[index] * scale
        return position + left * p.x + forward * p.y
    }

    var bumperHeading: SIMD2<Float> { SIMD2(forward.x, forward.z) * probeSign }
    var bumper: SIMD3<Float> { position + forward * (0.071 * scale * probeSign) }

    /// OpenCV camera, facing the road. Terrain pitch and roll are damped for the driver.
    var cockpitTransform: simd_float4x4 {
        let ride = simd_quatf(angle: yaw, axis: SIMD3(0,1,0)) *
                   simd_quatf(angle: -pitch * 0.75, axis: SIMD3(1,0,0)) *
                   simd_quatf(angle: roll * 0.45, axis: SIMD3(0,0,1))
        let eye = position + ride.act(SIMD3(0,0.063,0.018) * scale)
        let right = ride.act(SIMD3(-1,0,0))
        let look = ride.act(simd_normalize(SIMD3<Float>(0,-0.115,1)))
        return simd_float4x4(SIMD4(right,0), SIMD4(simd_cross(look,right),0), SIMD4(look,0), SIMD4(eye,1))
    }

    mutating func setScale(_ newScale: Float) {
        guard newScale.isFinite else { return }
        let clamped = min(2, max(0.6, newScale))
        guard clamped != scale else { return }
        scale = clamped
        haveTerrain = false // Drop old-radius probe results before settling at the same contact point.
    }

    mutating func drop(at surface: SIMD3<Float>, heading: Float) {
        guard surface.x.isFinite, surface.y.isFinite, surface.z.isFinite, heading.isFinite else { return }
        let currentScale = scale
        self = Self()
        scale = currentScale
        position = surface + SIMD3(0, 0.20 * scale, 0)
        yaw = heading
        isPlaced = true
    }

    mutating func boost() {
        guard isPlaced && grounded else { return }
        vertical = 0.8
        speed += speed < 0 ? -0.12 : 0.12
        grounded = false
    }

    /// External view uses world XZ direction. Cockpit uses right steer and forward/reverse. Zero brakes.
    mutating func step(deltaTime: Float, drive: SIMD2<Float>, contacts: PlaygroundContacts?, cockpit: Bool = false) {
        guard isPlaced, deltaTime.isFinite, deltaTime > 0, drive.x.isFinite, drive.y.isFinite else { return }
        if contacts != nil { haveTerrain = true }
        guard haveTerrain else { return } // first query is asynchronous; keep the drop point until it arrives
        let dt = min(deltaTime, 1.0/15)
        let ground = support(contacts)
        if let center = contacts?.centerMM, center != PlaygroundContacts.missing {
            shadowHeight = Float(center)*0.001
        } else { shadowHeight = ground?.height }
        let response = 1-exp(-14*dt)
        let groundedLast = grounded
        if let ground {
            pitch += response*(ground.pitch-pitch)
            roll += response*(ground.roll-roll)
        } else {
            pitch *= 1-response*0.3
            roll *= 1-response*0.3
        }
        let stickLength = min(1, simd_length(drive))
        let effort = max(0, (stickLength - 0.08) / 0.92)
        let topSpeed: Float = 0.52
        let turnRate = (5.8 - 1.5 * min(1, abs(speed) / topSpeed)) * (groundedLast ? 1 : 0.22)
        let turn: Float, wheelDeflection: Float
        var targetSpeed: Float
        if cockpit {
            // Camera follows the chassis. Horizontal stick controls turn rate, vertical sets speed.
            let steering = Self.axisInput(drive.x), pedal = Self.axisInput(drive.y)
            let motionSign: Float = speed < -0.035 || (abs(speed) <= 0.035 && pedal < 0) ? -1 : 1
            turn = -steering * motionSign * dt * turnRate * 0.55
            wheelDeflection = steering * 0.48
            targetSpeed = pedal * (pedal >= 0 ? topSpeed : 0.27)
            if bounceCooldown == 0 && abs(speed) > 0.04 {
                probeSign = speed < 0 ? -1 : 1
            } else if pedal != 0 {
                probeSign = pedal < 0 ? -1 : 1
            }
        } else {
            let desiredYaw = effort > 0 ? atan2(drive.x, drive.y) : yaw
            let error = atan2(sin(desiredYaw - yaw), cos(desiredYaw - yaw))
            turn = max(-turnRate * dt, min(turnRate * dt, error * (1 - exp(-11 * dt))))
            wheelDeflection = max(-0.48, min(0.48, -error))
            // Brake into tight turns, pointing the chassis before pulling away.
            let alignment = max(0, cos(error - turn))
            targetSpeed = topSpeed * effort * alignment * alignment
            probeSign = 1
        }
        yaw = (yaw + turn).truncatingRemainder(dividingBy: 2 * Float.pi)
        steeringAngle += response * (wheelDeflection - steeringAngle)
        bounceCooldown = max(0, bounceCooldown - dt)
        impact = max(0, impact - dt * 7)
        let queryHeading = bumperHeading
        if let contacts, contacts.obstacles >= 6, simd_dot(contacts.probeHeading ?? queryHeading, queryHeading) > 0.8 {
            if targetSpeed * probeSign > 0 { targetSpeed = 0 }
            if speed * probeSign > 0.025 && bounceCooldown == 0 {
                speed *= -0.55
                impact = 1
                bounceCooldown = 0.18
            }
        }
        if bounceCooldown > 0 && speed * probeSign < 0 {
            speed *= exp(-6 * dt)
        } else {
            let braking = speed * targetSpeed < 0 || abs(targetSpeed) < abs(speed)
            let rate: Float = braking ? 2.1 : (groundedLast ? 1.3 : 0.14)
            speed += min(rate * dt, max(-rate * dt, targetSpeed - speed))
        }
        position += forward * (speed*dt)
        for i in 0..<4 {
            let path = speed*dt - turn*Self.offsets[i].x*scale
            spin[i] = (spin[i]+path/(Self.tireRadius*scale)).truncatingRemainder(dividingBy: 2*Float.pi)
        }
        vertical = max(-5, vertical-3.2*dt)
        let nextY = position.y + vertical*dt
        if let ground, vertical <= 0, nextY <= ground.height || (groundedLast && position.y-ground.height < 0.016*scale),
           ground.height <= position.y + Self.stepHeight*scale + 0.002 {
            position.y = ground.height
            let rebound = groundedLast || vertical > -0.7 ? 0 : -vertical*0.17
            vertical = rebound
            grounded = rebound == 0
        } else {
            position.y = nextY
            grounded = false
        }
    }

    private static func axisInput(_ value: Float) -> Float {
        let amplitude = max(0, (min(1, abs(value)) - 0.08) / 0.92)
        return value < 0 ? -amplitude : amplitude
    }

    private func support(_ contacts: PlaygroundContacts?) -> (height: Float, pitch: Float, roll: Float)? {
        guard let wheels = contacts?.wheelMM else { return nil }
        // A single elevated return can come from a cup or another narrow object. Prefer the
        // most wheel contacts on one traversable band. With two wheels on each level, keep the ledge.
        let bandMM = Int32((80 * scale).rounded())
        var top = PlaygroundContacts.missing, votes = 0
        for i in 0..<4 where wheels[i] != PlaygroundContacts.missing {
            let candidate = wheels[i]
            var n = 0
            for j in 0..<4 where wheels[j] != PlaygroundContacts.missing && wheels[j] <= candidate && wheels[j] >= candidate-bandMM { n += 1 }
            if n > votes || (n == votes && candidate > top) { top = candidate; votes = n }
        }
        guard votes > 0 else { return nil } // centre alone cannot suspend four wheels
        var sum: Float = 0, n: Float = 0
        var front: Float = 0, rear: Float = 0, lhs: Float = 0, rhs: Float = 0
        var nFront: Float = 0, nRear: Float = 0, nLeft: Float = 0, nRight: Float = 0
        for i in 0..<4 where wheels[i] <= top && wheels[i] >= top-bandMM && wheels[i] != PlaygroundContacts.missing {
            let h = Float(wheels[i])*0.001
            sum += h; n += 1
            if i < 2 { front += h; nFront += 1 } else { rear += h; nRear += 1 }
            if i == 0 || i == 2 { lhs += h; nLeft += 1 } else { rhs += h; nRight += 1 }
        }
        let p = nFront*nRear > 0 ? atan2(front/nFront - rear/nRear, Self.axleZ*2*scale) : pitch
        let r = nLeft*nRight > 0 ? atan2(lhs/nLeft - rhs/nRight, Self.axleX*2*scale) : roll
        return (sum/n, min(0.72, max(-0.72, p)), min(0.72, max(-0.72, r)))
    }
}
