import simd

struct PlaygroundMeshVertex {
    let localPart: SIMD4<Float>
    let normalEmission: SIMD4<Float>
    let albedo: SIMD4<Float>
}

/// Geometry in metres. The first two triangles form the separately blended contact shadow.
enum PlaygroundCarMesh {
    static func make() -> [PlaygroundMeshVertex] {
        typealias V = SIMD3<Float>
        var mesh: [PlaygroundMeshVertex] = []
        func face(_ a: V, _ b: V, _ c: V, _ d: V, color: V, emission: Float = 0, part: Int = 0) {
            let n = simd_normalize(simd_cross(b-a, c-a))
            for p in [a,b,c,a,c,d] {
                mesh.append(.init(localPart: SIMD4(p, Float(part)), normalEmission: SIMD4(n, emission),
                                  albedo: SIMD4(color,1)))
            }
        }
        func cube(_ center: V, _ size: V, _ color: V, emission: Float = 0, part: Int = 0) {
            let h = size*0.5
            func p(_ x: Float,_ y: Float,_ z: Float) -> V { center + SIMD3(x*h.x,y*h.y,z*h.z) }
            face(p(-1,1,-1),p(-1,1,1),p(1,1,1),p(1,1,-1),color:color,emission:emission,part:part)
            face(p(-1,-1,-1),p(1,-1,-1),p(1,-1,1),p(-1,-1,1),color:color,emission:emission,part:part)
            face(p(-1,-1,1),p(1,-1,1),p(1,1,1),p(-1,1,1),color:color,emission:emission,part:part)
            face(p(1,-1,-1),p(-1,-1,-1),p(-1,1,-1),p(1,1,-1),color:color,emission:emission,part:part)
            face(p(1,-1,1),p(1,-1,-1),p(1,1,-1),p(1,1,1),color:color,emission:emission,part:part)
            face(p(-1,-1,-1),p(-1,-1,1),p(-1,1,1),p(-1,1,-1),color:color,emission:emission,part:part)
        }
        let ink = V(0.045,0.054,0.060), glass = V(0.055,0.16,0.20)
        let paint = V(0.78,0.95,0.20), alloy = V(0.47,0.51,0.50)
        face(V(-0.052,0,-0.073),V(-0.052,0,0.073),V(0.052,0,0.073),V(0.052,0,-0.073),color:.zero,part:5)
        cube(V(0,0.018,0),V(0.062,0.013,0.111), ink)
        cube(V(0,0.026,0),V(0.066,0.012,0.105), paint)
        cube(V(0,0.021,0.056),V(0.061,0.008,0.006), ink)
        cube(V(0,0.021,-0.056),V(0.061,0.008,0.006), ink)
        // Continuous glazing tapers from its sill to the roof, with a low bonnet at the nose.
        let lf = V(0.028,0.032,0.031), rf = V(-0.028,0.032,0.031)
        let lr = V(0.028,0.032,-0.039), rr = V(-0.028,0.032,-0.039)
        let tf = V(0.023,0.049,0.011), uf = V(-0.023,0.049,0.011)
        let tr = V(0.023,0.049,-0.029), ur = V(-0.023,0.049,-0.029)
        face(rf,lf,tf,uf,color:glass); face(lr,rr,ur,tr,color:glass)
        face(lf,lr,tr,tf,color:glass); face(rr,rf,uf,ur,color:glass)
        face(uf,tf,tr,ur,color:paint)
        cube(V(0,0.050,-0.008),V(0.035,0.003,0.031),ink)
        for x: Float in [-0.022,0.022] {
            cube(V(x,0.028,0.053),V(0.015,0.004,0.003),V(0.92,1,0.85),emission:0.75)
            cube(V(x,0.028,-0.053),V(0.014,0.004,0.003),V(1,0.12,0.035),emission:0.7)
        }
        for (i,offset) in PlaygroundCarController.offsets.enumerated() {
            let axle = V(offset.x,PlaygroundCarController.tireRadius,offset.y)
            let side: Float = offset.x > 0 ? 1 : -1
            let width: Float = 0.006
            for j in 0..<16 {
                let a = Float(j) * .pi / 8, b = Float(j+1) * .pi / 8
                func pt(_ theta: Float, _ x: Float, _ radius: Float) -> V {
                    axle + V(x, radius*cos(theta), radius*sin(theta))
                }
                let r = PlaygroundCarController.tireRadius
                face(pt(a,-width,r),pt(b,-width,r),pt(b,width,r),pt(a,width,r),color:ink,part:i+1)
                for end: Float in [-width,width] {
                    let hub = axle + V(end,0,0)
                    let ta = pt(a,end,r), tb = pt(b,end,r)
                    let normal = V(end>0 ? 1 : -1,0,0)
                    for p in [hub,ta,tb] {
                        mesh.append(.init(localPart:SIMD4(p,Float(i+1)), normalEmission:SIMD4(normal,0),
                                          albedo:SIMD4(ink,1)))
                    }
                }
            }
            cube(axle+V(side*(width+0.001),0,0),V(0.002,0.015,0.004),alloy,part:i+1)
            cube(axle+V(side*(width+0.001),0,0),V(0.002,0.004,0.015),alloy,part:i+1)
        }
        return mesh
    }
}
