#include "MetalCommon.h"

// The display list is sorted back to front. Reversing its indices visits the same projected
// splats front to back and gives every pixel an ordered alpha quantile without a second sort.
struct PlayEWAVertex {
    float4 position [[position]];
    float2 local;
    float3 shape [[flat]];
};

vertex PlayEWAVertex play_depth_ewa_vertex(uint vertexID [[vertex_id]], uint instanceID [[instance_id]],
        device const DisplaySplat* splats [[buffer(0)]], device const uint* order [[buffer(1)]],
        constant uint& count [[buffer(2)]]) {
    DisplaySplat s = splats[order[count - 1u - instanceID]];
    float x = (vertexID & 1u) ? 1.0f : -1.0f, y = (vertexID & 2u) ? 1.0f : -1.0f;
    PlayEWAVertex out;
    out.position = float4(s.bbox.x + x*s.h0.x + y*s.h0.z, s.bbox.y + x*s.h0.y + y*s.h0.w, 0, 1);
    out.local = float2(x, y);
    out.shape = float3(s.bbox.z, s.bbox.w, s.h1.x);
    return out;
}

struct PlaySurfelVertex {
    float4 position [[position]];
    float4 h0 [[flat]];
    float4 h1 [[flat]];
    float4 h2 [[flat]];
};

vertex PlaySurfelVertex play_depth_surfel_vertex(uint vertexID [[vertex_id]], uint instanceID [[instance_id]],
        device const DisplaySplat* splats [[buffer(0)]], device const uint* order [[buffer(1)]],
        constant uint& count [[buffer(2)]]) {
    DisplaySplat s = splats[order[count - 1u - instanceID]];
    float x = (vertexID & 1u) ? 1.0f : -1.0f, y = (vertexID & 2u) ? 1.0f : -1.0f;
    PlaySurfelVertex out;
    out.position = float4(s.bbox.x + x*s.bbox.z, s.bbox.y + y*s.bbox.w, 0, 1);
    out.h0 = s.h0; out.h1 = s.h1; out.h2 = s.h2;
    return out;
}

struct PlayDepthPixel {
    float depth [[color(0), raster_order_group(0)]];
    float2 sums [[color(1), raster_order_group(0)]]; // coverage, sum(T * alpha * z)
};

static inline PlayDepthPixel play_hit(PlayDepthPixel pixel, float alpha, float z) {
    if (alpha < 1.0f/255.0f || pixel.sums.x > 0.5f) discard_fragment();
    float w = (1.0f - pixel.sums.x) * alpha;
    pixel.sums += float2(w, w*z);
    if (pixel.sums.x > 0.5f) pixel.depth = z;
    else if (pixel.sums.x > 0.1f) pixel.depth = pixel.sums.y / pixel.sums.x;
    return pixel;
}

fragment PlayDepthPixel play_depth_ewa_fragment(PlayEWAVertex in [[stage_in]], PlayDepthPixel prev) {
    float r2 = dot(in.local, in.local);
    if (r2 > 1.0f) discard_fragment();
    return play_hit(prev, min(0.99f, in.shape.z*exp(-0.5f*in.shape.x*r2)), in.shape.y);
}

fragment PlayDepthPixel play_depth_surfel_fragment(PlaySurfelVertex in [[stage_in]], PlayDepthPixel prev,
                                                     constant float& nearZ [[buffer(0)]]) {
    float x = in.position.x - 0.5f, y = in.position.y - 0.5f;
    float dx = x - in.h0.z/in.h2.z, dy = y - in.h1.z/in.h2.z;
    float screen = (dx*dx + dy*dy) * SP_LP_INV_VAR;
    float3 a = float3(x*in.h2.x-in.h0.x, x*in.h2.y-in.h0.y, x*in.h2.z-in.h0.z);
    float3 b = float3(y*in.h2.x-in.h1.x, y*in.h2.y-in.h1.y, y*in.h2.z-in.h1.z);
    float3 hit = cross(a, b);
    float obj = 1.0e20f, z = in.h2.z;
    if (fabs(hit.z) > 1.0e-7f) {
        float u = hit.x/hit.z, v = hit.y/hit.z;
        z = in.h2.x*u + in.h2.y*v + in.h2.z;
        if (z > nearZ) obj = u*u + v*v;
    }
    float rho = min(obj, screen);
    if (rho > in.h1.w) discard_fragment();
    return play_hit(prev, min(0.99f, in.h2.w*exp(-0.5f*rho)), obj <= screen ? z : in.h2.z);
}

struct PlayProbeResult {
    atomic_int groundMM[5]; // FL, FR, RL, RR, chassis centre; signed even below the AR origin
    atomic_uint obstacles;
};

kernel void probeSplatSurface(device const GaussianParams* map [[buffer(0)]],
        constant float4* probes [[buffer(1)]], device PlayProbeResult& result [[buffer(2)]],
        constant uint& count [[buffer(3)]], uint id [[thread_position_in_grid]]) {
    float4 p = id < count ? map[id].posOpacity : float4(0.0f);
    float4 center = probes[4];
    float4 limits = probes[6]; // scaled horizontal bound, traversable height and roof height
    // One position/opacity load per point. Reject entire SIMD groups outside the vehicle.
    bool local = id < count && p.w >= -0.6190392f && p.y > -99.999f &&
        p.y <= center.y + limits.z && fabs(p.x-center.x) < limits.x && fabs(p.z-center.z) < limits.x;
    if (simd_sum(local ? 1u : 0u) == 0u) return;
    for (uint i = 0; i < 5; ++i) {
        float x = p.x-probes[i].x, z = p.z-probes[i].z;
        bool support = local && p.y <= center.y + limits.y && x*x+z*z <= probes[i].w;
        float mm = simd_max(support ? floor(p.y*1000.0f+0.5f) : -100000.0f);
        if (simd_is_first() && mm > -100000.0f)
            atomic_fetch_max_explicit(&result.groundMM[i], int(mm), memory_order_relaxed);
    }
    float x = p.x-probes[5].x, z = p.z-probes[5].z;
    uint hits = simd_sum(local && p.y > center.y + limits.y && x*x+z*z <= probes[5].w ? 1u : 0u);
    if (simd_is_first() && hits) atomic_fetch_add_explicit(&result.obstacles, hits, memory_order_relaxed);
}

struct PlayMeshVertex { float4 localPart; float4 normalEmission; float4 albedo; };
struct PlayCarUniforms { float4 centerSteer; float4 rotation; float4 spin; float4 shadow; };
struct PlayCarVertex {
    float4 position [[position]];
    float4 rgbDepth;
    float2 shadowUV;
    float shadowAlpha [[flat]];
};

static inline float3 play_rotate(float4 q, float3 v) {
    float3 axis = float3(q.x, q.y, q.z);
    float3 t = cross(axis, v)*2.0f;
    return v + q.w*t + cross(axis, t);
}
static inline float3 play_wheel_rotate(float3 v, float spin, float steer) {
    float y = cos(spin)*v.y - sin(spin)*v.z, z = sin(spin)*v.y + cos(spin)*v.z;
    return float3(cos(steer)*v.x+sin(steer)*z, y, -sin(steer)*v.x+cos(steer)*z);
}
vertex PlayCarVertex play_car_vertex(uint id [[vertex_id]], device const PlayMeshVertex* mesh [[buffer(0)]],
        constant DisplayCamera& cam [[buffer(1)]], constant PlayCarUniforms& car [[buffer(2)]]) {
    PlayMeshVertex v = mesh[id];
    uint part = uint(v.localPart.w);
    float3 local = float3(v.localPart.x,v.localPart.y,v.localPart.z);
    float3 normal = float3(v.normalEmission.x,v.normalEmission.y,v.normalEmission.z);
    if (part >= 1u && part <= 4u) {
        uint wheel = part-1u;
        float3 pivot = float3((wheel&1u) ? -0.035f : 0.035f,0.014f,wheel<2u ? 0.039f : -0.039f);
        float s = wheel==0u ? car.spin.x : (wheel==1u ? car.spin.y : (wheel==2u ? car.spin.z : car.spin.w));
        float steering = wheel<2u ? -car.centerSteer.w : 0.0f;
        local = pivot + play_wheel_rotate(local-pivot,s,steering);
        normal = play_wheel_rotate(normal,s,steering);
    }
    float3 world = float3(car.centerSteer.x,car.centerSteer.y,car.centerSteer.z)+play_rotate(car.rotation,local * car.shadow.z);
    normal = play_rotate(car.rotation,normal);
    if (part == 5u) world.y += car.shadow.x - car.centerSteer.y + 0.001f;
    float3 view = sp_xform(cam.row0,cam.row1,cam.row2,world);
    float w = float(cam.targetSize.x), h = float(cam.targetSize.y), z = view.z;
    PlayCarVertex out;
    out.position = float4(2.0f*(cam.intrinsics.x*view.x+(cam.intrinsics.z+0.5f)*z)/w-z,
                          z-2.0f*(cam.intrinsics.y*view.y+(cam.intrinsics.w+0.5f)*z)/h,
                          cam.farZ*(z-cam.nearZ)/(cam.farZ-cam.nearZ), z);
    float3 viewNormal = sp_rotate(cam.row0,cam.row1,cam.row2,normal);
    float rim = 1.0f - saturate(dot(viewNormal,normalize(-view)));
    float diffuse = max(0.0f,dot(normal,float3(-0.36f,0.84f,0.40f)));
    float light = 0.34f+0.66f*diffuse+0.20f*rim*rim+v.normalEmission.w;
    out.rgbDepth = float4(v.albedo.x*light,v.albedo.y*light,v.albedo.z*light,z);
    out.shadowUV = float2(local.x/0.052f,local.z/0.073f);
    out.shadowAlpha = part == 5u ? car.shadow.y : -1.0f;
    return out;
}

fragment float4 play_car_fragment(PlayCarVertex in [[stage_in]], texture2d<float,access::read> scene [[texture(0)]]) {
    uint2 pixel = uint2(uint(in.position.x),uint(in.position.y));
    if (in.rgbDepth.w > scene.read(pixel).r + 0.015f) discard_fragment();
    if (in.shadowAlpha >= 0.0f) {
        float fog = saturate(1.0f-dot(in.shadowUV,in.shadowUV));
        return float4(0.0f,0.0f,0.0f,in.shadowAlpha*fog*fog);
    }
    return float4(in.rgbDepth.x,in.rgbDepth.y,in.rgbDepth.z,1.0f);
}
