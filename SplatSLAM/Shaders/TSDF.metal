// TSDF.metal — voxel-hashed TSDF fusion of the keyframe LiDAR depth (v4.0).
//
// Division of labour in v4.0: the TSDF is the geometry consensus, 3DGS keeps the appearance. Gaussians whose
// centre lies in well-observed fused free space (several LiDAR frames agree there is nothing there) are
// removed; seeding and the depth targets stay on the keyframe's own LiDAR (seeding on the fused surface cost
// 0.8-1.2 dB in the simulator ablations). Layout (Niessner et al. 2013, KinectFusion update):
//   keys[slot]   32-bit block key (10 bits per axis), SP_TSDF_EMPTY when free      (open addressing, linear probing)
//   vals[slot]   block index into the pool, SP_TSDF_FULL when the pool was full
//   coords[b]    block coordinate (int4)
//   voxels[b*512 + (z*8 + y)*8 + x]   half2 (tsdf in [-1, 1] = signed distance / mu, observation weight)
// Per depth frame: tsdf_edges -> tsdf_weights (prefilter) -> tsdf_alloc -> tsdf_touch -> tsdf_dispatch_args
// -> tsdf_integrate (one threadgroup of 512 threads per touched block, indirect dispatch). At every prune:
// tsdf_carve. The simulator (Tools/sim/splatsim.cpp, struct TSDF / tsdfIntegrate, --tsdf-seed 0) is the reference.
#include "MetalCommon.h"

static inline uint sp_tsdf_hash(uint key, uint mask) {
    uint h = key * 0x9E3779B1u;
    h ^= h >> 16u;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13u;
    return h & mask;
}

static inline bool sp_tsdf_in_range(int3 b) {
    return b.x >= -512 && b.x < 512 && b.y >= -512 && b.y < 512 && b.z >= -512 && b.z < 512;
}

static inline uint sp_tsdf_key(int3 b) {
    return uint(b.x + 512) | (uint(b.y + 512) << 10u) | (uint(b.z + 512) << 20u);
}

static inline int3 sp_floor_div8(int3 v) { return int3(floor(float3(v) * 0.125f)); }

// read-only lookup: block index, or SP_TSDF_EMPTY
static inline uint sp_tsdf_find(device const uint* keys, device const uint* vals, uint mask, int3 b) {
    if (!sp_tsdf_in_range(b)) return SP_TSDF_EMPTY;
    uint key = sp_tsdf_key(b);
    uint slot = sp_tsdf_hash(key, mask);
    for (uint i = 0u; i < SP_TSDF_PROBES; ++i) {
        uint k = keys[slot];
        if (k == key) {
            uint v = vals[slot];
            return v < SP_TSDF_FULL ? v : SP_TSDF_EMPTY;
        }
        if (k == SP_TSDF_EMPTY) return SP_TSDF_EMPTY;
        slot = (slot + 1u) & mask;
    }
    return SP_TSDF_EMPTY;
}

// insert a block key; the thread that inserts it takes the next block of the pool
static inline void sp_tsdf_insert(device atomic_uint* keys, device uint* vals, device int4* coords,
                                  device atomic_uint* counters, uint mask, uint maxBlocks, int3 b) {
    if (!sp_tsdf_in_range(b)) return;
    uint key = sp_tsdf_key(b);
    uint slot = sp_tsdf_hash(key, mask);
    for (uint i = 0u; i < SP_TSDF_PROBES; ++i) {
        for (uint attempt = 0u; attempt < 8u; ++attempt) {
            uint cur = atomic_load_explicit(&keys[slot], memory_order_relaxed);
            if (cur == key) return;
            if (cur != SP_TSDF_EMPTY) break;                       // taken by another block: next slot
            uint expected = SP_TSDF_EMPTY;
            if (atomic_compare_exchange_weak_explicit(&keys[slot], &expected, key,
                                                      memory_order_relaxed, memory_order_relaxed)) {
                uint bi = atomic_fetch_add_explicit(&counters[SP_TSDF_COUNT_BLOCKS], 1u, memory_order_relaxed);
                if (bi < maxBlocks) {
                    vals[slot] = bi;
                    coords[bi] = int4(b.x, b.y, b.z, 0);
                } else {
                    vals[slot] = SP_TSDF_FULL;
                    atomic_fetch_add_explicit(&counters[SP_TSDF_COUNT_OVERFLOW], 1u, memory_order_relaxed);
                }
                return;
            }
            if (expected == key) return;
            // spurious failure (expected still empty) or lost the race to another key: look again
        }
        slot = (slot + 1u) & mask;
    }
    atomic_fetch_add_explicit(&counters[SP_TSDF_COUNT_OVERFLOW], 1u, memory_order_relaxed);
}

static inline bool sp_tsdf_voxel(device const uint* keys, device const uint* vals, device const half2* voxels,
                                 uint mask, int3 v, thread float& t, thread float& w) {
    int3 b = sp_floor_div8(v);
    uint bi = sp_tsdf_find(keys, vals, mask, b);
    if (bi == SP_TSDF_EMPTY) return false;
    int3 l = v - b * 8;
    half2 tw = voxels[bi * 512u + uint((l.z * 8 + l.y) * 8 + l.x)];
    t = float(tw.x);
    w = float(tw.y);
    return w > 0.0f;
}

// trilinear sample over the observed voxels among the 8 neighbours (renormalised); false when they carry
// less than half of the interpolation weight
static inline bool sp_tsdf_sample(device const uint* keys, device const uint* vals, device const half2* voxels,
                                  uint mask, float voxel, float3 p, thread float& t, thread float& w) {
    float3 f = p / voxel - 0.5f;
    float3 f0 = floor(f);
    int3 v0 = int3(f0);
    float3 a = f - f0;
    float tt = 0.0f, ww = 0.0f, cs = 0.0f;
    for (int k = 0; k < 8; ++k) {
        int3 o = int3(k & 1, (k >> 1) & 1, k >> 2);
        float vt, vw;
        if (!sp_tsdf_voxel(keys, vals, voxels, mask, v0 + o, vt, vw)) continue;
        float c = (o.x != 0 ? a.x : 1.0f - a.x) * (o.y != 0 ? a.y : 1.0f - a.y) * (o.z != 0 ? a.z : 1.0f - a.z);
        tt += c * vt;
        ww += c * vw;
        cs += c;
    }
    if (cs < 0.5f) return false;
    t = tt / cs;
    w = ww / cs;
    return true;
}

// ---------------------------------------------------------------- per depth frame

// Depth edges and the flying pixels on them (not slanted surfaces): along x and y, a jump between the two
// neighbours larger than edgeJump + 10% of the depth, or a bend (second difference) larger than 3 cm + 3%.
kernel void tsdf_edges(device const float* depth   [[buffer(0)]],
                       device uchar* edge          [[buffer(1)]],
                       constant TSDFParams& tp     [[buffer(2)]],
                       uint2 gid [[thread_position_in_grid]])
{
    uint W = tp.depthSize.x, H = tp.depthSize.y;
    if (gid.x >= W || gid.y >= H) return;
    float d = depth[gid.y * W + gid.x];
    uchar e = 0;
    if (d > tp.minDepth && d < tp.maxDepth) {
        for (uint axis = 0u; axis < 2u; ++axis) {
            int2 o = axis == 0u ? int2(1, 0) : int2(0, 1);
            int2 p0 = int2(gid) - o, p1 = int2(gid) + o;
            if (p0.x < 0 || p0.y < 0 || p1.x >= int(W) || p1.y >= int(H)) continue;
            float a = depth[uint(p0.y) * W + uint(p0.x)];
            float b = depth[uint(p1.y) * W + uint(p1.x)];
            if (!(a > 0.0f) || !(b > 0.0f)) continue;
            if (fabs(b - a) > tp.edgeJump + 0.1f * d || fabs(a + b - 2.0f * d) > 0.03f + 0.03f * d) e = 1;
        }
    }
    edge[gid.y * W + gid.x] = e;
}

// observation weight per LiDAR pixel: confidence weight, 0 out of range or within 1 pixel of an edge
kernel void tsdf_weights(device const float* depth   [[buffer(0)]],
                         device const uchar* conf    [[buffer(1)]],
                         device const uchar* edge    [[buffer(2)]],
                         device float* weight        [[buffer(3)]],
                         constant TSDFParams& tp     [[buffer(4)]],
                         uint2 gid [[thread_position_in_grid]])
{
    uint W = tp.depthSize.x, H = tp.depthSize.y;
    if (gid.x >= W || gid.y >= H) return;
    uint idx = gid.y * W + gid.x;
    float d = depth[idx];
    float w = 0.0f;
    if (d > tp.minDepth && d < tp.maxDepth) {
        bool nearEdge = false;
        for (int oy = -1; oy <= 1; ++oy)
            for (int ox = -1; ox <= 1; ++ox) {
                int x = int(gid.x) + ox, y = int(gid.y) + oy;
                if (x < 0 || y < 0 || x >= int(W) || y >= int(H)) continue;
                if (edge[uint(y) * W + uint(x)] != 0) nearEdge = true;
            }
        uint c = conf[idx];
        if (!nearEdge) w = c >= 2u ? 1.0f : (c == 1u ? tp.mediumWeight : tp.lowWeight);
    }
    weight[idx] = w;
}

static inline float3 sp_tsdf_point(uint2 px, float d, float4 K, constant TSDFParams& tp) {
    float3 pc = float3((float(px.x) - K.z) / K.x * d, (float(px.y) - K.w) / K.y * d, d);
    return sp_xform(tp.c2w0, tp.c2w1, tp.c2w2, pc);
}

// allocate the blocks around each observed surface point (d - mu, d, d + mu along the ray)
kernel void tsdf_alloc(device const float* depth     [[buffer(0)]],
                       device const float* weight    [[buffer(1)]],
                       device atomic_uint* keys      [[buffer(2)]],
                       device uint* vals             [[buffer(3)]],
                       device int4* coords           [[buffer(4)]],
                       device atomic_uint* counters  [[buffer(5)]],
                       constant TSDFParams& tp       [[buffer(6)]],
                       uint2 gid [[thread_position_in_grid]])
{
    uint W = tp.depthSize.x, H = tp.depthSize.y;
    if (gid.x >= W || gid.y >= H) return;
    uint idx = gid.y * W + gid.x;
    if (!(weight[idx] > 0.0f)) return;
    float d = depth[idx];
    float bs = 8.0f * tp.voxel;
    for (int s = -1; s <= 1; ++s) {
        float3 pw = sp_tsdf_point(gid, d + float(s) * tp.trunc, tp.depthIntrinsics, tp);
        sp_tsdf_insert(keys, vals, coords, counters, tp.hashMask, tp.maxBlocks, int3(floor(pw / bs)));
    }
}

// list each block this frame touches once (blocks are now all allocated)
kernel void tsdf_touch(device const float* depth     [[buffer(0)]],
                       device const float* weight    [[buffer(1)]],
                       device const uint* keys       [[buffer(2)]],
                       device const uint* vals       [[buffer(3)]],
                       device atomic_uint* lastFrame [[buffer(4)]],
                       device uint* touched          [[buffer(5)]],
                       device atomic_uint* counters  [[buffer(6)]],
                       constant TSDFParams& tp       [[buffer(7)]],
                       uint2 gid [[thread_position_in_grid]])
{
    uint W = tp.depthSize.x, H = tp.depthSize.y;
    if (gid.x >= W || gid.y >= H) return;
    uint idx = gid.y * W + gid.x;
    if (!(weight[idx] > 0.0f)) return;
    float d = depth[idx];
    float bs = 8.0f * tp.voxel;
    for (int s = -1; s <= 1; ++s) {
        float3 pw = sp_tsdf_point(gid, d + float(s) * tp.trunc, tp.depthIntrinsics, tp);
        uint bi = sp_tsdf_find(keys, vals, tp.hashMask, int3(floor(pw / bs)));
        if (bi == SP_TSDF_EMPTY) continue;
        if (atomic_exchange_explicit(&lastFrame[bi], tp.frameId, memory_order_relaxed) != tp.frameId) {
            uint ti = atomic_fetch_add_explicit(&counters[SP_TSDF_COUNT_TOUCHED], 1u, memory_order_relaxed);
            if (ti < tp.maxTouched) touched[ti] = bi;
        }
    }
}

// threadgroup count for tsdf_integrate (MTLDispatchThreadgroupsIndirectArguments)
kernel void tsdf_dispatch_args(device const uint* counters [[buffer(0)]],
                               device uint* args          [[buffer(1)]],
                               constant TSDFParams& tp    [[buffer(2)]],
                               uint gid [[thread_position_in_grid]])
{
    if (gid != 0u) return;
    args[0] = min(counters[SP_TSDF_COUNT_TOUCHED], tp.maxTouched);
    args[1] = 1u;
    args[2] = 1u;
}

// projective TSDF update of one touched block (512 threads, one per voxel; each voxel written by one thread)
kernel void tsdf_integrate(device const float* depth   [[buffer(0)]],
                           device const float* weight  [[buffer(1)]],
                           device const uint* touched  [[buffer(2)]],
                           device const int4* coords   [[buffer(3)]],
                           device half2* voxels        [[buffer(4)]],
                           constant TSDFParams& tp     [[buffer(5)]],
                           uint tg [[threadgroup_position_in_grid]],
                           uint li [[thread_index_in_threadgroup]])
{
    uint bi = touched[tg];
    int4 bc = coords[bi];
    int3 b = int3(bc.x, bc.y, bc.z);
    int3 l = int3(int(li & 7u), int((li >> 3u) & 7u), int(li >> 6u));
    float3 pw = (float3(b * 8 + l) + 0.5f) * tp.voxel;
    float3 pc = sp_xform(tp.w2c0, tp.w2c1, tp.w2c2, pw);
    if (pc.z < 0.05f) return;
    float4 K = tp.depthIntrinsics;
    int u = int(floor(K.x * pc.x / pc.z + K.z + 0.5f));
    int v = int(floor(K.y * pc.y / pc.z + K.w + 0.5f));
    if (u < 0 || v < 0 || u >= int(tp.depthSize.x) || v >= int(tp.depthSize.y)) return;
    uint idx = uint(v) * tp.depthSize.x + uint(u);
    float wo = weight[idx];
    if (!(wo > 0.0f)) return;
    float sdf = depth[idx] - pc.z;
    if (sdf < -tp.trunc) return;                            // behind the observed surface: unknown
    float tobs = min(1.0f, sdf / tp.trunc);
    uint vi = bi * 512u + li;
    float2 cur = float2(voxels[vi]);
    float wn = cur.y + wo;
    float t = (cur.x * cur.y + tobs * wo) / wn;
    voxels[vi] = half2(half(t), half(min(wn, tp.maxWeight)));
}

// ---------------------------------------------------------------- per prune

// Gaussians whose centre lies in well-observed fused free space (a floater in front of a surface)
kernel void tsdf_carve(device GaussianParams* params    [[buffer(0)]],
                       device const uint* keys          [[buffer(1)]],
                       device const uint* vals          [[buffer(2)]],
                       device const half2* voxels       [[buffer(3)]],
                       device atomic_uint* counters     [[buffer(4)]],
                       constant TSDFCarveParams& cp     [[buffer(5)]],
                       uint i [[thread_position_in_grid]])
{
    if (i >= cp.numGaussians) return;
    float4 po = params[i].posOpacity;
    if (po.w < -15.0f) return;
    float t, w;
    float3 p = float3(po.x, po.y, po.z);
    if (!sp_tsdf_sample(keys, vals, voxels, cp.hashMask, cp.voxel, p, t, w)) return;
    if (w >= cp.minWeight && t > cp.threshold) {
        params[i].posOpacity.w = -30.0f;
        atomic_fetch_add_explicit(&counters[SP_TSDF_COUNT_CARVED], 1u, memory_order_relaxed);
        return;
    }
    // v8.2 normal snap: a surfel on the fused surface whose normal points far away from it renders as a thin
    // spike from every other angle. Turn it onto the TSDF gradient (multi-view LiDAR consensus). The threshold is
    // wide (60 deg by default) so surfels at creases, where the gradient is a blend of two faces, stay as trained.
    if (!(cp.normalSnapCos > 0.0f) || w < cp.minWeight || fabs(t) > 0.6f) return;
    float h = cp.voxel;
    float tp, tm, wd;
    float3 grad;
    if (!sp_tsdf_sample(keys, vals, voxels, cp.hashMask, cp.voxel, p + float3(h, 0, 0), tp, wd)) return;
    if (!sp_tsdf_sample(keys, vals, voxels, cp.hashMask, cp.voxel, p - float3(h, 0, 0), tm, wd)) return;
    grad.x = tp - tm;
    if (!sp_tsdf_sample(keys, vals, voxels, cp.hashMask, cp.voxel, p + float3(0, h, 0), tp, wd)) return;
    if (!sp_tsdf_sample(keys, vals, voxels, cp.hashMask, cp.voxel, p - float3(0, h, 0), tm, wd)) return;
    grad.y = tp - tm;
    if (!sp_tsdf_sample(keys, vals, voxels, cp.hashMask, cp.voxel, p + float3(0, 0, h), tp, wd)) return;
    if (!sp_tsdf_sample(keys, vals, voxels, cp.hashMask, cp.voxel, p - float3(0, 0, h), tm, wd)) return;
    grad.z = tp - tm;
    float gl = length(grad);
    if (!(gl > 0.2f)) return;              // flat / unreliable field (a clean surface gives ~2 h / mu per voxel step)
    float3 g = grad / gl;

    float4 q = params[i].rotation;         // (w, x, y, z)
    float qn = sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if (!(qn > 1.0e-6f)) return;
    q /= qn;
    float qw = q.x, qx = q.y, qy = q.z, qz = q.w;
    float3 n = float3(2.0f * (qx * qz + qw * qy), 2.0f * (qy * qz - qw * qx), 1.0f - 2.0f * (qx * qx + qy * qy));
    float c = dot(n, g);
    if (fabs(c) >= cp.normalSnapCos) return;
    if (c < 0.0f) { g = -g; c = -c; }      // surfels are two-sided: keep the nearer orientation
    // shortest rotation n -> g, applied in world space: q' = d * q
    float3 ax = cross(n, g);
    float4 d = float4(1.0f + c, ax.x, ax.y, ax.z);
    float dl = sqrt(d.x * d.x + d.y * d.y + d.z * d.z + d.w * d.w);
    if (!(dl > 1.0e-6f)) return;
    d /= dl;
    float4 r = float4(d.x * qw - d.y * qx - d.z * qy - d.w * qz,
                      d.x * qx + d.y * qw + d.z * qz - d.w * qy,
                      d.x * qy - d.y * qz + d.z * qw + d.w * qx,
                      d.x * qz + d.y * qy - d.z * qx + d.w * qw);
    params[i].rotation = r;
    atomic_fetch_add_explicit(&counters[SP_TSDF_COUNT_SNAPPED], 1u, memory_order_relaxed);
}

// ---------------------------------------------------------------- v9 fused seeding depth

// v9 Phase 1 (fusedSeeding): the depth densify seeds from, taken from the TSDF after this keyframe was fused into it.
// The v4.0 ablation (header) seeded *every* surfel on the fused surface and lost 0.8-1.2 dB, so this only
//   mode 1: fills pixels where this frame's LiDAR is missing or below minConfidence but the TSDF holds a surface that
//           at least minWeight observations agree on (ceilings and dark / glossy surfaces seen from several keyframes);
//   mode 2: also replaces a valid LiDAR sample by the fused depth when both agree within agreeTol (denoises the
//           per-frame LiDAR noise that grows offset layers). Disagreement keeps the raw sample (new or moved geometry).
// Rays march in camera z through the field: nearest-voxel steps of one voxel, the zero crossing (front -> back) refined
// linearly between two trilinear samples. fp = (minWeight, agreeTol in mm, minConfidence, mode).
kernel void tsdf_fused_depth(texture2d<float, access::read> depthIn   [[texture(0)]],
                             texture2d<uint, access::read> confIn     [[texture(1)]],
                             texture2d<float, access::write> depthOut [[texture(2)]],
                             texture2d<uint, access::write> confOut   [[texture(3)]],
                             device const uint* keys                  [[buffer(0)]],
                             device const uint* vals                  [[buffer(1)]],
                             device const half2* voxels               [[buffer(2)]],
                             device atomic_uint* counters             [[buffer(3)]],
                             constant TSDFParams& tp                  [[buffer(4)]],
                             constant uint4& fp                       [[buffer(5)]],
                             uint2 gid [[thread_position_in_grid]])
{
    uint W = depthIn.get_width(), H = depthIn.get_height();
    if (gid.x >= W || gid.y >= H) return;
    float d0 = depthIn.read(gid).r;
    uint c0 = confIn.read(gid).r;
    float minW = float(fp.x);
    float agree = max(0.002f, float(fp.y) * 0.001f);
    bool valid = sp_isfinite(d0) && d0 > tp.minDepth && d0 < tp.maxDepth && c0 >= fp.z;
    float outD = d0;
    uint outC = c0;
    if (!valid || fp.w >= 2u) {
        float4 K = tp.depthIntrinsics;
        float3 rc = float3((float(gid.x) - K.z) / K.x, (float(gid.y) - K.w) / K.y, 1.0f);
        float3 o = float3(tp.c2w0.w, tp.c2w1.w, tp.c2w2.w);
        float3 dirW = float3(dot(tp.c2w0.xyz, rc), dot(tp.c2w1.xyz, rc), dot(tp.c2w2.xyz, rc));   // per metre of z
        bool haveD0 = sp_isfinite(d0) && d0 > tp.minDepth && d0 < tp.maxDepth;
        float z0 = haveD0 ? max(tp.minDepth, d0 - 2.0f * tp.trunc) : tp.minDepth;
        float z1 = haveD0 ? min(tp.maxDepth, d0 + 2.0f * tp.trunc) : tp.maxDepth;
        float stepZ = tp.voxel;
        float prevZ = -1.0f, prevT = 0.0f;
        float found = 0.0f;
        uint steps = 0u;
        for (float z = z0; z <= z1 && steps < 320u; z += stepZ, ++steps) {
            float3 p = o + dirW * z;
            int3 v = int3(floor(p / tp.voxel));
            float t, w;
            if (!sp_tsdf_voxel(keys, vals, voxels, tp.hashMask, v, t, w) || w < minW) { prevZ = -1.0f; continue; }
            if (prevZ > 0.0f && prevT > 0.0f && t <= 0.0f) {
                // refine with trilinear samples at both ends
                float ta, wa, tb, wb;
                bool sa = sp_tsdf_sample(keys, vals, voxels, tp.hashMask, tp.voxel, o + dirW * prevZ, ta, wa);
                bool sb = sp_tsdf_sample(keys, vals, voxels, tp.hashMask, tp.voxel, p, tb, wb);
                if (sa && sb && ta > 0.0f && tb <= 0.0f && wa >= minW && wb >= minW) {
                    found = prevZ + (z - prevZ) * (ta / max(ta - tb, 1.0e-4f));
                } else {
                    found = prevZ + (z - prevZ) * (prevT / max(prevT - t, 1.0e-4f));
                }
                break;
            }
            prevZ = z;
            prevT = t;
        }
        if (found > tp.minDepth && found < tp.maxDepth) {
            if (!valid) {
                outD = found;
                outC = 2u;
                atomic_fetch_add_explicit(&counters[SP_TSDF_COUNT_FILLED], 1u, memory_order_relaxed);
            } else if (fabs(found - d0) <= agree) {
                outD = found;
                atomic_fetch_add_explicit(&counters[SP_TSDF_COUNT_FUSED], 1u, memory_order_relaxed);
            }
        }
    }
    depthOut.write(float4(outD, 0.0f, 0.0f, 0.0f), gid);
    confOut.write(uint4(outC, 0u, 0u, 0u), gid);
}
