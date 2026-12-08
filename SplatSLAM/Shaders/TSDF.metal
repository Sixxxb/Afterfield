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
    if (sp_tsdf_sample(keys, vals, voxels, cp.hashMask, cp.voxel, float3(po.x, po.y, po.z), t, w) && w >= cp.minWeight &&
        t > cp.threshold) {
        params[i].posOpacity.w = -30.0f;
        atomic_fetch_add_explicit(&counters[SP_TSDF_COUNT_CARVED], 1u, memory_order_relaxed);
    }
}
