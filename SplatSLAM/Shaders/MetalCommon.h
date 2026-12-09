// MetalCommon.h — helpers shared by all .metal files.
#ifndef METAL_COMMON_H
#define METAL_COMMON_H

#include <metal_stdlib>
using namespace metal;

#include "ShaderTypes.h"
#include "SplatMath.h"

// World->camera rotation stored as three rows (xyz) with translation in .w
static inline SMMat3 sp_rows_to_mat(float4 r0, float4 r1, float4 r2) {
    SMMat3 W;
    W.m00 = r0.x; W.m01 = r0.y; W.m02 = r0.z;
    W.m10 = r1.x; W.m11 = r1.y; W.m12 = r1.z;
    W.m20 = r2.x; W.m21 = r2.y; W.m22 = r2.z;
    return W;
}

static inline float3 sp_xform(float4 r0, float4 r1, float4 r2, float3 p) {
    return float3(r0.x * p.x + r0.y * p.y + r0.z * p.z + r0.w,
                  r1.x * p.x + r1.y * p.y + r1.z * p.z + r1.w,
                  r2.x * p.x + r2.y * p.y + r2.z * p.z + r2.w);
}

static inline float3 sp_rotate(float4 r0, float4 r1, float4 r2, float3 v) {
    return float3(r0.x * v.x + r0.y * v.y + r0.z * v.z,
                  r1.x * v.x + r1.y * v.y + r1.z * v.z,
                  r2.x * v.x + r2.y * v.y + r2.z * v.z);
}

// v9: frozen and not woken this iteration (same answer in render_backward and backward_adam)
static inline bool sp_frozen_now(float flag, unsigned int gi, unsigned int iter, unsigned int mask) {
    if (!(flag > 0.5f)) return false;
    unsigned int h = (gi * 0x9E3779B1u) ^ (iter * 0x85EBCA6Bu);
    h ^= h >> 15u;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12u;
    return (h & mask) != 0u;
}

// BT.601 full range (same matrix as Apple's ARKit Metal template)
static inline float3 sp_ycbcr_to_rgb(float y, float cb, float cr) {
    return float3(y + 1.402f * (cr - 0.5f),
                  y - 0.3441f * (cb - 0.5f) - 0.7141f * (cr - 0.5f),
                  y + 1.772f * (cb - 0.5f));
}

// Exclusive prefix sum over a 256-thread threadgroup (8 SIMD-groups x 32 lanes).
// Must be called from uniform control flow by all 256 threads. `scratch` holds >= 9 uints.
static inline uint sp_tg_exclusive_scan_256(uint v, uint lane, uint sg,
                                            threadgroup uint* scratch, thread uint& total) {
    uint prefix = simd_prefix_exclusive_sum(v);
    uint sgSum = simd_sum(v);
    if (lane == 0u) scratch[sg] = sgSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint t = 0u;
        if (lane < 8u) t = scratch[lane];
        uint tp = simd_prefix_exclusive_sum(t);
        uint tt = simd_sum(t);
        if (lane < 8u) scratch[lane] = tp;
        if (lane == 0u) scratch[8] = tt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total = scratch[8];
    uint result = prefix + scratch[sg];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}

// Finite test on the bit pattern (Metal fast-math may fold isfinite() to true).
static inline bool sp_isfinite(float x) {
    return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u;
}

// Quaternion (w,x,y,z) that rotates +z onto the unit vector n.
static inline float4 sp_quat_from_z(float3 n) {
    if (n.z < -0.9999f) return float4(0.0f, 1.0f, 0.0f, 0.0f);
    float4 q = float4(1.0f + n.z, -n.y, n.x, 0.0f);
    float len = sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    return q / len;
}

// Hamilton product (w,x,y,z)
static inline float4 sp_quat_mul(float4 a, float4 b) {
    return float4(a.x * b.x - a.y * b.y - a.z * b.z - a.w * b.w,
                  a.x * b.y + a.y * b.x + a.z * b.w - a.w * b.z,
                  a.x * b.z - a.y * b.w + a.z * b.x + a.w * b.y,
                  a.x * b.w + a.y * b.z - a.z * b.y + a.w * b.x);
}

// ---- sparse voxel hash (open addressing, 32-bit keys, 0 = empty) ----
static inline uint sp_mix32(uint h) {
    h ^= h >> 16;
    h *= 0x7FEB352Du;
    h ^= h >> 15;
    h *= 0x846CA68Bu;
    h ^= h >> 16;
    return h;
}

static inline uint sp_voxel_hash(int x, int y, int z, uint level, uint seed) {
    uint h = seed ^ (level * 0x9E3779B9u);
    h = sp_mix32(h ^ (uint(x) * 0x85EBCA6Bu));
    h = sp_mix32(h ^ (uint(y) * 0xC2B2AE35u));
    h = sp_mix32(h ^ (uint(z) * 0x27D4EB2Fu));
    return h;
}

// Atomically claims voxel (x,y,z,level). Returns true only for the single caller that inserted it.
static inline bool sp_voxel_claim(device atomic_uint* table, uint mask, int x, int y, int z, uint level) {
    uint key = sp_voxel_hash(x, y, z, level, 0x01234567u) | 1u;
    uint slot = sp_voxel_hash(x, y, z, level, 0x89ABCDEFu) & mask;
    for (uint probe = 0u; probe < 64u; ++probe) {
        uint s = (slot + probe) & mask;
        for (uint attempt = 0u; attempt < 4u; ++attempt) {
            uint expected = 0u;
            if (atomic_compare_exchange_weak_explicit(&table[s], &expected, key,
                                                      memory_order_relaxed, memory_order_relaxed)) {
                return true;
            }
            if (expected == key) return false;   // voxel already occupied
            if (expected != 0u) break;           // slot taken by another voxel -> probe next
        }
    }
    return false;                                // table saturated: behave as occupied
}

// Google "Turbo" colormap polynomial approximation
static inline float3 sp_turbo(float x) {
    x = saturate(x);
    float x2 = x * x, x3 = x2 * x, x4 = x2 * x2, x5 = x4 * x;
    float r = 0.13572138f + 4.61539260f * x - 42.66032258f * x2 + 132.13108234f * x3 - 152.94239396f * x4 + 59.28637943f * x5;
    float g = 0.09140261f + 2.19418839f * x + 4.84296658f * x2 - 14.18503333f * x3 + 4.27729857f * x4 + 2.82956604f * x5;
    float b = 0.10667330f + 12.64194608f * x - 60.58204836f * x2 + 110.36276771f * x3 - 89.90310912f * x4 + 27.34824973f * x5;
    return saturate(float3(r, g, b));
}

// v8.1 display preprocess: which Gaussian thread `tid` handles (see SP_DISPLAY_INDEX_*).
// Returns false when the thread has nothing to do. In REORDER mode `reuseCount` is the
// last sorted frame's visible count and splats[tid].surfelIndex its Gaussian.
static inline bool sp_display_index(uint tid, uint mode, uint numGaussians,
                                    device const uint* chunkList, device const uint* reuseCount,
                                    device const DisplaySplat* splats, thread uint& i) {
    if (mode == SP_DISPLAY_INDEX_CHUNKED) {
        i = (chunkList[tid >> SP_DISPLAY_CHUNK_SHIFT] << SP_DISPLAY_CHUNK_SHIFT) | (tid & uint(SP_DISPLAY_CHUNK - 1));
    } else if (mode == SP_DISPLAY_INDEX_REORDER) {
        if (tid >= reuseCount[0]) return false;
        i = splats[tid].surfelIndex;
    } else {
        i = tid;
    }
    return i < numGaussians;
}

#endif /* METAL_COMMON_H */
