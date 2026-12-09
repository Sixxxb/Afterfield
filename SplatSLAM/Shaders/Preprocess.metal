// Preprocess.metal — projection, tile binning and key generation for the training rasterizer.
#include "MetalCommon.h"

static inline SMMat3 sp_cam_rot(constant RasterCamera& cam) {
    return sp_rows_to_mat(cam.row0, cam.row1, cam.row2);
}

// Occlusion bound per 16x16 tile from the keyframe's LiDAR depth (training resolution, 0 = invalid):
// tileMax = maxDepth * (1 + relMargin) + absMargin if enough pixels have depth, else "no culling".
// With the sparse-training mask, inactive tiles get -1 so that all their instances are dropped.
kernel void tile_depth_max(texture2d<float, access::read> depth [[texture(0)]],
                           device float* tileMax                [[buffer(0)]],
                           constant TileDepthParams& tp         [[buffer(1)]],
                           constant uchar* tileActive           [[buffer(2)]],
                           uint2 gid  [[thread_position_in_grid]],
                           uint2 tgid [[threadgroup_position_in_grid]],
                           uint tidx  [[thread_index_in_threadgroup]],
                           uint lane  [[thread_index_in_simdgroup]],
                           uint sg    [[simdgroup_index_in_threadgroup]])
{
    threadgroup float shMax[8];
    threadgroup uint shValid[8];
    threadgroup uint shInside[8];
    float d = 0.0f;
    uint inside = 0u;
    if (gid.x < tp.imageSize.x && gid.y < tp.imageSize.y) {
        d = depth.read(gid).r;
        inside = 1u;
    }
    uint valid = (d > 0.0f) ? 1u : 0u;
    float m = simd_max(valid != 0u ? d : 0.0f);
    uint vc = simd_sum(valid);
    uint ic = simd_sum(inside);
    if (lane == 0u) {
        shMax[sg] = m;
        shValid[sg] = vc;
        shInside[sg] = ic;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tidx == 0u) {
        float mx = 0.0f;
        uint v = 0u, n = 0u;
        for (uint k = 0u; k < 8u; ++k) {
            mx = max(mx, shMax[k]);
            v += shValid[k];
            n += shInside[k];
        }
        bool ok = n > 0u && float(v) >= tp.minValidFraction * float(n);
        uint tile = tgid.y * tp.tilesX + tgid.x;
        float bound = (ok && tp.useCull != 0u) ? (mx * (1.0f + tp.relMargin) + tp.absMargin) : 1.0e30f;
        // sparse training: inactive tiles drop every instance (bound below any front depth)
        if (tp.useMask != 0u && tileActive[tile] == 0u) bound = -1.0f;
        tileMax[tile] = bound;
    }
}

kernel void preprocess_forward(device const GaussianParams* gaussians [[buffer(0)]],
                               constant RasterCamera& cam             [[buffer(1)]],
                               device ProjectedSplat* projected       [[buffer(2)]],
                               device uint4* tileRects                [[buffer(3)]],
                               device uint* tilesTouched              [[buffer(4)]],
                               device const float* tileMaxDepth       [[buffer(5)]],
                               device const float* shParams           [[buffer(6)]],
                               uint i [[thread_position_in_grid]])
{
    if (i >= cam.numGaussians) return;
    tilesTouched[i] = 0u;
    GaussianParams g = gaussians[i];
    SMMat3 W = sp_cam_rot(cam);
    SMSurfel2D s = sm_preprocess_surfel(g.posOpacity.x, g.posOpacity.y, g.posOpacity.z,
                                        g.scaleOwner.x, g.scaleOwner.y, g.scaleOwner.z,
                                        g.rotation.x, g.rotation.y, g.rotation.z, g.rotation.w,
                                        g.posOpacity.w,
                                        W, cam.row0.w, cam.row1.w, cam.row2.w,
                                        cam.intrinsics.x, cam.intrinsics.y, cam.intrinsics.z, cam.intrinsics.w,
                                        cam.nearZ, cam.farZ);
    if (s.valid == 0.0f || !(s.opacity >= (1.0f / 255.0f))) return;

    int tilesX = int(cam.tileGrid.x);
    int tilesY = int(cam.tileGrid.y);
    int x0 = clamp(int(floor(s.xMin / float(SP_TILE))), 0, tilesX);
    int x1 = clamp(int(floor(s.xMax / float(SP_TILE))) + 1, 0, tilesX);
    int y0 = clamp(int(floor(s.yMin / float(SP_TILE))), 0, tilesY);
    int y1 = clamp(int(floor(s.yMax / float(SP_TILE))) + 1, 0, tilesY);
    if (x0 >= x1 || y0 >= y1) return;

    float zFront = s.zFront;
    uint touched = 0u;
    if (cam.cullTiles != 0u) {
        for (int ty = y0; ty < y1; ++ty) {
            for (int tx = x0; tx < x1; ++tx) {
                if (!(zFront > tileMaxDepth[ty * tilesX + tx])) touched += 1u;
            }
        }
    } else {
        touched = uint((x1 - x0) * (y1 - y0));
    }
    if (touched == 0u) return;

    ProjectedSplat ps;
    ps.h0 = float4(s.h00, s.h01, s.h02, zFront);
    ps.h1 = float4(s.h10, s.h11, s.h12, s.k2);
    ps.h2 = float4(s.h20, s.h21, s.h22, s.opacity);
    // v9 Phase 2b: color.w carries the conservative pixel row range (k-sigma ellipse + low-pass circle, the same AABB
    // as the tile rect) as half2, so render_forward / render_backward can skip a whole SIMD-group (two pixel rows)
    // that the surfel cannot touch.
    float3 rgb = float3(g.color.x, g.color.y, g.color.z);
    if (cam.useSH != 0u && g.color.w > 0.5f) {
        // v9 experiment: degree-1 view-dependent colour (3DGS basis), from the camera centre to the surfel
        float3 camPos = -(cam.row0.xyz * cam.row0.w + cam.row1.xyz * cam.row1.w + cam.row2.xyz * cam.row2.w);
        float3 d = normalize(float3(g.posOpacity.x, g.posOpacity.y, g.posOpacity.z) - camPos);
        float3 Y = SP_SH_C1 * float3(-d.y, d.z, -d.x);
        uint b = i * uint(SP_SH_FLOATS);
        for (uint c = 0u; c < 3u; ++c) {
            rgb[c] += shParams[b + c] * Y.x + shParams[b + 3u + c] * Y.y + shParams[b + 6u + c] * Y.z;
        }
        rgb = clamp(rgb, 0.0f, 1.0f);
    }
    ps.color = float4(rgb.x, rgb.y, rgb.z,
                      as_type<float>(half2(half(clamp(floor(s.yMin) - 1.0f, -60000.0f, 60000.0f)),
                                           half(clamp(ceil(s.yMax) + 1.0f, -60000.0f, 60000.0f)))));
    projected[i] = ps;
    tileRects[i] = uint4(uint(x0), uint(y0), uint(x1), uint(y1));
    tilesTouched[i] = touched;
}

static inline uint sp_quantize_depth(float z, float nearZ, float farZ, uint depthBits) {
    float u = (log(z) - log(nearZ)) / (log(farZ) - log(nearZ));
    uint maxq = (1u << depthBits) - 1u;
    uint q = uint(clamp(u, 0.0f, 1.0f) * float(maxq));
    return min(q, maxq);
}

// One entry per (Gaussian, tile) instance, written at the Gaussian's scan offset u:
//   keys[u]         = tile (high bits) | log-quantised depth (low `depthBits` bits)
//   values[u]       = u      (instance id, permuted by the sort)
//   instGaussian[u] = Gaussian index
// Keeping the instance id lets the backward pass write per-instance gradients without atomics;
// each Gaussian's instances stay contiguous at [offsets[i], offsets[i] + tilesTouched[i]).
kernel void duplicate_keys(device const ProjectedSplat* projected [[buffer(0)]],
                           device const uint4* tileRects          [[buffer(1)]],
                           device const uint* tilesTouched        [[buffer(2)]],
                           device const uint* offsets             [[buffer(3)]],
                           device uint* keys                      [[buffer(4)]],
                           device uint* values                    [[buffer(5)]],
                           device uint* instGaussian              [[buffer(6)]],
                           constant RasterCamera& cam             [[buffer(7)]],
                           device const float* tileMaxDepth       [[buffer(8)]],
                           uint i [[thread_position_in_grid]])
{
    if (i >= cam.numGaussians) return;
    uint cnt = tilesTouched[i];
    if (cnt == 0u) return;
    uint off = offsets[i];
    if (off >= cam.maxInstances) return;
    uint4 r = tileRects[i];
    ProjectedSplat ps = projected[i];
    float zCenter = ps.h2.z;
    float zFront = ps.h0.w;
    uint dq = sp_quantize_depth(zCenter, cam.nearZ, cam.farZ, cam.depthBits);
    bool cull = cam.cullTiles != 0u;
    for (uint ty = r.y; ty < r.w; ++ty) {
        for (uint tx = r.x; tx < r.z; ++tx) {
            uint tile = ty * cam.tileGrid.x + tx;
            // identical predicate to preprocess_forward, so exactly tilesTouched[i] slots are written
            if (cull && zFront > tileMaxDepth[tile]) continue;
            if (off >= cam.maxInstances) return;
            keys[off] = (tile << cam.depthBits) | dq;
            values[off] = off;
            instGaussian[off] = i;
            off += 1u;
        }
    }
}

// First index in the sorted keys whose tile is >= `tile` (keys are sorted by tile, then depth).
static inline uint sp_tile_lower_bound(device const uint* keys, uint n, uint tile, uint depthBits) {
    uint lo = 0u;
    uint hi = n;
    while (lo < hi) {
        uint mid = lo + ((hi - lo) >> 1u);
        if ((keys[mid] >> depthBits) < tile) lo = mid + 1u; else hi = mid;
    }
    return lo;
}

// ranges[tile] = [start, end) into the sorted instance list. One thread per tile, two binary
// searches; every uint2 is written whole by exactly one thread, so no prior zero-fill is needed.
//
// v1-v3 used the CUDA-style "one thread per instance writes ranges[prev].y / ranges[tile].x at
// tile boundaries". In MSL a store to ONE component of a device vector (ranges[t].x = i) is a
// read-modify-write of the whole uint2 (Clang ext-vector semantics), so the threads writing the
// start and the end of the same tile raced: one of the two values was lost. Tiles became
// [0, end) — hundreds of thousands of foreign instances, all clipped by the per-tile cap, i.e.
// empty and extremely slow — or [start, 0) — empty. That is what made training 240-370 ms per
// iteration with 13-51% "coverage" on the phone while the display path looked complete.
kernel void identify_ranges(device const uint* keys     [[buffer(0)]],
                            device uint2* ranges        [[buffer(1)]],
                            device const uint* countPtr [[buffer(2)]],
                            constant uint& depthBits    [[buffer(3)]],
                            constant uint& numTiles     [[buffer(4)]],
                            uint t [[thread_position_in_grid]])
{
    if (t >= numTiles) return;
    uint n = countPtr[0];
    uint start = sp_tile_lower_bound(keys, n, t, depthBits);
    uint end = sp_tile_lower_bound(keys, n, t + 1u, depthBits);
    ranges[t] = uint2(start, end);
}
