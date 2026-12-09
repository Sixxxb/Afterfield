// MapOps.metal — keyframe ingestion, LiDAR-guided densification, pruning/compaction and
// rigid per-keyframe corrections (driven by ARKit anchor updates after loop closure).
#include "MetalCommon.h"

// Camera YCbCr (full res) -> RGB at training resolution with 4x4 supersampling,
// LiDAR depth -> training resolution (nearest, invalid/low-confidence -> 0).
kernel void ingest_keyframe(texture2d<float, access::sample> camY    [[texture(0)]],
                            texture2d<float, access::sample> camCbCr [[texture(1)]],
                            texture2d<float, access::read> depthMap  [[texture(2)]],
                            texture2d<uint, access::read> confMap    [[texture(3)]],
                            texture2d<float, access::write> outColor [[texture(4)]],
                            texture2d<float, access::write> outDepth [[texture(5)]],
                            constant IngestParams& ip                [[buffer(0)]],
                            uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= ip.outSize.x || gid.y >= ip.outSize.y) return;
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    float W = float(ip.outSize.x);
    float H = float(ip.outSize.y);
    float3 acc = float3(0.0f);
    for (uint sy = 0u; sy < 4u; ++sy) {
        for (uint sx = 0u; sx < 4u; ++sx) {
            float2 uv = float2((float(gid.x) + (float(sx) + 0.5f) * 0.25f) / W,
                               (float(gid.y) + (float(sy) + 0.5f) * 0.25f) / H);
            float y = camY.sample(lin, uv).r;
            float4 cbcr = camCbCr.sample(lin, uv);
            acc += sp_ycbcr_to_rgb(y, cbcr.x, cbcr.y);
        }
    }
    acc = saturate(acc * (1.0f / 16.0f));
    outColor.write(float4(acc.x, acc.y, acc.z, 1.0f), gid);

    uint dx = min(uint((float(gid.x) + 0.5f) / W * float(ip.depthSize.x)), ip.depthSize.x - 1u);
    uint dy = min(uint((float(gid.y) + 0.5f) / H * float(ip.depthSize.y)), ip.depthSize.y - 1u);
    float d = depthMap.read(uint2(dx, dy)).r;
    uint c = confMap.read(uint2(dx, dy)).r;
    bool valid = (c >= ip.minConfidence) && (d > ip.minDepth) && (d < ip.maxDepth);
    outDepth.write(float4(valid ? d : 0.0f, 0.0f, 0.0f, 0.0f), gid);
}

static inline float3 sp_unproject(float u, float v, float d, float4 K) {
    return float3((u - K.z) / K.x * d, (v - K.w) / K.y * d, d);
}

// Surface normal (camera space, facing the camera) from depth samples `r` pixels apart.
static inline bool sp_depth_normal(texture2d<float, access::read> depthMap, uint ux, uint uy, uint r,
                                   float d, float4 K, uint dw, uint dh, thread float3& nOut) {
    if (ux < r || uy < r || ux + r >= dw || uy + r >= dh) return false;
    float dR = depthMap.read(uint2(ux + r, uy)).r;
    float dL = depthMap.read(uint2(ux - r, uy)).r;
    float dD = depthMap.read(uint2(ux, uy + r)).r;
    float dU = depthMap.read(uint2(ux, uy - r)).r;
    if (!(dR > 0.0f && dL > 0.0f && dD > 0.0f && dU > 0.0f)) return false;
    float jump = (0.04f * d + 0.01f) * float(r);
    if (fabs(dR - d) > jump || fabs(dL - d) > jump || fabs(dD - d) > jump || fabs(dU - d) > jump) return false;
    float3 pR = sp_unproject(float(ux + r), float(uy), dR, K);
    float3 pL = sp_unproject(float(ux - r), float(uy), dL, K);
    float3 pD = sp_unproject(float(ux), float(uy + r), dD, K);
    float3 pU = sp_unproject(float(ux), float(uy - r), dU, K);
    float3 nn = cross(pR - pL, pD - pU);
    float len = length(nn);
    if (!(len > 1.0e-12f)) return false;
    nn = nn / len;
    if (dot(nn, sp_unproject(float(ux), float(uy), d, K)) > 0.0f) nn = -nn;
    nOut = nn;
    return true;
}

// LiDAR depth at a continuous depth-map position (pixel centres at integer coordinates).
// Bilinear when all four neighbours are valid and agree (no depth edge in between), otherwise the
// nearest sample; 0 if that is invalid / low confidence / out of range.
static inline float sp_lidar_depth(texture2d<float, access::read> depthMap, texture2d<uint, access::read> confMap,
                                   float fu, float fv, uint minConf, float minDepth, float maxDepth) {
    int w = int(depthMap.get_width());
    int h = int(depthMap.get_height());
    int x0 = clamp(int(floor(fu)), 0, w - 1);
    int y0 = clamp(int(floor(fv)), 0, h - 1);
    int x1 = min(x0 + 1, w - 1);
    int y1 = min(y0 + 1, h - 1);
    float ax = clamp(fu - float(x0), 0.0f, 1.0f);
    float ay = clamp(fv - float(y0), 0.0f, 1.0f);
    float d00 = depthMap.read(uint2(x0, y0)).r, d10 = depthMap.read(uint2(x1, y0)).r;
    float d01 = depthMap.read(uint2(x0, y1)).r, d11 = depthMap.read(uint2(x1, y1)).r;
    bool v00 = confMap.read(uint2(x0, y0)).r >= minConf && d00 > minDepth && d00 < maxDepth;
    bool v10 = confMap.read(uint2(x1, y0)).r >= minConf && d10 > minDepth && d10 < maxDepth;
    bool v01 = confMap.read(uint2(x0, y1)).r >= minConf && d01 > minDepth && d01 < maxDepth;
    bool v11 = confMap.read(uint2(x1, y1)).r >= minConf && d11 > minDepth && d11 < maxDepth;
    if (v00 && v10 && v01 && v11) {
        float lo = min(min(d00, d10), min(d01, d11));
        float hi = max(max(d00, d10), max(d01, d11));
        if (hi - lo < 0.03f * lo + 0.01f) {
            return mix(mix(d00, d10, ax), mix(d01, d11, ax), ay);
        }
    }
    // nearest
    bool right = ax >= 0.5f;
    bool down = ay >= 0.5f;
    if (down) {
        if (right) return v11 ? d11 : 0.0f;
        return v01 ? d01 : 0.0f;
    }
    if (right) return v10 ? d10 : 0.0f;
    return v00 ? d00 : 0.0f;
}

// A projected camera sample can cross an occlusion even when the surfel centre is valid.
// Check the native LiDAR footprint, comparing each contributing ray to the tangent plane
// so a tilted but continuous surface keeps its original camera texture.
static inline bool sp_texel_visible(texture2d<float, access::read> depth, texture2d<uint, access::read> confidence,
                                    float2 uv, float texelZ, float3 inverseDepthPlane, bool hasNormal,
                                    uint minConfidence, float minZ, float maxZ) {
    int w = int(depth.get_width()), h = int(depth.get_height());
    float u = uv.x * float(w) - 0.5f, v = uv.y * float(h) - 0.5f;
    int x0 = int(floor(u)), y0 = int(floor(v));
    float ax = u - float(x0), ay = v - float(y0);
    for (int y = 0; y < 2; ++y) {
        for (int x = 0; x < 2; ++x) {
            // Ignore taps with negligible bilinear weight at a native pixel centre.
            if ((x == 0 ? 1.0f - ax : ax) * (y == 0 ? 1.0f - ay : ay) < 0.0625f) continue;
            int ix = x0 + x, iy = y0 + y;
            if (ix < 0 || iy < 0 || ix >= w || iy >= h) return false;
            uint2 p = uint2(ix, iy);
            float z = depth.read(p).r;
            if (confidence.read(p).r < minConfidence || !sp_isfinite(z) || !(z > minZ && z < maxZ)) return false;
            // On a plane 1/z is affine in image coordinates. The depth tolerance is
            // 15 mm + 1.5% of predicted range, evaluated without a per-tap division.
            float invZ = hasNormal ? dot(inverseDepthPlane, float3(float(ix), float(iy), 1.0f)) : 1.0f / texelZ;
            if (!(invZ * maxZ > 1.0f && invZ * minZ < 1.0f) ||
                fabs(z * invZ - 1.0f) > 0.015f * invZ + 0.015f) return false;
        }
    }
    return true;
}

static inline float3 sp_seed_rgb(texture2d<float, access::sample> y, texture2d<float, access::sample> cbcr, float2 uv) {
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    float4 chroma = cbcr.sample(lin, uv);
    return saturate(sp_ycbcr_to_rgb(y.sample(lin, uv).r, chroma.x, chroma.y));
}

// Fill only a small bracketed gap. On a plane, inverse camera-z is affine in native image
// coordinates, so the two opposite pairs independently predict depth at the gap centre.
static inline float sp_bracketed_depth(texture2d<float, access::read> depth, texture2d<uint, access::read> confidence,
                                       int2 center, float2 at, constant DensifyParams& dp, thread float3& normal) {
    int w = int(dp.depthSize.x), h = int(dp.depthSize.y);
    if (center.x < 3 || center.y < 3 || center.x + 3 >= w || center.y + 3 >= h) return 0.0f;
    float nearest = dp.maxDepth, farthest = dp.minDepth;
    float inverse[4], distances[4];
    for (int i = 0; i < 4; ++i) {
        int dx = i == 0 ? -1 : (i == 1 ? 1 : 0), dy = i == 2 ? -1 : (i == 3 ? 1 : 0);
        bool found = false;
        for (int step = 1; step <= 3; ++step) {
            uint2 p = uint2(center.x + dx * step, center.y + dy * step);
            float z = depth.read(p).r;
            if (confidence.read(p).r < dp.minConfidence || !sp_isfinite(z) || !(z > dp.minDepth && z < dp.maxDepth)) continue;
            nearest = min(nearest, z); farthest = max(farthest, z);
            inverse[i] = 1.0f / z; distances[i] = float(step); found = true; break;
        }
        if (!found) return 0.0f;
    }
    // At most three missing native pixels between the measured brackets on either axis.
    if (distances[0] + distances[1] > 4.0f || distances[2] + distances[3] > 4.0f ||
        farthest - nearest > 0.03f + 0.035f * nearest) return 0.0f;
    float ax = (inverse[1] - inverse[0]) / (distances[0] + distances[1]);
    float ay = (inverse[3] - inverse[2]) / (distances[2] + distances[3]);
    float zx = inverse[0] + ax * distances[0], zy = inverse[2] + ay * distances[2];
    if (fabs(1.0f / zx - 1.0f / zy) > 0.008f + 0.006f * nearest) return 0.0f;
    float invCenter = 0.5f * (zx + zy);
    float4 k = dp.depthIntrinsics;
    normal = -normalize(float3(ax*k.x, ay*k.y, invCenter + ax*(k.z-center.x) + ay*(k.w-center.y)));
    return 1.0f / (invCenter + ax*(at.x-center.x) + ay*(at.y-center.y));
}

// Two translated, confidence-filtered keyframes must measure a continuous surface at the
// proposed point. A contradictory reliable view vetoes it; unknown observations do not vote.
static inline bool sp_gap_confirmed(float3 pw, float3 cameraCenter,
                                    array<texture2d<float, access::read>, SP_VERIFY_VIEWS> depths,
                                    constant VerifyParams& vp, constant DensifyParams& dp) {
    uint support = 0u;
    float3 firstCenter = float3(0.0f);
    for (uint i = 0; i < min(vp.numViews, uint(SP_VERIFY_VIEWS)); ++i) {
        if ((vp.recoveryViews & (1u << i)) == 0u) continue;
        float4 r0 = vp.w2c0[i], r1 = vp.w2c1[i], r2 = vp.w2c2[i];
        float3 origin = -float3(r0.x*r0.w + r1.x*r1.w + r2.x*r2.w,
                                r0.y*r0.w + r1.y*r1.w + r2.y*r2.w,
                                r0.z*r0.w + r1.z*r1.w + r2.z*r2.w);
        if (length(origin - cameraCenter) < 0.01f) continue;
        float3 q = sp_xform(r0, r1, r2, pw);
        if (!(q.z > dp.minDepth && q.z < dp.maxDepth)) continue;
        float4 k = vp.intrinsics[i];
        float px = k.x*q.x/q.z+k.z, py = k.y*q.y/q.z+k.w;
        int u = int(floor(px)), v = int(floor(py));
        if (u < 0 || v < 0 || u+1 >= int(vp.size.x) || v+1 >= int(vp.size.y)) continue;
        float z00 = depths[i].read(uint2(u,v)).r, z10 = depths[i].read(uint2(u+1,v)).r;
        float z01 = depths[i].read(uint2(u,v+1)).r, z11 = depths[i].read(uint2(u+1,v+1)).r;
        float lo = min(min(z00,z10),min(z01,z11)), hi = max(max(z00,z10),max(z01,z11));
        if (!(lo > dp.minDepth && hi < dp.maxDepth) || hi-lo > 0.02f+0.025f*lo) continue;
        float measured = mix(mix(z00,z10,px-u),mix(z01,z11,px-u),py-v);
        if (fabs(q.z-measured) > vp.tolAbs+vp.tolRel*q.z) return false;
        if (support == 0u) { firstCenter = origin; support = 1u; }
        else if (length(origin-firstCenter) >= 0.01f) support = 2u;
    }
    return support >= 2u;
}

#if defined(SP_RESEARCH_LEARNED_DEPTH)
// Classify only rays in a native 2x2 depth discontinuity. The network assigns a layer;
// the returned metric z is always one of this frame's measured, confident LiDAR samples.
static inline float sp_learned_edge_depth(texture2d<float, access::read> depth,
                                          texture2d<uint, access::read> confidence,
                                          texture2d<float, access::sample> relative,
                                          float2 native, float original, constant DensifyParams& dp,
                                          thread uint2& donor) {
    int2 low = int2(floor(native));
    int2 center = int2(floor(native + 0.5f));
    if (any(center < 1) || any(center + 1 >= int2(dp.depthSize)) ||
        any(low < 0) || any(low + 1 >= int2(dp.depthSize))) return 0.0f;
    float lo = dp.maxDepth, hi = dp.minDepth;
    for (int y = 0; y < 2; ++y) for (int x = 0; x < 2; ++x) {
        uint2 q = uint2(low + int2(x,y));
        float z = depth.read(q).r;
        if (confidence.read(q).r < dp.minConfidence || !(z > dp.minDepth && z < dp.maxDepth)) continue;
        lo = min(lo,z); hi = max(hi,z);
    }
    if (!(hi-lo > 0.10f + 0.08f*lo)) return 0.0f;
    constexpr sampler linear(coord::normalized, filter::linear, address::clamp_to_edge);
    float4 cal = dp.learnedCalibration;
    float2 invSize = 1.0f / float2(dp.depthSize);
    float inv = cal.x * relative.sample(linear, (native + 0.5f)*invSize).r + cal.y;
    if (!(inv >= cal.z && inv <= cal.w && inv > 0.0f)) return 0.0f;
    float target = 1.0f / inv;
    float separation = hi-lo;
    float nearTol = min(0.22f*separation, 0.015f + 0.09f*lo);
    float farTol = min(0.22f*separation, 0.015f + 0.09f*hi);
    bool nearLayer = fabs(target-lo) <= nearTol;
    if (!nearLayer && fabs(target-hi) > farTol) return 0.0f;
    float chosen = nearLayer ? lo : hi;
    // Preserve the original depth on rays already assigned to the correct layer.
    if (fabs(chosen-original) <= 0.55f*separation) return 0.0f;

    uint nearSupport = 0u, farSupport = 0u;
    float bestDistance = 2.26f, measured = 0.0f;
    for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) {
        uint2 q = uint2(center + int2(x,y));
        float z = depth.read(q).r;
        if (confidence.read(q).r < dp.minConfidence || !(z > dp.minDepth && z < dp.maxDepth)) continue;
        bool localNear = fabs(z-lo) < min(0.20f*separation, 0.015f + 0.025f*lo);
        bool localFar = fabs(z-hi) < min(0.20f*separation, 0.015f + 0.025f*hi);
        if (!localNear && !localFar) continue;
        float estimate = cal.x * relative.sample(linear, (float2(q) + 0.5f)*invSize).r + cal.y;
        if (!(estimate >= cal.z && estimate <= cal.w && estimate > 0.0f) ||
            fabs(1.0f/estimate-z) > (localNear ? nearTol : farTol)) continue;
        nearSupport += localNear ? 1u : 0u;
        farSupport += localFar ? 1u : 0u;
        float2 offset = float2(q)-native;
        float distance = dot(offset,offset);
        if (localNear == nearLayer && distance < bestDistance) {
            bestDistance = distance; measured = z; donor = q;
        }
    }
    return nearSupport >= 2u && farSupport >= 2u ? measured : 0.0f;
}

#endif

// v3 densification, seeded at TRAINING resolution (not LiDAR resolution) so the map can hold more
// detail than the 256x192 depth grid. A pixel is a candidate where the map does not explain it:
// unobserved (alpha low), map surface behind the LiDAR surface, or large colour error.
// Voxel size per seed (multi-level hash, at most one Gaussian per voxel):
//   natural level: voxel ~ footprintFactor x the training-pixel footprint at that depth;
//   textured (high colour gradient): natural level; mid texture: +1; flat: +1, flat and planar: +2
//   (RTG-style large disks on walls/floors/desks).
// If the voxel is already taken although the existing map does not explain the pixel (colour or
// depth error, not merely unobserved), one level finer is tried: detail is added only where needed.
// v4.0: before a seed takes its voxel it is checked against the LiDAR of the last SP_VERIFY_VIEWS keyframes
// (VerifyParams): a seed that recent views saw through (free space) is not created. This stops most
// floaters at birth (flying pixels at depth edges, glass, people walking by); TSDF carving removes the rest.
kernel void densify_from_depth(texture2d<float, access::read> depthMap   [[texture(0)]],
                               texture2d<uint, access::read> confMap     [[texture(1)]],
                               texture2d<float, access::read> kfColor    [[texture(2)]],
                               texture2d<float, access::sample> camY     [[texture(3)]],
                               texture2d<float, access::sample> camCbCr  [[texture(4)]],
                               array<texture2d<float, access::read>, SP_VERIFY_VIEWS> verifyDepth [[texture(5)]],
#if defined(SP_RESEARCH_LEARNED_DEPTH)
                               texture2d<float, access::sample> learnedInverse [[texture(9)]],
#endif
                               device const float4* renderColor          [[buffer(0)]],
                               device const float* renderDepth           [[buffer(1)]],
                               device GaussianParams* params             [[buffer(2)]],
                               device GaussianParams* adamM              [[buffer(3)]],
                               device GaussianParams* adamV              [[buffer(4)]],
                               device atomic_uint* counts                [[buffer(5)]],
                               constant DensifyParams& dp                [[buffer(6)]],
                               device atomic_uint* voxelTable            [[buffer(7)]],
                               constant VerifyParams& vp                 [[buffer(8)]],
                               device float* texParams                   [[buffer(9)]],
                               device float* texM                        [[buffer(10)]],
                               device float* texV                        [[buffer(11)]],
                               uint2 gid [[thread_position_in_grid]])
{
    // No early returns: every thread must reach the SIMD-aggregated append at the end.
    uint tw = dp.trainSize.x;
    uint th = dp.trainSize.y;
    uint dw = dp.depthSize.x;
    uint dh = dp.depthSize.y;
    uint tx = gid.x * dp.stride + dp.stride / 2u;
    uint ty = gid.y * dp.stride + dp.stride / 2u;
    bool add = (tx < tw) && (ty < th);
    tx = min(tx, tw - 1u);
    ty = min(ty, th - 1u);
    float nx = (float(tx) + 0.5f) / float(tw);          // normalised image coordinates
    float ny = (float(ty) + 0.5f) / float(th);
    float fu = nx * float(dw) - 0.5f;                   // continuous LiDAR pixel coordinates
    float fv = ny * float(dh) - 0.5f;
    float d = 0.0f;
    bool farSeed = false;
    bool fallbackSeed = false;
    bool recoveredGap = false;
    bool learnedEdge = false;
    uint2 learnedDonor = uint2(0u);
    float3 gapNormal = float3(0.0f, 0.0f, -1.0f);
    uint checkedFlag = 0u, rejectFlag = 0u;         // multi-view check statistics (SIMD-aggregated below)
    if (add) {
        d = sp_lidar_depth(depthMap, confMap, fu, fv, dp.minConfidence, dp.minDepth, dp.maxDepth);
        if (!(d > 0.0f) && renderColor[ty * tw + tx].w < dp.alphaThreshold) {
            // nothing usable from the LiDAR where the map shows nothing either:
            // 1) accept a lower-confidence sample (dark / glossy surfaces, edges),
            // 2) otherwise (out of range: windows, far walls) a camera-facing disk at farFillDepth,
            //    seeded on every second pixel; keeps the image free of black holes.
            uint ux0 = uint(clamp(int(fu + 0.5f), 0, int(dw) - 1));
            uint uy0 = uint(clamp(int(fv + 0.5f), 0, int(dh) - 1));
            float dl = depthMap.read(uint2(ux0, uy0)).r;
            if (sp_isfinite(dl) && dl == 0.0f && dp.minConfidence >= 1u && vp.checkFallback != 0u &&
                (vp.recoveryViews & (vp.recoveryViews - 1u)) != 0u) {
                float proposal = sp_bracketed_depth(depthMap, confMap, int2(ux0, uy0), float2(fu, fv), dp, gapNormal);
                if (proposal > dp.minDepth && proposal < dp.maxDepth) {
                    float3 point = sp_unproject(float(tx), float(ty), proposal, dp.trainIntrinsics);
                    float3 world = sp_xform(dp.camRow0, dp.camRow1, dp.camRow2, point);
                    float3 cameraCenter = float3(dp.camRow0.w, dp.camRow1.w, dp.camRow2.w);
                    recoveredGap = sp_gap_confirmed(world, cameraCenter, verifyDepth, vp, dp);
                    if (recoveredGap) d = proposal;
                }
            }
            if (dp.useFallback != 0u) {
                uint cl = confMap.read(uint2(ux0, uy0)).r;
                if (cl >= dp.fallbackConfidence && dl > dp.minDepth && dl < dp.maxDepth) {
                    bool flat = true;
                    if (dp.fallbackEdge > 0.0f) {
                        // low confidence is mostly at depth edges: demand a flat 3x3 neighbourhood there
                        float lo = 1.0e9f, hi = 0.0f;
                        for (int oy = -1; oy <= 1; ++oy)
                            for (int ox = -1; ox <= 1; ++ox) {
                                uint2 q = uint2(clamp(int(ux0) + ox, 0, int(dw) - 1), clamp(int(uy0) + oy, 0, int(dh) - 1));
                                float v = depthMap.read(q).r;
                                if (v > 0.0f) { lo = min(lo, v); hi = max(hi, v); }
                            }
                        flat = hi > 0.0f && (hi - lo) <= dp.fallbackEdge * dl;
                    }
                    if (flat) { d = dl; fallbackSeed = true; }
                }
            }
            // far fill only beyond the LiDAR range (or no return at all), never for too-close pixels
            bool beyond = !(dl > 0.0f) || dl >= dp.maxDepth;
            if (!(d > 0.0f) && beyond && dp.farFillDepth > 0.0f && (tx & 1u) == 0u && (ty & 1u) == 0u) {
                d = dp.farFillDepth;
                farSeed = true;
            }
        }
        add = d > 0.0f;
#if defined(SP_RESEARCH_LEARNED_DEPTH)
        if (add && dp.learnedCalibration.x > 0.0f && !farSeed && !fallbackSeed && !recoveredGap &&
            dp.minConfidence >= 1u && (vp.recoveryViews & (vp.recoveryViews - 1u)) != 0u) {
            float proposal = sp_learned_edge_depth(depthMap, confMap, learnedInverse, float2(fu,fv), d, dp, learnedDonor);
            if (proposal > 0.0f) {
                float3 ray = sp_unproject(float(tx), float(ty), proposal, dp.trainIntrinsics);
                float3 world = sp_xform(dp.camRow0, dp.camRow1, dp.camRow2, ray);
                float3 origin = float3(dp.camRow0.w, dp.camRow1.w, dp.camRow2.w);
                learnedEdge = sp_gap_confirmed(world, origin, verifyDepth, vp, dp);
                if (learnedEdge) d = proposal;
            }
        }
#endif
        if (add && !farSeed && dp.mixedRadius > 0u) {
            // v5 flying pixel (LiDAR / ARKit depth interpolated across an edge, e.g. a table edge against the
            // floor): the neighbourhood spans a depth jump and this sample lies clearly between both sides
            int ux = clamp(int(fu + 0.5f), 0, int(dw) - 1), uy = clamp(int(fv + 0.5f), 0, int(dh) - 1);
            int R = int(dp.mixedRadius);
            float lo = 1.0e9f, hi = 0.0f;
            for (int oy = -R; oy <= R; ++oy)
                for (int ox = -R; ox <= R; ++ox) {
                    uint2 q = uint2(clamp(ux + ox, 0, int(dw) - 1), clamp(uy + oy, 0, int(dh) - 1));
                    float v = depthMap.read(q).r;
                    if (v > dp.minDepth) { lo = min(lo, v); hi = max(hi, v); }
                }
            float m = 0.03f + 0.01f * lo;
            if (hi - lo > 0.10f + 0.05f * lo && d - lo > m && hi - d > m) add = false;
        }
    }
    bool unobserved = false;
    bool infront = false;
    if (add) {
        uint tp = ty * tw + tx;
        float4 rc = renderColor[tp];
        float alpha = rc.w;
        float surf = renderDepth[tp] / max(alpha, 1.0e-4f);
        float4 tc = kfColor.read(uint2(tx, ty));
        float cerr = (fabs(rc.x - tc.x) + fabs(rc.y - tc.y) + fabs(rc.z - tc.z)) * (1.0f / 3.0f);
        unobserved = alpha < dp.alphaThreshold;
        bool behind = !unobserved && (surf - d) > max(dp.depthErrAbs, dp.depthErrRel * d);
        bool badColor = !unobserved && cerr > dp.colorErrThreshold;
        // v8.4.3 (DensifyParams.pad2 = colour-seed depth tolerance, mm; 0 = off): a colour seed only where the map
        // surface already sits on the LiDAR surface. Where they disagree by more (but less than the behind / in-front
        // limits) the colour error comes from a few-cm misalignment between passes, and seeding the LiDAR surface
        // there grew a second, offset layer (doubled edges, "重影").
        if (badColor && dp.pad2 > 0u) {
            float tolC = max(float(dp.pad2) * 0.001f, 0.01f * d);
            badColor = fabs(surf - d) <= tolC;
        }
        // the LiDAR surface lies clearly behind the map surface: something (a floater, a person who has
        // moved on) hangs in front of it. Seed the surface so removing the floater leaves no hole.
        infront = dp.useInfront != 0u && !unobserved && !behind && !farSeed &&
                  (d - surf) > max(dp.depthErrAbs, dp.depthErrRel * d);
        add = unobserved || behind || badColor || infront;
    }

    GaussianParams g;
    g.posOpacity = float4(0.0f);
    g.scaleOwner = float4(0.0f);
    g.rotation = float4(1.0f, 0.0f, 0.0f, 0.0f);
    g.color = float4(0.0f);
    float seedTex[SP_TEX_FLOATS];
    for (uint k = 0u; k < uint(SP_TEX_FLOATS); ++k) seedTex[k] = 0.0f;
    if (add) {
        // surface normal from the LiDAR map (nearest depth pixel), two scales for the planarity test
        float4 Kd = dp.depthIntrinsics;
        uint ux = uint(clamp(int(fu + 0.5f), 0, int(dw) - 1));
        uint uy = uint(clamp(int(fv + 0.5f), 0, int(dh) - 1));
        if (learnedEdge) { ux = learnedDonor.x; uy = learnedDonor.y; }
        float dn = farSeed ? 0.0f : depthMap.read(uint2(ux, uy)).r;
        float3 n2 = float3(0.0f, 0.0f, -1.0f);
        float3 n4 = float3(0.0f, 0.0f, -1.0f);
        bool hasNormal = dn > 0.0f && sp_depth_normal(depthMap, ux, uy, 2u, dn, Kd, dw, dh, n2);
        bool planar = hasNormal && sp_depth_normal(depthMap, ux, uy, 4u, dn, Kd, dw, dh, n4) &&
                      dot(n2, n4) > dp.planarThreshold;
        // A support point next to a discontinuity often lacks a complete normal stencil.
        // Initialize a thin camera-facing footprint there, keeping its centre on the measured layer.
        if (learnedEdge && !hasNormal) {
            hasNormal = true;
            n2 = -normalize(sp_unproject(float(tx), float(ty), 1.0f, dp.trainIntrinsics));
        }
        if (recoveredGap) { hasNormal = true; n2 = gapNormal; }
        // texture: colour gradient at training resolution
        float4 cL = kfColor.read(uint2(tx > 0u ? tx - 1u : 0u, ty));
        float4 cR = kfColor.read(uint2(min(tx + 1u, tw - 1u), ty));
        float4 cU = kfColor.read(uint2(tx, ty > 0u ? ty - 1u : 0u));
        float4 cD = kfColor.read(uint2(tx, min(ty + 1u, th - 1u)));
        float grad = (fabs(cR.x - cL.x) + fabs(cR.y - cL.y) + fabs(cR.z - cL.z) +
                      fabs(cD.x - cU.x) + fabs(cD.y - cU.y) + fabs(cD.z - cU.z)) * (1.0f / 6.0f);

        float4 Kt = dp.trainIntrinsics;
        float foot = d / Kt.x;                                   // metres per training pixel
        float target = dp.footprintFactor * foot * float(dp.stride);
        int natural = clamp(int(floor(log2(max(target / dp.voxelMin, 1.0f)))), 0, SP_VOXEL_LEVELS - 1);
        int lvl = natural;
        if (farSeed) lvl += 1;
        // v8.4: DensifyParams.pad0 = extra coarsening of flat, planar surfaces (v7.0-v8.3: 2 levels, chosen while the
        // 4x4 surfel texture carried the detail; without it ceilings / walls came out as blotchy 3 cm patches)
        else if (grad < dp.textureLow) lvl += planar ? int(min(dp.pad0, 2u)) : 1;
        else if (grad < dp.textureHigh) lvl += 1;
        lvl = learnedEdge ? natural : clamp(lvl, 0, SP_VOXEL_LEVELS - 1);

        float3 pc = float3((float(tx) - Kt.z) / Kt.x * d, (float(ty) - Kt.w) / Kt.y * d, d);
        float3 pw = sp_xform(dp.camRow0, dp.camRow1, dp.camRow2, pc);

        // multi-view check against the recent keyframes' LiDAR (before the voxel is claimed)
        bool verified = true;
        if (vp.numViews > 0u && !farSeed && (!fallbackSeed || vp.checkFallback != 0u)) {
            checkedFlag = 1u;
            uint support = 0u, contra = 0u;
            int VW = int(vp.size.x), VH = int(vp.size.y);
            for (uint v = 0u; v < min(vp.numViews, uint(SP_VERIFY_VIEWS)); ++v) {
                float3 q = sp_xform(vp.w2c0[v], vp.w2c1[v], vp.w2c2[v], pw);
                if (!(q.z > vp.minDepth)) continue;
                float4 Kv = vp.intrinsics[v];
                int u = int(floor(Kv.x * q.x / q.z + Kv.z + 0.5f));
                int w = int(floor(Kv.y * q.y / q.z + Kv.w + 0.5f));
                if (u < 1 || w < 1 || u >= VW - 1 || w >= VH - 1) continue;
                float lo = 1.0e9f, hi = 0.0f;
                uint nv = 0u;
                for (int oy = -1; oy <= 1; ++oy)
                    for (int ox = -1; ox <= 1; ++ox) {
                        float dv = verifyDepth[v].read(uint2(uint(u + ox), uint(w + oy))).r;
                        if (dv > 0.0f) { lo = min(lo, dv); hi = max(hi, dv); nv += 1u; }
                    }
                if (nv < 3u) continue;
                float tol = vp.tolAbs + vp.tolRel * q.z;
                if (q.z < lo - tol) contra += 1u;           // in front of everything this view measured
                else if (q.z <= hi + tol) support += 1u;    // on a surface this view measured
            }
            if (contra > support) {
                verified = false;
                rejectFlag = 1u;
            }
        }

        float vs = dp.voxelMin * float(1u << uint(lvl));
        bool got = verified && sp_voxel_claim(voxelTable, dp.voxelMask, int(floor(pw.x / vs)), int(floor(pw.y / vs)),
                                              int(floor(pw.z / vs)), uint(lvl));
        if (verified && !got && !unobserved && !infront && lvl > natural) {
            lvl -= 1;
            vs = dp.voxelMin * float(1u << uint(lvl));
            got = sp_voxel_claim(voxelTable, dp.voxelMask, int(floor(pw.x / vs)), int(floor(pw.y / vs)),
                                 int(floor(pw.z / vs)), uint(lvl));
        }
        add = got;
        if (add) {
            float sigma = dp.scaleFactor * vs;
            float ls = log(sigma);
            float lsz = ls;
            float4 q = float4(1.0f, 0.0f, 0.0f, 0.0f);
            if (farSeed) {
                // disk facing the camera (normal = -viewing ray)
                float3 nw = sp_rotate(dp.camRow0, dp.camRow1, dp.camRow2, -normalize(pc));
                q = sp_quat_from_z(normalize(nw));
                lsz = log(max(sigma * dp.normalFlatten, 1.0e-4f));
            } else if (hasNormal) {
                float3 nw = sp_rotate(dp.camRow0, dp.camRow1, dp.camRow2, n2);
                q = sp_quat_from_z(normalize(nw));
                lsz = log(max(sigma * dp.normalFlatten, 1.0e-4f));
            } else if (dp.pad1 != 0u) {
                // v8.3 (DensifyParams.pad1 = seedFaceCamera): no LiDAR normal (depth edges, floor/wall creases,
                // image border). The identity rotation made a world-XY disk that is edge-on -- a needle -- from
                // most other views; a camera-facing disk is the least-committal 2DGS orientation (as farSeed).
                float3 nw = sp_rotate(dp.camRow0, dp.camRow1, dp.camRow2, -normalize(pc));
                q = sp_quat_from_z(normalize(nw));
            }
            // v7.0: sample perspective-exact 4x4 local texture directly from the 1920x1440 camera photo
            SMMat3 Rw = sm_quat_to_rot(q.x, q.y, q.z, q.w);
            float3 rwU = float3(Rw.m00, Rw.m10, Rw.m20) * sigma;
            float3 rwV = float3(Rw.m01, Rw.m11, Rw.m21) * sigma;
            float3 uc = float3(dp.camRow0.x * rwU.x + dp.camRow1.x * rwU.y + dp.camRow2.x * rwU.z,
                               dp.camRow0.y * rwU.x + dp.camRow1.y * rwU.y + dp.camRow2.y * rwU.z,
                               dp.camRow0.z * rwU.x + dp.camRow1.z * rwU.y + dp.camRow2.z * rwU.z);
            float3 vc = float3(dp.camRow0.x * rwV.x + dp.camRow1.x * rwV.y + dp.camRow2.x * rwV.z,
                               dp.camRow0.y * rwV.x + dp.camRow1.y * rwV.y + dp.camRow2.y * rwV.z,
                               dp.camRow0.z * rwV.x + dp.camRow1.z * rwV.y + dp.camRow2.z * rwV.z);
            float3 colSum = float3(0.0f);
            float3 minimumRGB = float3(1.0f), maximumRGB = float3(0.0f);
            float invTW = 1.0f / float(tw), invTH = 1.0f / float(th);
            uint requiredConf = max(1u, dp.minConfidence);
            bool measured = !learnedEdge && !recoveredGap && !farSeed && !fallbackSeed && confMap.read(uint2(ux, uy)).r >= requiredConf;
            float3 inverseDepthPlane = float3(0.0f);
            if (hasNormal) {
                float offset = dot(n2, pc);
                if (fabs(offset) < 1.0e-6f) measured = false;
                else {
                    float a = n2.x / Kd.x, b = n2.y / Kd.y;
                    inverseDepthPlane = float3(a, b, n2.z - a * Kd.z - b * Kd.w) / offset;
                }
            }
            uint trustedMask = 0u;
            float weightSum = 0.0f;
            for (uint ry = 0u; ry < 4u; ++ry) {
                float vv = (float(ry) * (1.0f / 3.0f) - 0.5f) * (2.0f * SP_TEX_RADIUS);
                for (uint rx = 0u; rx < 4u; ++rx) {
                    float uu = (float(rx) * (1.0f / 3.0f) - 0.5f) * (2.0f * SP_TEX_RADIUS);
                    float3 pt = pc + uu * uc + vv * vc;
                    if (!measured || !(pt.z > 0.05f)) continue;
                    float2 uv = float2((Kt.x * pt.x / pt.z + Kt.z + 0.5f) * invTW,
                                       (Kt.y * pt.y / pt.z + Kt.w + 0.5f) * invTH);
                    if (!(uv.x >= 0.0f && uv.x < 1.0f && uv.y >= 0.0f && uv.y < 1.0f)) continue;
                    if (!sp_texel_visible(depthMap, confMap, uv, pt.z, inverseDepthPlane, hasNormal,
                                          requiredConf, dp.minDepth, dp.maxDepth)) continue;
                    float3 c = sp_seed_rgb(camY, camCbCr, uv);
                    // The live ellipse uses one base colour. A texel at ±1.8 sigma
                    // contributes exp(-0.5*(1.8² - 0.6²)) times the weight at ±0.6 sigma.
                    constexpr float outerWeight = 0.23692776f;
                    float wx = (rx == 0u || rx == 3u) ? outerWeight : 1.0f;
                    float wy = (ry == 0u || ry == 3u) ? outerWeight : 1.0f;
                    float w = wx * wy;
                    minimumRGB = float3(min(minimumRGB.x, c.x), min(minimumRGB.y, c.y), min(minimumRGB.z, c.z));
                    maximumRGB = float3(max(maximumRGB.x, c.x), max(maximumRGB.y, c.y), max(maximumRGB.z, c.z));
                    colSum += w * c;
                    weightSum += w;
                    trustedMask |= 1u << (ry * 4u + rx);
                    uint off = (ry * 4u + rx) * 3u;
                    seedTex[off + 0u] = c.x;
                    seedTex[off + 1u] = c.y;
                    seedTex[off + 2u] = c.z;
                }
            }
            // A zero residual gives an unsupported texel the trusted base colour. Later
            // observations still train all 16 entries, including a completely unseen patch.
            float3 col = weightSum > 0.0f ? saturate(colSum / weightSum) : sp_seed_rgb(camY, camCbCr, float2(nx, ny));
            // Stay within 0.75 of every supported sample so the bounded residual texture
            // can still represent each measured colour, including at black/white edges.
            col = float3(clamp(col.x, maximumRGB.x - 0.75f, minimumRGB.x + 0.75f),
                         clamp(col.y, maximumRGB.y - 0.75f, minimumRGB.y + 0.75f),
                         clamp(col.z, maximumRGB.z - 0.75f, minimumRGB.z + 0.75f));
            for (uint t = 0u; t < 16u; ++t) {
                if ((trustedMask & (1u << t)) == 0u) {
                    seedTex[t * 3u] = 0.0f; seedTex[t * 3u + 1u] = 0.0f; seedTex[t * 3u + 2u] = 0.0f;
                    continue;
                }
                seedTex[t * 3u + 0u] = clamp(seedTex[t * 3u + 0u] - col.x, -0.75f, 0.75f);
                seedTex[t * 3u + 1u] = clamp(seedTex[t * 3u + 1u] - col.y, -0.75f, 0.75f);
                seedTex[t * 3u + 2u] = clamp(seedTex[t * 3u + 2u] - col.z, -0.75f, 0.75f);
            }
            g.posOpacity = float4(pw.x, pw.y, pw.z, dp.initOpacityLogit);
            g.scaleOwner = float4(ls, ls, lsz, float((dp.ownerIndex << SP_LEVEL_BITS) + uint(lvl)));
            g.rotation = q;
            g.color = float4(col.x, col.y, col.z, 0.0f);
        }
    }

    // one atomic per SIMD-group instead of one per new Gaussian
    uint flag = add ? 1u : 0u;
    uint rank = simd_prefix_exclusive_sum(flag);
    uint total = simd_sum(flag);
    uint checkedTotal = simd_sum(checkedFlag);
    uint rejectTotal = simd_sum(rejectFlag);
    uint base = 0u;
    if (simd_is_first()) {
        if (total > 0u) base = atomic_fetch_add_explicit(&counts[SP_COUNT_APPEND], total, memory_order_relaxed);
        if (checkedTotal > 0u) atomic_fetch_add_explicit(&counts[SP_COUNT_VERIFY_CHECK], checkedTotal, memory_order_relaxed);
        if (rejectTotal > 0u) atomic_fetch_add_explicit(&counts[SP_COUNT_VERIFY_REJECT], rejectTotal, memory_order_relaxed);
    }
    base = simd_broadcast_first(base);
    if (add) {
        uint idx = base + rank;
        if (idx < dp.capacity) {
            if (learnedEdge) atomic_fetch_add_explicit(&counts[SP_COUNT_LEARNED], 1u, memory_order_relaxed);
            params[idx] = g;
            GaussianParams z;
            z.posOpacity = float4(0.0f);
            z.scaleOwner = float4(0.0f);
            z.rotation = float4(0.0f);
            z.color = float4(0.0f);
            adamM[idx] = z;
            adamV[idx] = z;
            // v8.3: surfel textures removed; texParams / texM / texV are 1-surfel placeholders (not written).
            (void)texParams; (void)texM; (void)texV; (void)seedTex;
        }
    }
}

// LiDAR frame -> filtered depth for the multi-view seed check (0 = unusable sample)
kernel void lidar_filter_copy(texture2d<float, access::read> depthMap [[texture(0)]],
                              texture2d<uint, access::read> confMap   [[texture(1)]],
                              texture2d<float, access::write> outDepth [[texture(2)]],
                              constant LidarFilterParams& lp          [[buffer(0)]],
                              uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= lp.size.x || gid.y >= lp.size.y) return;
    float d = depthMap.read(gid).r;
    uint c = confMap.read(gid).r;
    bool ok = d > lp.minDepth && d < lp.maxDepth && c >= lp.minConfidence;
    outDepth.write(float4(ok ? d : 0.0f, 0.0f, 0.0f, 0.0f), gid);
}

// v8.1: share of usable LiDAR pixels, counted on the GPU inside the keyframe's command buffer (replaces a
// CPU loop over the locked depth/confidence buffers). Same test as lidar_filter_copy. One atomic per SIMD-group.
kernel void lidar_valid_count(texture2d<float, access::read> depthMap [[texture(0)]],
                              texture2d<uint, access::read> confMap   [[texture(1)]],
                              device atomic_uint* counts               [[buffer(0)]],
                              constant LidarFilterParams& lp          [[buffer(1)]],
                              uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= lp.size.x || gid.y >= lp.size.y) return;
    float d = depthMap.read(gid).r;
    uint c = confMap.read(gid).r;
    uint ok = (d > lp.minDepth && d < lp.maxDepth && c >= lp.minConfidence) ? 1u : 0u;
    uint total = simd_sum(ok);
    if (simd_is_first() && total > 0u) atomic_fetch_add_explicit(&counts[SP_COUNT_LIDAR_VALID], total, memory_order_relaxed);
}

// LiDAR free-space carving. For each Gaussian, over up to SP_CARVE_VIEWS keyframes: count the views in
// which its centre lies clearly in front of the LiDAR surface (min over a 3x3 neighbourhood, so silhouettes
// count as surface) and the views in which it lies on it. Floaters (free space in several views, rarely on
// a surface: ghosts of people who moved, seeds on depth-edge "flying pixels", duplicated layers) get
// opacity ~0 and disappear at the following prune. One thread per Gaussian writes only its own element.
kernel void carve_floaters(device GaussianParams* params      [[buffer(0)]],
                           constant CarveParams& cp           [[buffer(1)]],
                           device atomic_uint* counts         [[buffer(2)]],
                           array<texture2d<float, access::read>, SP_CARVE_VIEWS> depths [[texture(0)]],
                           uint i [[thread_position_in_grid]])
{
    if (i >= cp.numGaussians) return;
    GaussianParams g = params[i];
    if (sm_sigmoid(g.posOpacity.w) < 0.05f) return;
    if (cp.ownerFilter != 0u) {
        if (!(g.scaleOwner.w >= 0.0f)) return;
        uint owner = uint(g.scaleOwner.w + 0.5f) >> SP_LEVEL_BITS;
        if (owner < cp.ownerMin || owner > cp.ownerMax) return;
    }
    float sigma = exp(max(g.scaleOwner.x, max(g.scaleOwner.y, g.scaleOwner.z)));
    float3 p = float3(g.posOpacity.x, g.posOpacity.y, g.posOpacity.z);
    int W = int(cp.size.x), H = int(cp.size.y);
    uint violations = 0u, support = 0u;
    for (uint v = 0u; v < cp.numViews; ++v) {
        float3 pc = sp_xform(cp.w2c0[v], cp.w2c1[v], cp.w2c2[v], p);
        if (pc.z < 0.05f) continue;
        float4 K = cp.intrinsics[v];
        int u = int(floor(K.x * pc.x / pc.z + K.z + 0.5f));
        int w = int(floor(K.y * pc.y / pc.z + K.w + 0.5f));
        if (u < 1 || w < 1 || u >= W - 1 || w >= H - 1) continue;
        float lo = 1.0e9f, hi = 0.0f;
        bool all = true;
        for (int oy = -1; oy <= 1; ++oy)
            for (int ox = -1; ox <= 1; ++ox) {
                float d = depths[v].read(uint2(u + ox, w + oy)).r;
                all = all && (d > 0.0f);
                lo = min(lo, d);
                hi = max(hi, d);
            }
        if (!all) continue;
        float margin = max(cp.marginAbs, cp.marginRel * lo) + 2.0f * sigma;
        if (pc.z < lo - margin) violations += 1u;
        else if (pc.z <= hi + margin) support += 1u;
        else if (cp.ownerFilter != 0u && pc.z < hi + cp.behindBand) violations += 1u;
    }
    if (violations >= cp.minViolations && float(violations) > cp.supportRatio * float(support)) {
        g.posOpacity.w = -30.0f;
        params[i] = g;
        atomic_fetch_add_explicit(&counts[SP_COUNT_CARVED], 1u, memory_order_relaxed);
    }
}

// Re-inserts every live Gaussian's voxel (after pruning/compaction or settings changes).
kernel void voxel_rebuild(device const GaussianParams* params [[buffer(0)]],
                          device atomic_uint* voxelTable      [[buffer(1)]],
                          constant uint& count                [[buffer(2)]],
                          constant float& voxelMin            [[buffer(3)]],
                          constant uint& mask                 [[buffer(4)]],
                          constant float& detailVoxel         [[buffer(5)]],
                          uint i [[thread_position_in_grid]])
{
    if (i >= count) return;
    GaussianParams g = params[i];
    uint level = uint(g.scaleOwner.w + 0.5f) & ((1u << SP_LEVEL_BITS) - 1u);
    float vs = level == uint(SP_DETAIL_LEVEL) ? detailVoxel : voxelMin * float(1u << level);
    sp_voxel_claim(voxelTable, mask, int(floor(g.posOpacity.x / vs)), int(floor(g.posOpacity.y / vs)),
                   int(floor(g.posOpacity.z / vs)), level);
}

kernel void prune_flags(device const GaussianParams* params [[buffer(0)]],
                        device uint* keep                   [[buffer(1)]],
                        constant PruneParams& pp            [[buffer(2)]],
                        uint i [[thread_position_in_grid]])
{
    if (i >= pp.numGaussians) return;
    GaussianParams g = params[i];
    float o = sm_sigmoid(g.posOpacity.w);
    float maxLog = max(g.scaleOwner.x, max(g.scaleOwner.y, g.scaleOwner.z));
    float s = g.posOpacity.x + g.posOpacity.y + g.posOpacity.z + g.scaleOwner.x + g.scaleOwner.y +
              g.scaleOwner.z + g.rotation.x + g.rotation.y + g.rotation.z + g.rotation.w + g.color.x;
    bool ok = sp_isfinite(s) && (o >= pp.minOpacity) && (exp(maxLog) <= pp.maxScale);
    keep[i] = ok ? 1u : 0u;
}

kernel void compact_scatter(device const GaussianParams* srcP [[buffer(0)]],
                            device const GaussianParams* srcM [[buffer(1)]],
                            device const GaussianParams* srcV [[buffer(2)]],
                            device GaussianParams* dstP       [[buffer(3)]],
                            device GaussianParams* dstM       [[buffer(4)]],
                            device GaussianParams* dstV       [[buffer(5)]],
                            device const uint* keep           [[buffer(6)]],
                            device const uint* dstIndex       [[buffer(7)]],
                            constant uint& count              [[buffer(8)]],
                            device const float* srcTexP       [[buffer(9)]],
                            device const float* srcTexM       [[buffer(10)]],
                            device const float* srcTexV       [[buffer(11)]],
                            device float* dstTexP             [[buffer(12)]],
                            device float* dstTexM             [[buffer(13)]],
                            device float* dstTexV             [[buffer(14)]],
                            constant uint& shFloats           [[buffer(15)]],
                            uint i [[thread_position_in_grid]])
{
    if (i >= count) return;
    if (keep[i] == 0u) return;
    uint d = dstIndex[i];
    dstP[d] = srcP[i];
    dstM[d] = srcM[i];
    dstV[d] = srcV[i];
    // v8.3: surfel textures removed; the texture bindings are 1-surfel placeholders (not copied).
    // v9 experiment: with shFloats > 0 they carry the degree-1 SH colour (+ moments), moved with the Gaussian.
    for (uint k = 0u; k < shFloats; ++k) {
        dstTexP[d * shFloats + k] = srcTexP[i * shFloats + k];
        dstTexM[d * shFloats + k] = srcTexM[i * shFloats + k];
        dstTexV[d * shFloats + k] = srcTexV[i * shFloats + k];
    }
}

// Applies per-keyframe rigid corrections to the Gaussians each keyframe spawned.
// scaleOwner.w stores (owner keyframe id << SP_LEVEL_BITS) + voxel level.
kernel void apply_corrections(device GaussianParams* params        [[buffer(0)]],
                              device const KFCorrection* corr      [[buffer(1)]],
                              constant uint& count                 [[buffer(2)]],
                              constant uint& numKeyframes          [[buffer(3)]],
                              uint i [[thread_position_in_grid]])
{
    if (i >= count) return;
    GaussianParams g = params[i];
    float ownerF = g.scaleOwner.w;
    if (!(ownerF >= 0.0f)) return;
    uint owner = uint(ownerF + 0.5f) >> SP_LEVEL_BITS;
    if (owner >= numKeyframes) return;
    KFCorrection c = corr[owner];
    if (c.active == 0u) return;
    float3 p = float3(g.posOpacity.x, g.posOpacity.y, g.posOpacity.z);
    float3 pn = sp_xform(c.row0, c.row1, c.row2, p);
    g.posOpacity = float4(pn.x, pn.y, pn.z, g.posOpacity.w);
    g.rotation = sp_quat_mul(c.quat, g.rotation);
    params[i] = g;
}

// ---------------------------------------------------------------- v5: high-resolution keyframe copy

// Camera YCbCr (1920x1440) -> HR luma (r8, hrW x hrH) + chroma (rg8, hrW/2 x hrH/2). At exactly 2x the
// bilinear tap in the middle of each 2x2 block is the box average. Dispatch over the luma size.
kernel void ingest_hr(texture2d<float, access::sample> camY    [[texture(0)]],
                      texture2d<float, access::sample> camCbCr [[texture(1)]],
                      texture2d<float, access::write> outY     [[texture(2)]],
                      texture2d<float, access::write> outCbCr  [[texture(3)]],
                      uint2 gid [[thread_position_in_grid]])
{
    uint W = outY.get_width(), H = outY.get_height();
    if (gid.x >= W || gid.y >= H) return;
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = float2((float(gid.x) + 0.5f) / float(W), (float(gid.y) + 0.5f) / float(H));
    outY.write(float4(camY.sample(lin, uv).r, 0.0f, 0.0f, 0.0f), gid);
    if ((gid.x & 1u) == 0u && (gid.y & 1u) == 0u) {
        uint2 c = uint2(gid.x / 2u, gid.y / 2u);
        if (c.x < outCbCr.get_width() && c.y < outCbCr.get_height()) {
            float2 uvc = float2((float(c.x) + 0.5f) / float(outCbCr.get_width()), (float(c.y) + 0.5f) / float(outCbCr.get_height()));
            float4 cc = camCbCr.sample(lin, uvc);
            outCbCr.write(float4(cc.x, cc.y, 0.0f, 0.0f), c);
        }
    }
}

static inline float3 sp_hr_rgb(texture2d<float, access::read> hY, texture2d<float, access::read> hC, uint2 p) {
    float y = hY.read(p).r;
    uint2 c = uint2(min(p.x / 2u, hC.get_width() - 1u), min(p.y / 2u, hC.get_height() - 1u));
    float4 cbcr = hC.read(c);
    return saturate(sp_ycbcr_to_rgb(y, cbcr.x, cbcr.y));
}

// v5 detail seeds (after an HR crop iteration; = simulator detailSeeds). One thread per block x block
// crop pixels: the covered (alpha > 0.9) pixel with the largest mean |photo - exposure(render)| above
// errThreshold whose HR photo gradient exceeds texThreshold. Its rendered surface point (rendered depth /
// alpha, checked against the keyframe's LiDAR) gets a small Gaussian (sigma = scale x HR pixel footprint,
// flattened along the rendered normal, colour = what the photo needs, opacity opacityLogit), at most one per
// detail voxel (level SP_DETAIL_LEVEL in the voxel hash) and at most maxSeeds per pass.
kernel void detail_seeds(device const float4* renderColor        [[buffer(0)]],
                         device const float* renderDepth         [[buffer(1)]],
                         device GaussianParams* params           [[buffer(2)]],
                         device GaussianParams* adamM            [[buffer(3)]],
                         device GaussianParams* adamV            [[buffer(4)]],
                         device atomic_uint* counts              [[buffer(5)]],
                         constant DetailParams& dp               [[buffer(6)]],
                         device atomic_uint* voxelTable          [[buffer(7)]],
                         device float* texParams                 [[buffer(8)]],
                         device float* texM                      [[buffer(9)]],
                         device float* texV                      [[buffer(10)]],
                         texture2d<float, access::read> hrY      [[texture(0)]],
                         texture2d<float, access::read> hrC      [[texture(1)]],
                         texture2d<float, access::read> depthMap [[texture(2)]],   // training-res LiDAR
                         array<texture2d<float, access::read>, SP_DETAIL_VIEWS> vY [[texture(3)]],  // v5.1 other views
                         array<texture2d<float, access::read>, SP_DETAIL_VIEWS> vC [[texture(6)]],
                         array<texture2d<float, access::read>, SP_DETAIL_VIEWS> vD [[texture(9)]],
                         uint2 gid [[thread_position_in_grid]])
{
    uint rejectFlag = 0u, noViewFlag = 0u;
    uint W = dp.imageSize.x, H = dp.imageSize.y, B = max(1u, dp.block);
    bool add = false;
    GaussianParams g;
    if (gid.x < W / B && gid.y < H / B) {
        float best = 0.0f;
        uint2 bp = uint2(0u);
        for (uint yy = 0u; yy < B; ++yy) {
            for (uint xx = 0u; xx < B; ++xx) {
                uint x = gid.x * B + xx, y = gid.y * B + yy;
                if (x < 1u || y < 1u || x + 1u >= W || y + 1u >= H) continue;
                float4 c = renderColor[y * W + x];
                if (c.w < 0.9f) continue;
                uint2 hp = uint2(x + dp.cropOrigin.x, y + dp.cropOrigin.y);
                float3 t = sp_hr_rgb(hrY, hrC, hp);
                float e = (fabs(dp.expGain.x * c.x + dp.expOffset.x - t.x) + fabs(dp.expGain.y * c.y + dp.expOffset.y - t.y) +
                           fabs(dp.expGain.z * c.z + dp.expOffset.z - t.z)) * (1.0f / 3.0f);
                if (e < dp.errThreshold || e <= best) continue;
                float3 gx = sp_hr_rgb(hrY, hrC, uint2(hp.x + 1u, hp.y)) - sp_hr_rgb(hrY, hrC, uint2(hp.x - 1u, hp.y));
                float3 gy = sp_hr_rgb(hrY, hrC, uint2(hp.x, hp.y + 1u)) - sp_hr_rgb(hrY, hrC, uint2(hp.x, hp.y - 1u));
                float grad = (fabs(gx.x) + fabs(gx.y) + fabs(gx.z) + fabs(gy.x) + fabs(gy.y) + fabs(gy.z)) * (1.0f / 6.0f);
                if (grad < dp.texThreshold) continue;
                best = e;
                bp = uint2(x, y);
            }
        }
        if (best > 0.0f) {
            uint pix = bp.y * W + bp.x;
            float a = renderColor[pix].w;
            float d = renderDepth[pix] / max(a, 1.0e-4f);
            uint2 hp = uint2(bp.x + dp.cropOrigin.x, bp.y + dp.cropOrigin.y);
            uint2 dq = uint2(min((float(hp.x) + 0.5f) * dp.depthScale, float(depthMap.get_width() - 1u)),
                             min((float(hp.y) + 0.5f) * dp.depthScale, float(depthMap.get_height() - 1u)));
            float ld = depthMap.read(dq).r;
            bool ok = d > dp.minDepth && (!(ld > 0.0f) || fabs(ld - d) <= dp.depthTol + 0.02f * ld);
            float4 K = dp.cropIntrinsics;
            float3 pc = float3((float(bp.x) - K.z) / K.x * d, (float(bp.y) - K.w) / K.y * d, d);
            float3 pw = sp_xform(dp.camRow0, dp.camRow1, dp.camRow2, pc);
            float vs = dp.voxel;
            if (ok && dp.numViews > 0u) {
                // v5.1 multi-view check: does another keyframe's photo show the same colour at this surface point?
                float3 tc = sp_hr_rgb(hrY, hrC, hp);
                uint sup = 0u, con = 0u;
                for (uint v = 0u; v < min(dp.numViews, uint(SP_DETAIL_VIEWS)); ++v) {
                    float3 q = sp_xform(dp.vRow0[v], dp.vRow1[v], dp.vRow2[v], pw);
                    if (!(q.z > dp.minDepth)) continue;
                    float4 Kv = dp.vIntrinsics[v];
                    int ui = int(floor(Kv.x * q.x / q.z + Kv.z + 0.5f)), vi = int(floor(Kv.y * q.y / q.z + Kv.w + 0.5f));
                    int hw = int(vY[v].get_width()), hh = int(vY[v].get_height());
                    if (ui < 1 || vi < 1 || ui >= hw - 1 || vi >= hh - 1) continue;
                    uint2 dq2 = uint2(min((float(ui) + 0.5f) * dp.viewDepthScale, float(vD[v].get_width() - 1u)),
                                      min((float(vi) + 0.5f) * dp.viewDepthScale, float(vD[v].get_height() - 1u)));
                    float vd = vD[v].read(dq2).r;
                    if (!(vd > 0.0f) || fabs(vd - q.z) > 0.03f + 0.03f * q.z) continue;     // occluded / unknown
                    float3 lo = float3(1.0e9f), hi = float3(-1.0e9f);
                    for (int oy = -1; oy <= 1; ++oy)
                        for (int ox = -1; ox <= 1; ++ox) {
                            float3 c = sp_hr_rgb(vY[v], vC[v], uint2(uint(ui + ox), uint(vi + oy)));
                            lo = float3(min(lo.x, c.x), min(lo.y, c.y), min(lo.z, c.z));
                            hi = float3(max(hi.x, c.x), max(hi.y, c.y), max(hi.z, c.z));
                        }
                    float tol = dp.verifyTol;
                    bool agree = tc.x >= lo.x - tol && tc.x <= hi.x + tol && tc.y >= lo.y - tol && tc.y <= hi.y + tol &&
                                 tc.z >= lo.z - tol && tc.z <= hi.z + tol;
                    if (agree) sup += 1u; else con += 1u;
                }
                if (sup + con == 0u) { ok = false; noViewFlag = 1u; }            // nobody else sees it yet: later
                else if (sup < dp.verifyNeed || con > sup) { ok = false; rejectFlag = 1u; }
            }
            if (ok) ok = sp_voxel_claim(voxelTable, dp.voxelMask, int(floor(pw.x / vs)), int(floor(pw.y / vs)),
                                        int(floor(pw.z / vs)), uint(SP_DETAIL_LEVEL));
            if (ok) {
                // rendered normal from the neighbours' surface points (camera space)
                float3 nb[4];
                const int2 off[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
                for (uint k = 0u; k < 4u; ++k) {
                    uint2 q = uint2(uint(int(bp.x) + off[k].x), uint(int(bp.y) + off[k].y));
                    float aa = renderColor[q.y * W + q.x].w;
                    float dd = aa > 0.5f ? renderDepth[q.y * W + q.x] / aa : d;
                    nb[k] = float3((float(q.x) - K.z) / K.x * dd, (float(q.y) - K.w) / K.y * dd, dd);
                }
                float3 n = cross(nb[1] - nb[0], nb[3] - nb[2]);
                float nl = length(n);
                float sigma = dp.scale * d / K.x;
                float ls = log(sigma), lsz = ls;
                float4 q = float4(1.0f, 0.0f, 0.0f, 0.0f);
                if (nl > 1.0e-12f) {
                    float3 nw = sp_rotate(dp.camRow0, dp.camRow1, dp.camRow2, n / nl);
                    q = sp_quat_from_z(nw);
                    lsz = log(max(sigma * dp.normalFlatten, 1.0e-4f));
                }
                float3 t = sp_hr_rgb(hrY, hrC, hp);
                float3 col = float3(saturate((t.x - dp.expOffset.x) / max(dp.expGain.x, 1.0e-3f)),
                                    saturate((t.y - dp.expOffset.y) / max(dp.expGain.y, 1.0e-3f)),
                                    saturate((t.z - dp.expOffset.z) / max(dp.expGain.z, 1.0e-3f)));
                g.posOpacity = float4(pw.x, pw.y, pw.z, dp.opacityLogit);
                g.scaleOwner = float4(ls, ls, lsz, float((dp.ownerIndex << SP_LEVEL_BITS) + uint(SP_DETAIL_LEVEL)));
                g.rotation = q;
                g.color = float4(col.x, col.y, col.z, 0.0f);
                add = true;
            }
        }
    }
    // budget: one atomic per SIMD-group on the detail counter, then the shared append cursor
    uint flag = add ? 1u : 0u;
    uint rank = simd_prefix_exclusive_sum(flag);
    uint total = simd_sum(flag);
    uint quota = 0u, base = 0u;
    uint rejTotal = simd_sum(rejectFlag), noViewTotal = simd_sum(noViewFlag);
    if (simd_is_first()) {
        if (rejTotal > 0u) atomic_fetch_add_explicit(&counts[SP_COUNT_DETAIL_REJECT], rejTotal, memory_order_relaxed);
        if (noViewTotal > 0u) atomic_fetch_add_explicit(&counts[SP_COUNT_DETAIL_NOVIEW], noViewTotal, memory_order_relaxed);
    }
    if (simd_is_first() && total > 0u) {
        uint used = atomic_fetch_add_explicit(&counts[SP_COUNT_DETAIL], total, memory_order_relaxed);
        quota = used >= dp.maxSeeds ? 0u : min(total, dp.maxSeeds - used);
        if (quota > 0u) base = atomic_fetch_add_explicit(&counts[SP_COUNT_APPEND], quota, memory_order_relaxed);
    }
    quota = simd_broadcast_first(quota);
    base = simd_broadcast_first(base);
    if (add && rank < quota) {
        uint idx = base + rank;
        if (idx < dp.capacity) {
            params[idx] = g;
            GaussianParams z;
            z.posOpacity = float4(0.0f);
            z.scaleOwner = float4(0.0f);
            z.rotation = float4(0.0f);
            z.color = float4(0.0f);
            adamM[idx] = z;
            adamV[idx] = z;
            (void)texParams; (void)texM; (void)texV;   // v8.3: placeholders, not written
        }
    }
}
