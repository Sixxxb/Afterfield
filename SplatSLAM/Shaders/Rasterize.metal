// Rasterize.metal — v7.0 tile-based differentiable 2DGS + GStex rasterizer (forward + backward).
#include "MetalCommon.h"

#define SP_BATCH     128     // 128 surfels per forward batch (~8.5 KB threadgroup memory)
#define SP_BWD_BATCH 24      // 24 instances x 8 SGs x 13 floats = 9.98 KB threadgroup memory

static inline float3 sp_sample_tex4(device const float* texParams, uint gi, float u, float v,
                                    thread int& x0, thread int& y0,
                                    thread float& fx, thread float& fy,
                                    thread float& txClamped, thread float& tyClamped)
{
    const float invSpan = 3.0f / (2.0f * SP_TEX_RADIUS);
    float rawX = (u + SP_TEX_RADIUS) * invSpan;
    float rawY = (v + SP_TEX_RADIUS) * invSpan;
    txClamped = clamp(rawX, 0.0f, 3.0f);
    tyClamped = clamp(rawY, 0.0f, 3.0f);
    x0 = min(int(floor(txClamped)), 2);
    y0 = min(int(floor(tyClamped)), 2);
    fx = txClamped - float(x0);
    fy = tyClamped - float(y0);
    uint base = gi * uint(SP_TEX_FLOATS);
    uint i00 = base + uint(y0 * 4 + x0) * 3u;
    uint i10 = base + uint(y0 * 4 + (x0 + 1)) * 3u;
    uint i01 = base + uint((y0 + 1) * 4 + x0) * 3u;
    uint i11 = base + uint((y0 + 1) * 4 + (x0 + 1)) * 3u;
    float w00 = (1.0f - fx) * (1.0f - fy);
    float w10 = fx * (1.0f - fy);
    float w01 = (1.0f - fx) * fy;
    float w11 = fx * fy;
    float r = w00 * texParams[i00 + 0u] + w10 * texParams[i10 + 0u] + w01 * texParams[i01 + 0u] + w11 * texParams[i11 + 0u];
    float g = w00 * texParams[i00 + 1u] + w10 * texParams[i10 + 1u] + w01 * texParams[i01 + 1u] + w11 * texParams[i11 + 1u];
    float b = w00 * texParams[i00 + 2u] + w10 * texParams[i10 + 2u] + w01 * texParams[i01 + 2u] + w11 * texParams[i11 + 2u];
    return float3(r, g, b);
}

kernel void render_forward(device const uint2* ranges           [[buffer(0)]],
                           device const uint* sortedValues      [[buffer(1)]],
                           device const uint* instGaussian      [[buffer(2)]],
                           device const ProjectedSplat* splats  [[buffer(3)]],
                           constant RasterCamera& cam           [[buffer(4)]],
                           device float4* outColor              [[buffer(5)]],
                           device float* outDepth               [[buffer(6)]],
                           device float* outFinalT              [[buffer(7)]],
                           device uint* outLast                 [[buffer(8)]],
                           device float2* outDistDepth          [[buffer(9)]],   // v7.0: (sum w_i s_i, sum w_i s_i^2) or (-1, 0)
                           device const float* texParams        [[buffer(10)]],
                           uint2 tgid [[threadgroup_position_in_grid]],
                           uint2 ltid [[thread_position_in_threadgroup]],
                           uint tidx  [[thread_index_in_threadgroup]])
{
    threadgroup float4 shH0[SP_BATCH];
    threadgroup float4 shH1[SP_BATCH];
    threadgroup float4 shH2[SP_BATCH];
    threadgroup float4 shCol[SP_BATCH];
    threadgroup uint   shGi[SP_BATCH];
    threadgroup atomic_uint doneCount;

    uint W = cam.imageSize.x;
    uint H = cam.imageSize.y;
    uint px = tgid.x * SP_TILE + ltid.x;
    uint py = tgid.y * SP_TILE + ltid.y;
    bool inside = px < W && py < H;
    uint tileId = tgid.y * cam.tileGrid.x + tgid.x;
    uint2 range = ranges[tileId];
    uint total = (range.y > range.x) ? (range.y - range.x) : 0u;
    total = min(total, max(cam.maxTileInstances, 256u));
    uint numBatches = (total + SP_BATCH - 1u) / SP_BATCH;
    float pxf = float(px);
    float pyf = float(py);
    bool useTex = (cam.useTex != 0u);

    float T = 1.0f;
    float cr = 0.0f, cg = 0.0f, cb = 0.0f, depth = 0.0f, distS = 0.0f, distQ = 0.0f;
    uint last = 0u;
    uint contribCount = 0u;
    bool done = !inside;

    for (uint b = 0u; b < numBatches; ++b) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tidx == 0u) atomic_store_explicit(&doneCount, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (done) atomic_fetch_add_explicit(&doneCount, 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (atomic_load_explicit(&doneCount, memory_order_relaxed) == SP_TILE_PIXELS) break;

        if (tidx < uint(SP_BATCH)) {
            uint idx = range.x + b * SP_BATCH + tidx;
            if (idx < range.x + total) {
                uint gi = instGaussian[sortedValues[idx]];
                ProjectedSplat s = splats[gi];
                shH0[tidx] = s.h0;
                shH1[tidx] = s.h1;
                shH2[tidx] = s.h2;
                shCol[tidx] = s.color;
                shGi[tidx] = gi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint cnt = min(uint(SP_BATCH), total - b * SP_BATCH);
        for (uint j = 0u; j < cnt; ++j) {
            if (done) break;
            if (cam.rowSkip != 0u) {                 // v9 Phase 2b: outside the surfel's row range (cheap, row-coherent)
                half2 yr = as_type<half2>(shCol[j].w);
                if (pyf < float(yr.x) || pyf > float(yr.y)) continue;
            }
            float4 h0 = shH0[j];
            float4 h1 = shH1[j];
            float4 h2 = shH2[j];
            float op = h2.w;
            float invZ = 1.0f / h2.z;
            float mx = h0.z * invZ;
            float my = h1.z * invZ;
            float dxS = pxf - mx;
            float dyS = pyf - my;
            float dScr2 = (dxS * dxS + dyS * dyS) * SP_LP_INV_VAR;

            float3 a = float3(pxf * h2.x - h0.x, pxf * h2.y - h0.y, pxf * h2.z - h0.z);
            float3 bv = float3(pyf * h2.x - h1.x, pyf * h2.y - h1.y, pyf * h2.z - h1.z);
            float ku = a.y * bv.z - a.z * bv.y;
            float kv = a.z * bv.x - a.x * bv.z;
            float kw = a.x * bv.y - a.y * bv.x;

            float u = 0.0f, v = 0.0f, zHit = h2.z;
            float dObj2 = 1.0e20f;
            if (fabs(kw) > 1.0e-7f) {
                float invKw = 1.0f / kw;
                u = ku * invKw;
                v = kv * invKw;
                zHit = h2.x * u + h2.y * v + h2.z;
                if (zHit > cam.nearZ) dObj2 = u * u + v * v;
            }

            bool useObj = (dObj2 <= dScr2);
            float rho = useObj ? dObj2 : dScr2;
            if (rho > h1.w) continue;
            float alpha = min(0.99f, op * exp(-0.5f * rho));
            if (alpha < (1.0f / 255.0f)) continue;
            float testT = T * (1.0f - alpha);
            if (testT < 0.0001f) { done = true; break; }

            float w = alpha * T;
            float4 c = shCol[j];
            float3 rgb = float3(c.x, c.y, c.z);
            if (useTex) {
                int x0, y0;
                float fx, fy, tcX, tcY;
                float uTex = useObj ? u : 0.0f;
                float vTex = useObj ? v : 0.0f;
                rgb += sp_sample_tex4(texParams, shGi[j], uTex, vTex, x0, y0, fx, fy, tcX, tcY);
            }
            float zUse = useObj ? zHit : h2.z;
            cr += rgb.x * w;
            cg += rgb.y * w;
            cb += rgb.z * w;
            depth += zUse * w;
            float sHit = zUse / (zUse + 1.0f);
            distS += sHit * w;
            distQ += sHit * sHit * w;
            T = testT;
            last = range.x + b * SP_BATCH + j + 1u;
            contribCount += 1u;
        }
    }

    if (inside) {
        uint pix = py * W + px;
        outColor[pix] = float4(cr, cg, cb, 1.0f - T);
        outDepth[pix] = depth;
        outFinalT[pix] = T;
        outLast[pix] = last;
        outDistDepth[pix] = (contribCount >= 2u) ? float2(distS, distQ) : float2(-1.0f, 0.0f);
    }
}

kernel void render_backward(device const uint2* ranges           [[buffer(0)]],
                            device const uint* sortedValues      [[buffer(1)]],
                            device const uint* instGaussian      [[buffer(2)]],
                            device const ProjectedSplat* splats  [[buffer(3)]],
                            constant RasterCamera& cam           [[buffer(4)]],
                            device const float* finalT           [[buffer(5)]],
                            device const uint* lastContrib       [[buffer(6)]],
                            device const float4* dLdPixel        [[buffer(7)]],
                            device float* instGrad               [[buffer(8)]],
                            device const float2* outDistDepth    [[buffer(9)]],
                            device const float* dLdT             [[buffer(10)]],
                            constant uchar* tileActive           [[buffer(11)]],
                            device const float* texParams        [[buffer(12)]],
                            device atomic_float* texGrad         [[buffer(13)]],
                            device const GaussianParams* adamM   [[buffer(14)]],
                            uint2 tgid [[threadgroup_position_in_grid]],
                            uint2 ltid [[thread_position_in_threadgroup]],
                            uint tidx  [[thread_index_in_threadgroup]],
                            uint lane  [[thread_index_in_simdgroup]],
                            uint sg    [[simdgroup_index_in_threadgroup]])
{
    threadgroup float4 shH0[SP_BWD_BATCH];
    threadgroup float4 shH1[SP_BWD_BATCH];
    threadgroup float4 shH2[SP_BWD_BATCH];
    threadgroup float4 shCol[SP_BWD_BATCH];
    threadgroup uint   shInst[SP_BWD_BATCH];
    threadgroup uint   shGi[SP_BWD_BATCH];
    threadgroup uint   shFrz[SP_BWD_BATCH];   // v9 Phase 2: 1 = frozen this iteration (blend only, no gradient)
    threadgroup uint   shMax[8];
    threadgroup float  partial[8 * SP_BWD_BATCH * SP_IGRAD_STRIDE];   // 9.98 KB

    uint W = cam.imageSize.x;
    uint H = cam.imageSize.y;
    uint px = tgid.x * SP_TILE + ltid.x;
    uint py = tgid.y * SP_TILE + ltid.y;
    bool inside = px < W && py < H;
    uint pix = py * W + px;
    uint tileId = tgid.y * cam.tileGrid.x + tgid.x;
    uint2 range = ranges[tileId];
    float pxf = float(px);
    float pyf = float(py);
    bool useTex = (cam.useTex != 0u);

    float T = 1.0f;
    uint last = 0u;
    float4 dP = float4(0.0f);
    float totalA = 0.0f;
    float totalS = -1.0f;
    float totalQ = 0.0f;
    float extraDT = 0.0f;
    if (inside) {
        T = finalT[pix];
        last = lastContrib[pix];
        dP = dLdPixel[pix];
        totalA = 1.0f - T;
        float2 dsq = outDistDepth[pix];
        totalS = dsq.x;
        totalQ = dsq.y;
        extraDT = dLdT[pix];
    }

    uint m = simd_max(last);
    if (lane == 0u) shMax[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint maxLast = 0u;
    for (uint k = 0u; k < 8u; ++k) maxLast = max(maxLast, shMax[k]);
    uint total = (maxLast > range.x) ? (maxLast - range.x) : 0u;
    uint numBatches = (total + SP_BWD_BATCH - 1u) / SP_BWD_BATCH;

    float accR = 0.0f, accG = 0.0f, accB = 0.0f, accD = 0.0f;
    float lastAlpha = 0.0f, lastR = 0.0f, lastG = 0.0f, lastB = 0.0f, lastDepth = 0.0f;
    float bgDot = (cam.background.x * dP.x + cam.background.y * dP.y + cam.background.z * dP.z + extraDT) * T;
    bool tileDistOn = (cam.distWeight > 0.0f) && (cam.useDistMask == 0u || tileActive[tileId] != 0u);
    // Smooth L2 depth distortion A*Q - S^2: strictly 0 on single layers (totalS < 0) and on coplanar tilted planes
    float distVar = (totalS >= 0.0f) ? (totalA * totalQ - totalS * totalS) : 0.0f;
    float lamDist = (tileDistOn && distVar > 1.0e-9f) ? cam.distWeight : 0.0f;
    float sufDistDot = 0.0f;

    const float texScale = 3.0f / (2.0f * SP_TEX_RADIUS);

    for (uint b = 0u; b < numBatches; ++b) {
        uint hi = maxLast - b * SP_BWD_BATCH;
        uint cnt = min(uint(SP_BWD_BATCH), hi - range.x);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tidx < cnt) {
            uint u = sortedValues[hi - 1u - tidx];
            uint gi = instGaussian[u];
            ProjectedSplat s = splats[gi];
            shInst[tidx] = u;
            shGi[tidx] = gi;
            shFrz[tidx] = (cam.useFreeze != 0u &&
                           sp_frozen_now(adamM[gi].scaleOwner.w, gi, cam.freezeIter, cam.freezeWakeMask)) ? 1u : 0u;
            shH0[tidx] = s.h0;
            shH1[tidx] = s.h1;
            shH2[tidx] = s.h2;
            shCol[tidx] = s.color;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0u; j < cnt; ++j) {
            uint idx = hi - 1u - j;
            uint gi = shGi[j];
            float4 h0 = shH0[j];
            float4 h1 = shH1[j];
            float4 h2 = shH2[j];
            float4 colBase = shCol[j];
            float op = h2.w;
            bool frz = shFrz[j] != 0u;      // uniform over the threadgroup: no divergence in the simd_sums below
            // v9 Phase 2b: this SIMD-group's two pixel rows lie outside the surfel's row range -> nothing to blend or
            // differentiate here (every lane would get contrib = false). Uniform per SIMD-group; zero its partial.
            if (cam.rowSkip != 0u) {
                half2 yr = as_type<half2>(colBase.w);
                float sgRow = float(tgid.y * SP_TILE + 2u * sg);
                if (float(yr.y) < sgRow || float(yr.x) > sgRow + 1.0f) {
                    if (lane == 0u) {
                        uint base = (sg * SP_BWD_BATCH + j) * SP_IGRAD_STRIDE;
                        for (uint k = 0u; k < uint(SP_IGRAD_STRIDE); ++k) partial[base + k] = 0.0f;
                    }
                    continue;
                }
            }

            bool contrib = inside && (idx < last);
            float invZ = 1.0f / h2.z;
            float mx = h0.z * invZ;
            float my = h1.z * invZ;
            float dxS = pxf - mx;
            float dyS = pyf - my;
            float dScr2 = (dxS * dxS + dyS * dyS) * SP_LP_INV_VAR;

            float3 a = float3(pxf * h2.x - h0.x, pxf * h2.y - h0.y, pxf * h2.z - h0.z);
            float3 bv = float3(pyf * h2.x - h1.x, pyf * h2.y - h1.y, pyf * h2.z - h1.z);
            float ku = a.y * bv.z - a.z * bv.y;
            float kv = a.z * bv.x - a.x * bv.z;
            float kw = a.x * bv.y - a.y * bv.x;

            float u = 0.0f, v = 0.0f, invKw = 0.0f, zHit = h2.z;
            float dObj2 = 1.0e20f;
            if (contrib && fabs(kw) > 1.0e-7f) {
                invKw = 1.0f / kw;
                u = ku * invKw;
                v = kv * invKw;
                zHit = h2.x * u + h2.y * v + h2.z;
                if (zHit > cam.nearZ) dObj2 = u * u + v * v;
            }

            bool useObj = (dObj2 <= dScr2);
            float rho = useObj ? dObj2 : dScr2;
            float G = 0.0f, alpha = 0.0f;
            if (contrib) {
                if (rho > h1.w) {
                    contrib = false;
                } else {
                    G = exp(-0.5f * rho);
                    alpha = min(0.99f, op * G);
                    if (alpha < (1.0f / 255.0f)) contrib = false;
                }
            }

            float gH00 = 0.0f, gH01 = 0.0f, gH02 = 0.0f;
            float gH10 = 0.0f, gH11 = 0.0f, gH12 = 0.0f;
            float gH20 = 0.0f, gH21 = 0.0f, gH22 = 0.0f;
            float gO = 0.0f, gR = 0.0f, gG = 0.0f, gBl = 0.0f;

            int tx0 = 0, ty0 = 0;
            float tfx = 0.0f, tfy = 0.0f;
            float wRgbR = 0.0f, wRgbG = 0.0f, wRgbB = 0.0f;

            if (contrib) {
                T = T / (1.0f - alpha);
                float w = alpha * T;
                wRgbR = w * dP.x;
                wRgbG = w * dP.y;
                wRgbB = w * dP.z;
                if (!frz) {
                    gR = wRgbR;
                    gG = wRgbG;
                    gBl = wRgbB;
                }

                float3 rgb = float3(colBase.x, colBase.y, colBase.z);
                float gTexU = 0.0f, gTexV = 0.0f;
                if (useTex) {
                    float tcX, tcY;
                    float uTex = useObj ? u : 0.0f;
                    float vTex = useObj ? v : 0.0f;
                    rgb += sp_sample_tex4(texParams, gi, uTex, vTex, tx0, ty0, tfx, tfy, tcX, tcY);
                    if (useObj) {
                        uint baseT = gi * uint(SP_TEX_FLOATS);
                        uint i00 = baseT + uint(ty0 * 4 + tx0) * 3u;
                        uint i10 = baseT + uint(ty0 * 4 + (tx0 + 1)) * 3u;
                        uint i01 = baseT + uint((ty0 + 1) * 4 + tx0) * 3u;
                        uint i11 = baseT + uint((ty0 + 1) * 4 + (tx0 + 1)) * 3u;
                        float rawX = (u + SP_TEX_RADIUS) * texScale;
                        float rawY = (v + SP_TEX_RADIUS) * texScale;
                        if (rawX > 0.0f && rawX < 3.0f) {
                            float dRx = (1.0f - tfy) * (texParams[i10 + 0u] - texParams[i00 + 0u]) + tfy * (texParams[i11 + 0u] - texParams[i01 + 0u]);
                            float dGx = (1.0f - tfy) * (texParams[i10 + 1u] - texParams[i00 + 1u]) + tfy * (texParams[i11 + 1u] - texParams[i01 + 1u]);
                            float dBx = (1.0f - tfy) * (texParams[i10 + 2u] - texParams[i00 + 2u]) + tfy * (texParams[i11 + 2u] - texParams[i01 + 2u]);
                            gTexU = (wRgbR * dRx + wRgbG * dGx + wRgbB * dBx) * texScale;
                        }
                        if (rawY > 0.0f && rawY < 3.0f) {
                            float dRy = (1.0f - tfx) * (texParams[i01 + 0u] - texParams[i00 + 0u]) + tfx * (texParams[i11 + 0u] - texParams[i10 + 0u]);
                            float dGy = (1.0f - tfx) * (texParams[i01 + 1u] - texParams[i00 + 1u]) + tfx * (texParams[i11 + 1u] - texParams[i10 + 1u]);
                            float dBy = (1.0f - tfx) * (texParams[i01 + 2u] - texParams[i00 + 2u]) + tfx * (texParams[i11 + 2u] - texParams[i10 + 2u]);
                            gTexV = (wRgbR * dRy + wRgbG * dGy + wRgbB * dBy) * texScale;
                        }
                    }
                }

                float zUse = useObj ? zHit : h2.z;
                float gZ = w * dP.w;

                accR = lastAlpha * lastR + (1.0f - lastAlpha) * accR;
                accG = lastAlpha * lastG + (1.0f - lastAlpha) * accG;
                accB = lastAlpha * lastB + (1.0f - lastAlpha) * accB;
                accD = lastAlpha * lastDepth + (1.0f - lastAlpha) * accD;
                lastAlpha = alpha;
                lastR = rgb.x; lastG = rgb.y; lastB = rgb.z; lastDepth = zUse;

              if (frz) {
                // v9: still feed the distortion suffix the Gaussians in front of it need; skip its own gradient
                if (lamDist > 0.0f) {
                    float invZp1 = 1.0f / (zUse + 1.0f);
                    float sv = zUse * invZp1;
                    sufDistDot += w * max(0.0f, totalQ + totalA * sv * sv - 2.0f * totalS * sv);
                }
              } else {
                float dLdAlpha = ((rgb.x - accR) * dP.x + (rgb.y - accG) * dP.y +
                                  (rgb.z - accB) * dP.z + (zUse - accD) * dP.w) * T - bgDot / (1.0f - alpha);

                if (lamDist > 0.0f) {
                    float invZp1 = 1.0f / (zUse + 1.0f);
                    float sv = zUse * invZp1;
                    float dDist_dw = max(0.0f, totalQ + totalA * sv * sv - 2.0f * totalS * sv);
                    float dDist_dz = 2.0f * w * (totalA * sv - totalS) * invZp1 * invZp1;
                    gZ += lamDist * dDist_dz;
                    dLdAlpha += lamDist * (T * dDist_dw - sufDistDot / (1.0f - alpha));
                    sufDistDot += w * dDist_dw;
                }

                gO = G * dLdAlpha;
                float dLdRho = -0.5f * op * G * dLdAlpha;

                if (useObj) {
                    float gU = 2.0f * u * dLdRho + gTexU + gZ * h2.x;
                    float gV = 2.0f * v * dLdRho + gTexV + gZ * h2.y;
                    gH20 += gZ * u;
                    gH21 += gZ * v;
                    gH22 += gZ;

                    float3 gk = float3(gU * invKw, gV * invKw, -(gU * u + gV * v) * invKw);
                    float3 ga = cross(bv, gk);
                    float3 gb = cross(gk, a);

                    gH00 -= ga.x; gH01 -= ga.y; gH02 -= ga.z;
                    gH10 -= gb.x; gH11 -= gb.y; gH12 -= gb.z;
                    gH20 += pxf * ga.x + pyf * gb.x;
                    gH21 += pxf * ga.y + pyf * gb.y;
                    gH22 += pxf * ga.z + pyf * gb.z;
                } else {
                    float gMx = -2.0f * dxS * SP_LP_INV_VAR * dLdRho;
                    float gMy = -2.0f * dyS * SP_LP_INV_VAR * dLdRho;
                    gH02 += gMx * invZ;
                    gH12 += gMy * invZ;
                    gH22 += gZ - (gMx * mx + gMy * my) * invZ;
                }
              }
            }

            if (!frz && simd_any(contrib)) {
                gH00 = simd_sum(gH00); gH01 = simd_sum(gH01); gH02 = simd_sum(gH02);
                gH10 = simd_sum(gH10); gH11 = simd_sum(gH11); gH12 = simd_sum(gH12);
                gH20 = simd_sum(gH20); gH21 = simd_sum(gH21); gH22 = simd_sum(gH22);
                gO   = simd_sum(gO);
                gR   = simd_sum(gR);   gG   = simd_sum(gG);   gBl  = simd_sum(gBl);

                if (useTex) {
                    uint xMinInv = simd_max(contrib ? (3u - uint(tx0)) : 0u);
                    uint xMax    = simd_max(contrib ? uint(tx0 + 1) : 0u);
                    uint yMinInv = simd_max(contrib ? (3u - uint(ty0)) : 0u);
                    uint yMax    = simd_max(contrib ? uint(ty0 + 1) : 0u);
                    uint xMin = 3u - xMinInv;
                    uint yMin = 3u - yMinInv;
                    uint baseT = gi * uint(SP_TEX_FLOATS);
                    for (uint ty = yMin; ty <= yMax; ++ty) {
                        for (uint tx = xMin; tx <= xMax; ++tx) {
                            float wt = 0.0f;
                            if (contrib) {
                                int ix = int(tx) - tx0;
                                int iy = int(ty) - ty0;
                                if ((ix == 0 || ix == 1) && (iy == 0 || iy == 1)) {
                                    float wx = (ix == 0) ? (1.0f - tfx) : tfx;
                                    float wy = (iy == 0) ? (1.0f - tfy) : tfy;
                                    wt = wx * wy;
                                }
                            }
                            float sr = simd_sum(wt * wRgbR);
                            float sgv = simd_sum(wt * wRgbG);
                            float sb = simd_sum(wt * wRgbB);
                            if (lane == 0u && (sr != 0.0f || sgv != 0.0f || sb != 0.0f)) {
                                uint off = baseT + (ty * 4u + tx) * 3u;
                                atomic_fetch_add_explicit(&texGrad[off + 0u], sr,  memory_order_relaxed);
                                atomic_fetch_add_explicit(&texGrad[off + 1u], sgv, memory_order_relaxed);
                                atomic_fetch_add_explicit(&texGrad[off + 2u], sb,  memory_order_relaxed);
                            }
                        }
                    }
                }
            }
            if (lane == 0u) {
                uint base = (sg * SP_BWD_BATCH + j) * SP_IGRAD_STRIDE;
                partial[base + 0u]  = gH00;
                partial[base + 1u]  = gH01;
                partial[base + 2u]  = gH02;
                partial[base + 3u]  = gH10;
                partial[base + 4u]  = gH11;
                partial[base + 5u]  = gH12;
                partial[base + 6u]  = gH20;
                partial[base + 7u]  = gH21;
                partial[base + 8u]  = gH22;
                partial[base + 9u]  = gO;
                partial[base + 10u] = gR;
                partial[base + 11u] = gG;
                partial[base + 12u] = gBl;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tidx; e < cnt * SP_IGRAD_STRIDE; e += SP_TILE_PIXELS) {
            uint j = e / SP_IGRAD_STRIDE;
            uint k = e - j * SP_IGRAD_STRIDE;
            float acc = 0.0f;
            for (uint s2 = 0u; s2 < 8u; ++s2) acc += partial[(s2 * SP_BWD_BATCH + j) * SP_IGRAD_STRIDE + k];
            instGrad[shInst[j] * SP_IGRAD_STRIDE + k] = acc;
        }
    }

    uint zeroStart = max(maxLast, range.x);
    for (uint idx = zeroStart + tidx; idx < range.y; idx += SP_TILE_PIXELS) {
        uint u = sortedValues[idx];
        for (uint k = 0u; k < uint(SP_IGRAD_STRIDE); ++k) instGrad[u * SP_IGRAD_STRIDE + k] = 0.0f;
    }
}
