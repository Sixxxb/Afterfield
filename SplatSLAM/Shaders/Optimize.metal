// Optimize.metal — photometric + LiDAR depth loss, the fused "preprocess backward + sparse
// Adam" update, and the training preview.
#include "MetalCommon.h"

// L = colorWeight * mean(w_p |C - C*|)  +  depthWeight * mean_valid |D - D*|
// w_p = 1, except noDepthColorWeight where the LiDAR has no depth AND the map renders nothing
// (alpha < 0.3): there the photometric loss would only drag neighbouring Gaussians into holes the
// LiDAR cannot fill (sky, windows, black or far surfaces) and blur them.
// Writes dL/dC (rgb) and dL/dD (w) per pixel. Statistics are reduced per 16x16 tile into
// lossPartials[tile * SP_LOSS_STRIDE + k] (no global atomics); the CPU sums the tiles.
// Dispatch: one 16x16 threadgroup per tile.
kernel void compute_loss(device const float4* renderColor        [[buffer(0)]],
                         device const float* renderDepth         [[buffer(1)]],
                         device float4* dLdPixel                 [[buffer(2)]],
                         device float* lossPartials              [[buffer(3)]],
                         constant LossParams& lp                 [[buffer(4)]],
                         constant uchar* tileActive              [[buffer(5)]],
                         device float* dLdT                      [[buffer(6)]],
                         texture2d<float, access::read> targetColor [[texture(0)]],
                         texture2d<float, access::read> targetDepth [[texture(1)]],
                         texture2d<float, access::read> targetChroma [[texture(2)]],   // v5 crops only
                         uint2 gid  [[thread_position_in_grid]],
                         uint2 tgid [[threadgroup_position_in_grid]],
                         uint tidx  [[thread_index_in_threadgroup]],
                         uint lane  [[thread_index_in_simdgroup]],
                         uint sg    [[simdgroup_index_in_threadgroup]])
{
    threadgroup float shStats[8 * SP_LOSS_COUNT];
    float st[SP_LOSS_COUNT];
    for (uint k = 0u; k < uint(SP_LOSS_COUNT); ++k) st[k] = 0.0f;
    bool tileOn = lp.useMask == 0u || tileActive[tgid.y * lp.tilesX + tgid.x] != 0u;
    if (!tileOn && gid.x < lp.imageSize.x && gid.y < lp.imageSize.y) {
        uint pix = gid.y * lp.imageSize.x + gid.x;
        dLdPixel[pix] = float4(0.0f);
        dLdT[pix] = 0.0f;
    }
    if (tileOn && gid.x < lp.imageSize.x && gid.y < lp.imageSize.y) {
        uint pix = gid.y * lp.imageSize.x + gid.x;
        float4 c = renderColor[pix];
        float3 t;
        float td;
        if (lp.useCrop != 0u) {
            // v5: HR crop -- target from the keyframe's HR luma / chroma, LiDAR from the training-res depth
            uint2 hp = uint2(gid.x + lp.cropOrigin.x, gid.y + lp.cropOrigin.y);
            float y = targetColor.read(hp).r;
            uint2 hc = uint2(min(hp.x / 2u, targetChroma.get_width() - 1u), min(hp.y / 2u, targetChroma.get_height() - 1u));
            float4 cbcr = targetChroma.read(hc);
            t = saturate(sp_ycbcr_to_rgb(y, cbcr.x, cbcr.y));
            uint2 dp = uint2(min((float(hp.x) + 0.5f) * lp.depthScale, float(targetDepth.get_width() - 1u)),
                             min((float(hp.y) + 0.5f) * lp.depthScale, float(targetDepth.get_height() - 1u)));
            td = targetDepth.read(dp).r;
        } else {
            float4 tc = targetColor.read(gid);
            t = float3(tc.x, tc.y, tc.z);
            td = targetDepth.read(gid).r;
        }
        // exposure compensation (v5): photo ~ gain * render + offset; gain = 1, offset = 0 when off
        float3 eg = lp.useExposure != 0u ? float3(lp.expGain.x, lp.expGain.y, lp.expGain.z) : float3(1.0f);
        float3 eo = lp.useExposure != 0u ? float3(lp.expOffset.x, lp.expOffset.y, lp.expOffset.z) : float3(0.0f);
        // gradient: render composited over the (random) background; statistics: black background
        float Tf = 1.0f - c.w;
        float3 c3 = float3(c.x, c.y, c.z);
        float3 bg3 = float3(lp.background.x, lp.background.y, lp.background.z);
        float3 b = eg * c3 + eo + Tf * bg3 - t;
        float3 e3 = eg * c3 + eo - t;
        float w = (!(td > 0.0f) && c.w < 0.3f) ? lp.noDepthColorWeight : 1.0f;
        float s = lp.colorWeight * lp.colorScale * w * lp.invNumPixels * (1.0f / 3.0f);
        float3 sg3 = float3(sign(b.x), sign(b.y), sign(b.z));
        // chain rule through the gain; the backward pass uses background / gain for the T term
        float4 g = float4(s * sg3.x * eg.x, s * sg3.y * eg.y, s * sg3.z * eg.z, 0.0f);
        if (lp.useExposure != 0u) {
            st[SP_LOSS_GEA0 + 0] = s * sg3.x * eg.x * c.x;
            st[SP_LOSS_GEA0 + 1] = s * sg3.y * eg.y * c.y;
            st[SP_LOSS_GEA0 + 2] = s * sg3.z * eg.z * c.z;
            st[SP_LOSS_GEB0 + 0] = s * sg3.x;
            st[SP_LOSS_GEB0 + 1] = s * sg3.y;
            st[SP_LOSS_GEB0 + 2] = s * sg3.z;
        }
        float sq = dot(e3, e3);
        float rd = renderDepth[pix];
        st[SP_LOSS_L1] = fabs(e3.x) + fabs(e3.y) + fabs(e3.z);
        st[SP_LOSS_SQ] = sq;
        st[SP_LOSS_ALPHA] = c.w;
        if (c.w > 0.5f) {
            st[SP_LOSS_COVSQ] = sq;
            st[SP_LOSS_COVCNT] = 1.0f;
        }
        float dT = 0.0f;
        if (td > 0.0f) {
            if (lp.normDepth != 0u) {
                float e = rd - c.w * td;
                float gd = lp.depthWeight * lp.invNumPixels * sign(e);
                g.w = gd;
                dT = gd * td;
                st[SP_LOSS_DEPTH] = fabs(e);
            } else {
                float e = rd - td;
                g.w = lp.depthWeight * lp.invNumPixels * sign(e);
                st[SP_LOSS_DEPTH] = fabs(e);
            }
            st[SP_LOSS_DCOUNT] = 1.0f;
            if (c.w > 0.5f) {
                st[SP_LOSS_COVDEP] = fabs(rd / c.w - td);
                st[SP_LOSS_COVDCNT] = 1.0f;
            }
        }
        dLdPixel[pix] = g;
        dLdT[pix] = dT;
    }
    for (uint k = 0u; k < uint(SP_LOSS_COUNT); ++k) {
        float v = simd_sum(st[k]);
        if (lane == 0u) shStats[sg * uint(SP_LOSS_COUNT) + k] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tidx < uint(SP_LOSS_COUNT)) {
        float acc = 0.0f;
        for (uint k = 0u; k < 8u; ++k) acc += shStats[k * uint(SP_LOSS_COUNT) + tidx];
        lossPartials[(tgid.y * lp.tilesX + tgid.x) * SP_LOSS_STRIDE + tidx] = acc;
    }
}

// Per Gaussian: sum the per-instance 2D gradients of its (contiguous) tile instances, chain them
// to the 14 parameters (SplatMath.h, verified by Tools/gradcheck) and take one Adam step.
// Gaussians that were not visible in this iteration are skipped (sparse Adam: no momentum drift).
static void sp_adam_one(device GaussianParams* params, device GaussianParams* adamM, device GaussianParams* adamV,
                        device const float* instGrad, device const uint* offsets, device const uint* tilesTouched,
                        device const uint* countPtr, constant RasterCamera& cam, constant AdamParams& ap, uint i,
                        device float* texParams, device float* texM, device float* texV, device const float* texGrad,
                        thread float3& poseW, thread float3& poseV, thread float& poseN)
{
    if (i >= cam.numGaussians) return;
    uint cnt = tilesTouched[i];
    if (cnt == 0u) return;
    uint begin = offsets[i];
    uint end = min(begin + cnt, countPtr[0]);
    if (begin >= end) return;

    float g2[SP_IGRAD_STRIDE];
    for (uint k = 0u; k < uint(SP_IGRAD_STRIDE); ++k) g2[k] = 0.0f;
    for (uint u = begin; u < end; ++u) {
        for (uint k = 0u; k < uint(SP_IGRAD_STRIDE); ++k) g2[k] += instGrad[u * SP_IGRAD_STRIDE + k];
    }

    GaussianParams p = params[i];
    SMMat3 W = sp_rows_to_mat(cam.row0, cam.row1, cam.row2);
    SMGaussGrad g = sm_surfel_backward(p.posOpacity.x, p.posOpacity.y, p.posOpacity.z,
                                       p.scaleOwner.x, p.scaleOwner.y, p.scaleOwner.z,
                                       p.rotation.x, p.rotation.y, p.rotation.z, p.rotation.w,
                                       p.posOpacity.w,
                                       W, cam.row0.w, cam.row1.w, cam.row2.w,
                                       cam.intrinsics.x, cam.intrinsics.y, cam.intrinsics.z, cam.intrinsics.w,
                                       g2[0], g2[1], g2[2], g2[3], g2[4], g2[5], g2[6], g2[7], g2[8],
                                       g2[9], g2[10], g2[11], g2[12]);

    float pv[14] = { p.posOpacity.x, p.posOpacity.y, p.posOpacity.z,
                     p.scaleOwner.x, p.scaleOwner.y, p.scaleOwner.z,
                     p.rotation.x, p.rotation.y, p.rotation.z, p.rotation.w,
                     p.posOpacity.w, p.color.x, p.color.y, p.color.z };
    float gv[14] = { g.dpx, g.dpy, g.dpz, g.dlsx, g.dlsy, g.dlsz,
                     g.dqw, g.dqx, g.dqy, g.dqz, g.dOpacityLogit, g.dr, g.dg, g.db };
    float checksum = 0.0f;
    for (uint k = 0u; k < 14u; ++k) checksum += gv[k];
    if (!sp_isfinite(checksum)) return;

    uint level = uint(p.scaleOwner.w + 0.5f) & ((1u << SP_LEVEL_BITS) - 1u);
    bool planar = ap.detailFlatten > 0.0f && level == uint(SP_DETAIL_LEVEL);
    if (planar) {
        float qw = p.rotation.x, qx = p.rotation.y, qy = p.rotation.z, qz = p.rotation.w;
        float qn = sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
        if (qn > 1.0e-9f) { qw /= qn; qx /= qn; qy /= qn; qz /= qn; }
        float3 nrm = float3(2.0f * (qx * qz + qw * qy), 2.0f * (qy * qz - qw * qx), 1.0f - 2.0f * (qx * qx + qy * qy));
        float dn = gv[0] * nrm.x + gv[1] * nrm.y + gv[2] * nrm.z;
        gv[0] -= dn * nrm.x; gv[1] -= dn * nrm.y; gv[2] -= dn * nrm.z;
    }

    if (ap.posePartials > 0.0f) {
        poseV = float3(g.poseVx, g.poseVy, g.poseVz);
        poseW = float3(g.poseWx, g.poseWy, g.poseWz);
        poseN = 1.0f;
    }

    GaussianParams m = adamM[i];
    GaussianParams v = adamV[i];
    float mv[14] = { m.posOpacity.x, m.posOpacity.y, m.posOpacity.z,
                     m.scaleOwner.x, m.scaleOwner.y, m.scaleOwner.z,
                     m.rotation.x, m.rotation.y, m.rotation.z, m.rotation.w,
                     m.posOpacity.w, m.color.x, m.color.y, m.color.z };
    float vv[14] = { v.posOpacity.x, v.posOpacity.y, v.posOpacity.z,
                     v.scaleOwner.x, v.scaleOwner.y, v.scaleOwner.z,
                     v.rotation.x, v.rotation.y, v.rotation.z, v.rotation.w,
                     v.posOpacity.w, v.color.x, v.color.y, v.color.z };
    float lr[14] = { ap.lrPos, ap.lrPos, ap.lrPos, ap.lrScale, ap.lrScale, 0.0f,
                     ap.lrRot, ap.lrRot, ap.lrRot, ap.lrRot, ap.lrOpacity,
                     ap.lrColor, ap.lrColor, ap.lrColor };

    float step = v.color.w + 1.0f;
    float bc1 = 1.0f - pow(ap.beta1, step);
    float bc2 = 1.0f - pow(ap.beta2, step);
    for (uint k = 0u; k < 14u; ++k) {
        mv[k] = ap.beta1 * mv[k] + (1.0f - ap.beta1) * gv[k];
        vv[k] = ap.beta2 * vv[k] + (1.0f - ap.beta2) * gv[k] * gv[k];
        float mh = mv[k] / bc1;
        float vh = vv[k] / bc2;
        pv[k] -= lr[k] * mh / (sqrt(vh) + ap.eps);
    }

    pv[3] = clamp(pv[3], ap.minLogScale, ap.maxLogScale);
    pv[4] = clamp(pv[4], ap.minLogScale, ap.maxLogScale);
    pv[5] = clamp(min(pv[3], pv[4]) + log(0.15f), ap.minLogScale, ap.maxLogScale);
    pv[10] = clamp(pv[10], -12.0f, 12.0f);
    for (uint k = 11u; k < 14u; ++k) pv[k] = clamp(pv[k], 0.0f, 1.0f);
    float qn = sqrt(pv[6] * pv[6] + pv[7] * pv[7] + pv[8] * pv[8] + pv[9] * pv[9]);
    if (qn < 0.5f || qn > 2.0f) {
        float inv = (qn > 1.0e-6f) ? (1.0f / qn) : 0.0f;
        if (inv == 0.0f) { pv[6] = 1.0f; pv[7] = 0.0f; pv[8] = 0.0f; pv[9] = 0.0f; }
        else { pv[6] *= inv; pv[7] *= inv; pv[8] *= inv; pv[9] *= inv; }
    }

    p.posOpacity = float4(pv[0], pv[1], pv[2], pv[10]);
    p.scaleOwner = float4(pv[3], pv[4], pv[5], p.scaleOwner.w);
    p.rotation = float4(pv[6], pv[7], pv[8], pv[9]);
    p.color = float4(pv[11], pv[12], pv[13], p.color.w);
    params[i] = p;

    m.posOpacity = float4(mv[0], mv[1], mv[2], mv[10]);
    m.scaleOwner = float4(mv[3], mv[4], mv[5], 0.0f);
    m.rotation = float4(mv[6], mv[7], mv[8], mv[9]);
    m.color = float4(mv[11], mv[12], mv[13], 0.0f);
    adamM[i] = m;

    v.posOpacity = float4(vv[0], vv[1], vv[2], vv[10]);
    v.scaleOwner = float4(vv[3], vv[4], vv[5], 0.0f);
    v.rotation = float4(vv[6], vv[7], vv[8], vv[9]);
    v.color = float4(vv[11], vv[12], vv[13], step);
    adamV[i] = v;

    if (cam.useTex != 0u && ap.lrTex > 0.0f) {
        uint baseT = i * uint(SP_TEX_FLOATS);
        float lim = ap.texClamp > 0.0f ? ap.texClamp : 0.75f;
        float dec = ap.texDecay;
        for (uint k = 0u; k < uint(SP_TEX_FLOATS); ++k) {
            float tg = texGrad[baseT + k];
            if (!sp_isfinite(tg)) continue;
            float tv = texParams[baseT + k];
            if (tg == 0.0f && dec == 0.0f) continue;
            float tm = ap.beta1 * texM[baseT + k] + (1.0f - ap.beta1) * tg;
            float tv2 = ap.beta2 * texV[baseT + k] + (1.0f - ap.beta2) * tg * tg;
            float upd = ap.lrTex * (tm / bc1) / (sqrt(tv2 / bc2) + 1.0e-8f);
            tv = clamp(tv * (1.0f - dec) - upd, -lim, lim);
            texParams[baseT + k] = tv;
            texM[baseT + k] = tm;
            texV[baseT + k] = tv2;
        }
    }
}


kernel void backward_adam(device GaussianParams* params      [[buffer(0)]],
                          device GaussianParams* adamM       [[buffer(1)]],
                          device GaussianParams* adamV       [[buffer(2)]],
                          device const float* instGrad       [[buffer(3)]],
                          device const uint* offsets         [[buffer(4)]],
                          device const uint* tilesTouched    [[buffer(5)]],
                          device const uint* countPtr        [[buffer(6)]],
                          constant RasterCamera& cam         [[buffer(7)]],
                          constant AdamParams& ap            [[buffer(8)]],
                          device float* posePartials         [[buffer(9)]],
                          device float* texParams            [[buffer(10)]],
                          device float* texM                 [[buffer(11)]],
                          device float* texV                 [[buffer(12)]],
                          device const float* texGrad        [[buffer(13)]],
                          uint i    [[thread_position_in_grid]],
                          uint tg   [[threadgroup_position_in_grid]],
                          uint tidx [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg   [[simdgroup_index_in_threadgroup]],
                          uint nsg  [[simdgroups_per_threadgroup]])
{
    threadgroup float shPose[32 * SP_POSE_STRIDE];
    float3 pw = float3(0.0f), pv = float3(0.0f);
    float pn = 0.0f;
    if (i < cam.numGaussians) {
        sp_adam_one(params, adamM, adamV, instGrad, offsets, tilesTouched, countPtr, cam, ap, i,
                    texParams, texM, texV, texGrad, pw, pv, pn);
    }
    if (ap.posePartials > 0.0f) {
        float r[7] = { simd_sum(pw.x), simd_sum(pw.y), simd_sum(pw.z), simd_sum(pv.x), simd_sum(pv.y), simd_sum(pv.z),
                       simd_sum(pn) };
        if (lane == 0u) for (uint k = 0u; k < 7u; ++k) shPose[sg * SP_POSE_STRIDE + k] = r[k];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tidx < 7u) {
            float acc = 0.0f;
            for (uint k = 0u; k < nsg; ++k) acc += shPose[k * SP_POSE_STRIDE + tidx];
            posePartials[tg * SP_POSE_STRIDE + tidx] = acc;
        }
    }
}

// Training preview for the "训练" display mode: rendered image on top, target image below.
kernel void write_preview(device const float4* renderColor          [[buffer(0)]],
                          constant uint2& size                      [[buffer(1)]],
                          texture2d<float, access::read> target     [[texture(0)]],
                          texture2d<float, access::write> preview   [[texture(1)]],
                          uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= size.x || gid.y >= size.y) return;
    float4 c = renderColor[gid.y * size.x + gid.x];
    preview.write(float4(saturate(c.x), saturate(c.y), saturate(c.z), 1.0f), gid);
    float4 t = target.read(gid);
    preview.write(float4(t.x, t.y, t.z, 1.0f), uint2(gid.x, gid.y + size.y));
}
