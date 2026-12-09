// Camera-facing real-time LOD: the v4 Jacobian-projected 3D covariance, shaded from
// this v8 map's trained base RGB. Review continues to use textured ray-plane surfels.
#define SP_LIVE_EWA
#include "MetalCommon.h"

// v8.5 Gaussian birth animation (DisplayRenderer: GaussianBirthTracker; Settings.birthAnimation)
#ifndef SP_BIRTH_POP_S
#define SP_BIRTH_POP_S  0.55f   // glowing dot -> full surfel, ease-out-back
#define SP_BIRTH_STEPS  30.0f   // Adam steps (params color.w) until the trained colour is fully shown
#define SP_BIRTH_FADE_S 3.4f    // time fallback for the colour fade when a surfel is not being optimised
#define SP_BIRTH_ALPHA  0.6f    // opacity multiplier of a brand-new (cyan, translucent) surfel
#endif

kernel void live_ewa_preprocess(device const GaussianParams* gaussians [[buffer(0)]],
                                constant DisplayCamera& cam            [[buffer(1)]],
                                device DisplaySplat* splats            [[buffer(2)]],
                                device uint* keys                      [[buffer(3)]],
                                device uint* values                    [[buffer(4)]],
                                device atomic_uint* visibleCount       [[buffer(5)]],
                                constant float2& effect                [[buffer(6)]],
                                constant uint* batchStarts             [[buffer(7)]],
                                constant float* formation              [[buffer(8)]],
                                constant uint& batchCount              [[buffer(9)]],
                                constant float4& echo                  [[buffer(10)]],
#if defined(SP_SPATIAL_FX)
                               constant SpatialFXUniforms& fx          [[buffer(11)]],
#endif
#if defined(SP_SPATIAL_EDIT)
                               constant EditAndLightUniforms& edit     [[buffer(12)]],
                               device const SplatEditMeta* editMeta    [[buffer(13)]],
                               device const uint* textureSources       [[buffer(14)]],
#endif
                                device const uint* chunkList           [[buffer(15)]],
                                device const uint* reuseCount          [[buffer(16)]],
                                uint tid [[thread_position_in_grid]]) {
    uint i = 0u;
    if (!sp_display_index(tid, cam.indexMode, cam.numGaussians, chunkList, reuseCount, splats, i)) return;
#if defined(SP_SPATIAL_EDIT)
    SplatEditMeta metadata = editMeta[i];
    if (sp_edit_hidden(metadata, edit)) return;
#endif
    GaussianParams g = gaussians[i];
#if defined(SP_SPATIAL_EDIT)
    sp_edit_display(g, metadata, edit);
#endif
#if defined(SP_SPATIAL_FX)
    sp_apply_spatial_fx(g, fx);
#endif
    // v8.5 birth: recently appended surfels (index >= batchStarts[0], batch ages in `formation` [s]) pop out of
    // a glowing dot and fade from translucent cyan to their learned colour as Adam steps accumulate
    // (params color.w; 0 until the trainer writes it, then the time fallback alone applies).
    float birthMature = 1.0f, birthGlow = 0.0f, birthIntensity = 0.0f;
    bool born = false;
    if (batchCount > 0u && i >= batchStarts[0]) {
        uint b = batchCount - 1u;
        while (b > 0u && i < batchStarts[b]) --b;
        // v8.5.1: formation[b] = age [s] + 10 * level, level 0..20 = batch intensity (small refill batches
        // in an already mapped area get little or no effect, see GaussianBirthTracker)
        float packed = max(formation[b], 0.0f);
        float level = floor(packed * 0.1f);
        float age = packed - 10.0f * level;
        birthIntensity = level / 20.0f;
        float tp = saturate(age / SP_BIRTH_POP_S);
        float u1 = tp - 1.0f;
        float back = 1.0f + 2.70158f * u1 * u1 * u1 + 1.70158f * u1 * u1;   // overshoots ~10%, settles at 1
        float steps = sp_isfinite(g.color.w) ? max(g.color.w, 0.0f) : 0.0f;
        birthMature = max(saturate(steps / SP_BIRTH_STEPS), saturate((age - SP_BIRTH_POP_S) / SP_BIRTH_FADE_S));
        birthGlow = (1.0f - tp) * (1.0f - tp);
        born = birthIntensity > 0.0f && (tp < 1.0f || birthMature < 1.0f);
        if (born && tp < 1.0f) {
            float ls = log(max(mix(mix(1.0f, 0.05f, birthIntensity), 1.0f, back), 0.02f));
            g.scaleOwner = float4(g.scaleOwner.x + ls, g.scaleOwner.y + ls, g.scaleOwner.z + ls, g.scaleOwner.w);
        }
    }
    SMMat3 W = sp_rows_to_mat(cam.row0, cam.row1, cam.row2);
    SMSplat2D s = sm_preprocess(g.posOpacity.x, g.posOpacity.y, g.posOpacity.z,
                                g.scaleOwner.x, g.scaleOwner.y, g.scaleOwner.z,
                                g.rotation.x, g.rotation.y, g.rotation.z, g.rotation.w,
                                g.posOpacity.w,
                                W, cam.row0.w, cam.row1.w, cam.row2.w,
                                cam.intrinsics.x, cam.intrinsics.y, cam.intrinsics.z, cam.intrinsics.w,
                                cam.limX, cam.limY, cam.nearZ, cam.farZ);
    if (cam.grazingCos > 0.0f && s.valid != 0.0f) {
        // v8.3: the same edge-on fade as the textured path (Display.metal, v8.2). The live / cockpit (Play) view
        // uses this EWA path, where an edge-on surfel is a 0.15-sigma-thick streak as long as the disk.
        float qn = sm_quat_norm(g.rotation.x, g.rotation.y, g.rotation.z, g.rotation.w);
        SMMat3 R = sm_quat_to_rot(g.rotation.x / qn, g.rotation.y / qn, g.rotation.z / qn, g.rotation.w / qn);
        float3 nw = float3(R.m02, R.m12, R.m22);
        float3 nc = float3(cam.row0.x * nw.x + cam.row0.y * nw.y + cam.row0.z * nw.z,
                           cam.row1.x * nw.x + cam.row1.y * nw.y + cam.row1.z * nw.z,
                           cam.row2.x * nw.x + cam.row2.y * nw.y + cam.row2.z * nw.z);
        float3 pc = float3(cam.row0.x * g.posOpacity.x + cam.row0.y * g.posOpacity.y + cam.row0.z * g.posOpacity.z + cam.row0.w,
                           cam.row1.x * g.posOpacity.x + cam.row1.y * g.posOpacity.y + cam.row1.z * g.posOpacity.z + cam.row1.w,
                           cam.row2.x * g.posOpacity.x + cam.row2.y * g.posOpacity.y + cam.row2.z * g.posOpacity.z + cam.row2.w);
        float c = fabs(dot(nc, pc)) / max(length(pc), 1.0e-6f);
        float f = clamp((c - 0.25f * cam.grazingCos) / (0.75f * cam.grazingCos), 0.0f, 1.0f);
        s.opacity *= f * f * (3.0f - 2.0f * f);
    }
    if (born && s.valid != 0.0f) {
        // keep the newborn visible as a ~2 px glowing dot while its true footprint is still sub-pixel
        float glow = birthGlow * birthIntensity;
        float dil = 4.0f * glow;
        s.a += dil;
        s.c += dil;
        s.opacity = max(s.opacity * mix(1.0f, mix(SP_BIRTH_ALPHA, 1.0f, birthMature), birthIntensity), 0.7f * glow);
    }
    bool visible = (s.valid != 0.0f) && (s.opacity >= (1.0f / 255.0f)) &&
                   (fabs(s.mx) < 1.0e6f) && (fabs(s.my) < 1.0e6f);

    float4 center = float4(0.0f), axes = float4(0.0f), color = float4(0.0f);
    uint key = 0u;
    if (visible) {
        // principal axes of the 2D covariance
        float mid = 0.5f * (s.a + s.c);
        float rad = sqrt(max(0.25f * (s.a - s.c) * (s.a - s.c) + s.b * s.b, 0.0f));
        float l1 = mid + rad;
        float l2 = max(mid - rad, 0.01f);
        float v1x = 1.0f, v1y = 0.0f;
        if (fabs(s.b) > 1.0e-7f) {
            float ex = s.b, ey = l1 - s.a;
            float len = sqrt(ex * ex + ey * ey);
            v1x = ex / len; v1y = ey / len;
        } else if (s.c > s.a) {
            v1x = 0.0f; v1y = 1.0f;
        }
        float k2 = max(2.0f * log(255.0f * s.opacity), 0.0f);
        float k = sqrt(k2);
        float r1 = min(k * sqrt(l1), 4096.0f);
        float r2 = min(k * sqrt(l2), 4096.0f);
        float Wt = float(cam.targetSize.x);
        float Ht = float(cam.targetSize.y);
        visible = !(s.mx + r1 < -1.0f || s.mx - r1 > Wt + 1.0f || s.my + r1 < -1.0f || s.my - r1 > Ht + 1.0f);
        float a1x = v1x * r1, a1y = v1y * r1;
        float a2x = -v1y * r2, a2y = v1x * r2;

        center = float4(2.0f*(s.mx+0.5f)/Wt-1.0f, 1.0f-2.0f*(s.my+0.5f)/Ht, k2, s.depth);
        axes = float4(2.0f*a1x/Wt, -2.0f*a1y/Ht, 2.0f*a2x/Wt, -2.0f*a2y/Ht);
        float sparkle = 0.0f;
        if (effect.x >= 0.0f && (i & uint(effect.y)) == 0u) {
            // A slow wave travels across sampled world-space centres. Ordinary alpha compositing
            // lets foreground surfels naturally occlude highlights on the other side of a surface.
            float phase = effect.x + 0.73f * g.posOpacity.y + 0.31f * g.posOpacity.x;
            float triangle = 1.0f - fabs(2.0f * (phase - floor(phase)) - 1.0f);
            sparkle = 0.25f + 0.75f * triangle * triangle;
        }
        float3 rgb0 = float3(g.color.x, g.color.y, g.color.z);
        if (born) {
            // v8.5 birth tint (the old mint "formation" tint used these batch arguments, always zeroed since v8.x)
            // v8.5.1: pale pearl / ice-lavender instead of saturated cyan, keeping the material's own luminance
            float lum = dot(rgb0, float3(0.299f, 0.587f, 0.114f));
            float3 pearl = float3(0.80f, 0.86f, 1.0f) * (0.55f + 0.45f * lum) + 0.18f;
            rgb0 = mix(rgb0, pearl, 0.42f * (1.0f - birthMature) * birthIntensity);
            rgb0 = mix(rgb0, float3(0.93f, 0.91f, 1.0f), 0.8f * birthGlow * birthIntensity);
        }
        if (echo.w >= 0.0f) {
            float3 displacement = float3(g.posOpacity.x - echo.x, g.posOpacity.y - echo.y, g.posOpacity.z - echo.z);
            float radius = 0.45f * echo.w;
            float band = saturate(1.0f - fabs(length(displacement) - radius) / 0.023f);
            if (band > 0.0f) sparkle = 2.0f + band * band * (1.0f - echo.w * echo.w);
        }

        color = float4(rgb0.x, rgb0.y, rgb0.z, sparkle);
        float u = clamp((log(s.depth)-log(cam.nearZ))/(log(cam.farZ)-log(cam.nearZ)),0.0f,1.0f);
        key = 65535u-uint(u*65535.0f);
    }
    if (cam.indexMode == SP_DISPLAY_INDEX_REORDER) {
        // In-place re-projection of the last sorted order; a splat that left the view keeps its
        // slot as a zero-area quad until the next full sort.
        splats[tid].bbox = center;
        splats[tid].h0 = visible ? axes : float4(0.0f);
        splats[tid].h1.x = s.opacity;
        splats[tid].color = color;
        return;
    }
    uint flag = visible ? 1u : 0u;
    uint rank = simd_prefix_exclusive_sum(flag), total = simd_sum(flag), base = 0u;
    if (simd_is_first() && total > 0u) base = atomic_fetch_add_explicit(visibleCount,total,memory_order_relaxed);
    base = simd_broadcast_first(base);
    if (visible) {
        uint slot = base + rank;
        // Reuse the detailed renderer's fixed record stride; only fields consumed by this PSO are written.
        splats[slot].bbox = center;
        splats[slot].h0 = axes;
        splats[slot].h1.x = s.opacity;
        splats[slot].color = color;
        splats[slot].surfelIndex = i;
#if defined(SP_SPATIAL_EDIT)
        splats[slot].surfelIndex = textureSources[i];
#endif
        keys[slot] = key;
        values[slot] = slot;
    }
}

#if !defined(SP_SPATIAL_FX) && !defined(SP_SPATIAL_EDIT)
struct LiveEwaVertex {
    float4 position [[position]];
    float2 local;
    float4 color [[flat]];
    float3 shape [[flat]]; // squared cutoff, center depth, opacity
};

vertex LiveEwaVertex live_ewa_vertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                                     device const DisplaySplat* splats [[buffer(0)]],
                                     device const uint* order [[buffer(1)]]) {
    DisplaySplat s = splats[order[iid]];
    float cx = (vid & 1u) != 0u ? 1.0f : -1.0f;
    float cy = (vid & 2u) != 0u ? 1.0f : -1.0f;
    LiveEwaVertex o;
    o.position = float4(s.bbox.x + cx*s.h0.x + cy*s.h0.z, s.bbox.y + cx*s.h0.y + cy*s.h0.w, 0, 1);
    o.local = float2(cx,cy);
    o.color = s.color;
    o.shape = float3(s.bbox.z, s.bbox.w, s.h1.x);
    return o;
}

fragment float4 live_ewa_fragment(LiveEwaVertex in [[stage_in]], constant DisplayFragParams& fp [[buffer(0)]]) {
    float r2 = dot(in.local,in.local);
    if (r2 > 1.0f) discard_fragment();
    float rho = in.shape.x*r2;
    float alpha = min(0.99f, in.shape.z*exp(-0.5f*rho));
    if (alpha < (1.0f/255.0f)) discard_fragment();
    if (fp.outputDepth != 0u) return float4(in.shape.y*alpha, 0, 0, alpha);
    float3 rgb = float3(in.color.x,in.color.y,in.color.z);
    if (in.color.w >= 2.0f) {
        rgb = mix(rgb, float3(0.78f, 1.0f, 0.44f), 0.78f * (in.color.w - 2.0f));
    } else if (in.color.w < 0.0f) {
        // Accent the real projected surfel lobes. Its learned colour, centre and transmittance
        // remain visible throughout. The tint reaches exactly zero at the end of the birth window.
        float shoulder = saturate(rho * 0.46f);
        float material = saturate(0.25f * rgb.x + 0.55f * rgb.y + 0.20f * rgb.z);
        float3 mint = float3(0.48f, 0.92f, 0.64f) * (0.55f + 0.45f * material);
        rgb = mix(rgb, mint, (-in.color.w) * (0.27f + 0.25f * shoulder));
    } else if (in.color.w > 0.0f) {
        float spark = in.color.w * saturate(1.0f - 0.13f * rho);
        rgb = mix(rgb, float3(0.76f, 1.0f, 0.38f), spark);
    }
    rgb = saturate(rgb);
    return float4(rgb.x*alpha, rgb.y*alpha, rgb.z*alpha, alpha);
}
#endif // !SP_SPATIAL_FX
