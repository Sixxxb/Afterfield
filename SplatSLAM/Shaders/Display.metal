// Display.metal — real-time viewer path. Visible splats are compacted, sorted back-to-front with
// a 16-bit key (2 radix passes over visible Gaussians only) and drawn as instanced quads with
// hardware blending (indirect draw), which is cheap on Apple's tile-based GPUs. A final pass
// composites them with the live camera image.
#include "MetalCommon.h"

kernel void display_preprocess(device const GaussianParams* gaussians [[buffer(0)]],
                               constant DisplayCamera& cam            [[buffer(1)]],
                               device DisplaySplat* splats            [[buffer(2)]],
                               device uint* keys                      [[buffer(3)]],
                               device uint* values                    [[buffer(4)]],
                               device atomic_uint* visibleCount       [[buffer(5)]],
                               constant float2& effect                [[buffer(6)]],
                               constant uint* batchStarts             [[buffer(7)]],
                               constant float* formation               [[buffer(8)]],
                               constant uint& batchCount               [[buffer(9)]],
                               constant float4& echo                   [[buffer(10)]],
#if defined(SP_SPATIAL_FX)
                               constant SpatialFXUniforms& fx          [[buffer(11)]],
#endif
#if defined(SP_SPATIAL_EDIT)
                               constant EditAndLightUniforms& edit     [[buffer(12)]],
                               device const SplatEditMeta* editMeta    [[buffer(13)]],
                               device const uint* textureSources       [[buffer(14)]],
#endif
                               device const uint* chunkList            [[buffer(15)]],
                               device const uint* reuseCount           [[buffer(16)]],
                               uint tid [[thread_position_in_grid]])
{
    uint i = 0u;
    if (!sp_display_index(tid, cam.indexMode, cam.numGaussians, chunkList, reuseCount, splats, i)) return;
    // No further early returns: all threads must reach the SIMD-aggregated append.
#if defined(SP_SPATIAL_EDIT)
    SplatEditMeta metadata = editMeta[i];
    if (sp_edit_hidden(metadata, edit)) return;
#endif
    GaussianParams g = gaussians[i];
#if defined(SP_SPATIAL_EDIT)
    float3 editGain = sp_edit_display(g, metadata, edit);
#endif
#if defined(SP_SPATIAL_FX)
    sp_apply_spatial_fx(g, fx);
#endif
    SMMat3 W = sp_rows_to_mat(cam.row0, cam.row1, cam.row2);
    SMSurfel2D s = sm_preprocess_surfel(g.posOpacity.x, g.posOpacity.y, g.posOpacity.z,
                                        g.scaleOwner.x, g.scaleOwner.y, g.scaleOwner.z,
                                        g.rotation.x, g.rotation.y, g.rotation.z, g.rotation.w,
                                        g.posOpacity.w,
                                        W, cam.row0.w, cam.row1.w, cam.row2.w,
                                        cam.intrinsics.x, cam.intrinsics.y, cam.intrinsics.z, cam.intrinsics.w,
                                        cam.nearZ, cam.farZ);
    if (cam.grazingCos > 0.0f && s.valid != 0.0f) {
        // v8.2: an edge-on surfel collapses to a one-pixel line as long as the disk ("毛刺" in novel views).
        // Fade it by |cos| between its normal and the viewing ray; real surfaces seen this flat are covered by
        // their neighbours' footprints, which are just as compressed.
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
    bool visible = (s.valid != 0.0f) && (s.opacity >= (1.0f / 255.0f));
    DisplaySplat ds;
    ds.bbox = float4(0.0f);
    ds.h0 = float4(0.0f);
    ds.h1 = float4(0.0f);
    ds.h2 = float4(0.0f);
    ds.color = float4(0.0f);
    ds.surfelIndex = i;
#if defined(SP_SPATIAL_EDIT)
    ds.surfelIndex = textureSources[i];
#endif
    ds.pad0 = 0u; ds.pad1 = 0u; ds.pad2 = 0u;
#if defined(SP_SPATIAL_EDIT)
    // Neutral is encoded as zero, including the exact bytes of an ordinary projection record.
    ds.pad0 = as_type<uint>(editGain.x - 1.0f);
    ds.pad1 = as_type<uint>(editGain.y - 1.0f);
    ds.pad2 = as_type<uint>(editGain.z - 1.0f);
#endif
    uint key = 0u;
    if (visible) {
        float Wt = float(cam.targetSize.x);
        float Ht = float(cam.targetSize.y);
        visible = !(s.xMax < -1.0f || s.xMin > Wt + 1.0f || s.yMax < -1.0f || s.yMin > Ht + 1.0f);
        float cx = 0.5f * (s.xMin + s.xMax);
        float cy = 0.5f * (s.yMin + s.yMax);
        float rx = 0.5f * (s.xMax - s.xMin) + 1.0f;
        float ry = 0.5f * (s.yMax - s.yMin) + 1.0f;
        ds.bbox = float4(2.0f * (cx + 0.5f) / Wt - 1.0f, 1.0f - 2.0f * (cy + 0.5f) / Ht,
                         rx * 2.0f / Wt, ry * 2.0f / Ht);
        ds.h0 = float4(s.h00, s.h01, s.h02, s.depth);
        ds.h1 = float4(s.h10, s.h11, s.h12, s.k2);
        ds.h2 = float4(s.h20, s.h21, s.h22, s.opacity);
        float sparkle = 0.0f;
        if (effect.x >= 0.0f && (i & uint(effect.y)) == 0u) {
            // A slow wave travels across sampled world-space centres. Ordinary alpha compositing
            // lets foreground surfels naturally occlude highlights on the other side of a surface.
            float phase = effect.x + 0.73f * g.posOpacity.y + 0.31f * g.posOpacity.x;
            float triangle = 1.0f - fabs(2.0f * (phase - floor(phase)) - 1.0f);
            sparkle = 0.25f + 0.75f * triangle * triangle;
        }
        if (batchCount > 0u && i >= batchStarts[0]) {
            // Only recently appended surfels take this path; established material renders normally.
            uint b = batchCount - 1u;
            while (b > 0u && i < batchStarts[b]) --b;
            sparkle = -formation[b];
        }
        if (echo.w >= 0.0f) {
            float3 displacement = float3(g.posOpacity.x - echo.x, g.posOpacity.y - echo.y, g.posOpacity.z - echo.z);
            float radius = 0.45f * echo.w;
            float band = saturate(1.0f - fabs(length(displacement) - radius) / 0.023f);
            if (band > 0.0f) sparkle = 2.0f + band * band * (1.0f - echo.w * echo.w);
        }
        ds.color = float4(g.color.x, g.color.y, g.color.z, sparkle);
        float u = clamp((log(s.depth) - log(cam.nearZ)) / (log(cam.farZ) - log(cam.nearZ)), 0.0f, 1.0f);
        key = 65535u - uint(u * 65535.0f);
    }
    if (cam.indexMode == SP_DISPLAY_INDEX_REORDER) {
        // Keep the slot (and its Gaussian) so the next reused frame finds it again; a splat that
        // left the view becomes a zero-area quad until the next full sort drops it.
        if (!visible) ds.bbox = float4(0.0f);
        splats[tid] = ds;
        return;
    }
    // compaction: one atomic per SIMD-group
    uint flag = visible ? 1u : 0u;
    uint rank = simd_prefix_exclusive_sum(flag);
    uint total = simd_sum(flag);
    uint base = 0u;
    if (simd_is_first() && total > 0u) base = atomic_fetch_add_explicit(visibleCount, total, memory_order_relaxed);
    base = simd_broadcast_first(base);
    if (visible) {
        uint slot = base + rank;
        splats[slot] = ds;
        keys[slot] = key;
        values[slot] = slot;
    }
}

#if !defined(SP_SPATIAL_FX) && !defined(SP_SPATIAL_EDIT)
// Indirect draw arguments: 4-vertex strip per visible splat.
kernel void make_draw_args(device const uint* visibleCount [[buffer(0)]],
                           device uint* args               [[buffer(1)]],
                           uint i [[thread_position_in_grid]])
{
    if (i != 0u) return;
    args[0] = 4u;                 // vertexCount
    args[1] = visibleCount[0];    // instanceCount
    args[2] = 0u;                 // vertexStart
    args[3] = 0u;                 // baseInstance
}

// v8.1: threadgroup-count arguments for an indirect dispatch: groups = ceil(count / divisor).
kernel void make_dispatch_args(device const uint* count [[buffer(0)]],
                               device uint* args        [[buffer(1)]],
                               constant uint& divisor   [[buffer(2)]],
                               uint i [[thread_position_in_grid]])
{
    if (i != 0u) return;
    uint d = max(divisor, 1u);
    args[0] = (count[0] + d - 1u) / d;
    args[1] = 1u;
    args[2] = 1u;
}

// v8.1: dst[0] = src[0] (the reused frame inherits the sorted frame's visible count).
kernel void copy_uint(device const uint* src [[buffer(0)]],
                      device uint* dst       [[buffer(1)]],
                      uint i [[thread_position_in_grid]])
{
    if (i == 0u) dst[0] = src[0];
}

// v8.1: world-space AABB of every SP_DISPLAY_CHUNK consecutive Gaussians, two float4 per chunk
// (min.xyz, max.xyz). Each surfel contributes its centre +- 3.5 x its largest standard deviation,
// which covers the display cut-off sqrt(2 ln(255 opacity)) <= 3.33 sigma. Transparent or
// non-finite Gaussians are skipped; an empty chunk stores min > max and is always culled.
kernel void display_chunk_bounds(device const GaussianParams* gaussians [[buffer(0)]],
                                 device float4* bounds                  [[buffer(1)]],
                                 constant DisplayChunkBoundsParams& bp  [[buffer(2)]],
                                 uint tg   [[threadgroup_position_in_grid]],
                                 uint tidx [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float3 shLo[SP_DISPLAY_CHUNK / 32];
    threadgroup float3 shHi[SP_DISPLAY_CHUNK / 32];
    uint chunk = bp.firstChunk + tg;
    uint i = (chunk << SP_DISPLAY_CHUNK_SHIFT) + tidx;
    float3 lo = float3(1.0e30f), hi = float3(-1.0e30f);
    if (i < bp.numGaussians) {
        GaussianParams g = gaussians[i];
        float3 p = float3(g.posOpacity.x, g.posOpacity.y, g.posOpacity.z);
        float opacity = 1.0f / (1.0f + exp(-g.posOpacity.w));
        float ls = max(g.scaleOwner.x, max(g.scaleOwner.y, g.scaleOwner.z));
        float r = 3.5f * exp(min(ls, 2.0f)) + bp.padding;
        if (opacity >= (1.0f / 255.0f) && sp_isfinite(p.x + p.y + p.z + r)) {
            lo = p - r;
            hi = p + r;
        }
    }
    lo = float3(simd_min(lo.x), simd_min(lo.y), simd_min(lo.z));
    hi = float3(simd_max(hi.x), simd_max(hi.y), simd_max(hi.z));
    if (lane == 0u) { shLo[sg] = lo; shHi[sg] = hi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tidx == 0u) {
        for (uint k = 1u; k < uint(SP_DISPLAY_CHUNK / 32); ++k) {
            float3 a = shLo[k], b = shHi[k];
            lo = float3(min(lo.x, a.x), min(lo.y, a.y), min(lo.z, a.z));
            hi = float3(max(hi.x, b.x), max(hi.y, b.y), max(hi.z, b.z));
        }
        bounds[2u * chunk] = float4(lo, 0.0f);
        bounds[2u * chunk + 1u] = float4(hi, 0.0f);
    }
}

static inline bool sp_aabb_outside(float4 plane, float3 lo, float3 hi) {
    // the AABB corner furthest along the plane normal
    float3 p = float3(plane.x >= 0.0f ? hi.x : lo.x, plane.y >= 0.0f ? hi.y : lo.y, plane.z >= 0.0f ? hi.z : lo.z);
    return plane.x * p.x + plane.y * p.y + plane.z * p.z + plane.w < 0.0f;
}

// v8.1: appends every chunk whose AABB is not fully outside one of the six frustum planes.
kernel void display_chunk_cull(device const float4* bounds        [[buffer(0)]],
                               constant DisplayChunkCull& cull    [[buffer(1)]],
                               device uint* chunkList             [[buffer(2)]],
                               device atomic_uint* chunkCount     [[buffer(3)]],
                               uint c [[thread_position_in_grid]])
{
    if (c >= cull.numChunks) return;
    float4 b0 = bounds[2u * c], b1 = bounds[2u * c + 1u];
    float3 lo = float3(b0.x, b0.y, b0.z);
    float3 hi = float3(b1.x, b1.y, b1.z);
    bool inside = lo.x <= hi.x && lo.y <= hi.y && lo.z <= hi.z &&
        !sp_aabb_outside(cull.plane0, lo, hi) && !sp_aabb_outside(cull.plane1, lo, hi) &&
        !sp_aabb_outside(cull.plane2, lo, hi) && !sp_aabb_outside(cull.plane3, lo, hi) &&
        !sp_aabb_outside(cull.plane4, lo, hi) && !sp_aabb_outside(cull.plane5, lo, hi);
    if (inside) chunkList[atomic_fetch_add_explicit(chunkCount, 1u, memory_order_relaxed)] = c;
}

#endif // default-only section
#if !defined(SP_SPATIAL_FX)
struct SplatVertexOut {
    float4 position [[position]];
    float4 h0       [[flat]];
    float4 h1       [[flat]];
    float4 h2       [[flat]];
    float4 color    [[flat]];
    uint   surfelId [[flat]];
#if defined(SP_SPATIAL_EDIT)
    float3 editGain [[flat]];
#endif
};

// v8.3 fitted quad: the projective image of the surfel's (+-k, +-k) square (which bounds the k-sigma disk the
// fragment keeps), each edge pushed out so the quad also holds the screen low-pass circle (radius sqrt(k2 / LP)
// around the projected centre) plus a pixel of margin. Same fragments survive as with the screen AABB, but a thin
// or diagonal surfel no longer runs the ray-plane fragment over its whole bounding box. Falls back to the AABB
// near the camera (strong perspective) or for degenerate (edge-on) quads.
static inline bool sp_fitted_corner(DisplaySplat s, uint vid, float2 size, thread float2& ndc) {
    if (!(s.bbox.z > 0.0f) || !(size.x > 0.0f)) return false;
    float k = sqrt(max(s.h1.w, 0.0f));
    float3 H0 = float3(s.h0.x, s.h0.y, s.h0.z), H1 = float3(s.h1.x, s.h1.y, s.h1.z), H2 = float3(s.h2.x, s.h2.y, s.h2.z);
    if (!(H2.z > 0.0f) || !(k > 0.0f)) return false;
    const float2 uv[4] = { float2(-1.0f, -1.0f), float2(1.0f, -1.0f), float2(1.0f, 1.0f), float2(-1.0f, 1.0f) };
    float2 P[4];
    for (uint j = 0u; j < 4u; ++j) {
        float3 q = float3(k * uv[j].x, k * uv[j].y, 1.0f);
        float z = dot(H2, q);
        if (!(z > 0.25f * H2.z)) return false;
        P[j] = float2(dot(H0, q), dot(H1, q)) / z;
    }
    float2 m = float2(H0.z, H1.z) / H2.z;
    float r = sqrt(max(s.h1.w, 0.0f) / SP_LP_INV_VAR) + 1.0f;
    float2 n[4];
    float t[4];
    for (uint j = 0u; j < 4u; ++j) {
        float2 d = P[(j + 1u) & 3u] - P[j];
        float len = length(d);
        if (!(len > 1.0e-3f)) return false;
        float2 nj = float2(d.y, -d.x) / len;
        float dist = dot(nj, P[j] - m);
        if (dist < 0.0f) { nj = -nj; dist = -dist; }
        n[j] = nj;
        t[j] = max(0.75f, r - dist);
    }
    for (uint j = 0u; j < 4u; ++j) {            // every invocation takes the same fallback decision
        float2 a = n[(j + 3u) & 3u], b = n[j];
        if (fabs(a.x * b.y - a.y * b.x) < 0.1f) return false;
    }
    // triangle-strip order (-,-), (+,-), (-,+), (+,+) -> polygon corners 0, 1, 3, 2
    const uint corner[4] = { 0u, 1u, 3u, 2u };
    uint c = corner[vid & 3u];
    float2 a = n[(c + 3u) & 3u], b = n[c];
    float ta = t[(c + 3u) & 3u], tb = t[c];
    float det = a.x * b.y - a.y * b.x;
    float2 x = float2(ta * b.y - tb * a.y, a.x * tb - b.x * ta) / det;
    float2 p = P[c] + x;
    ndc = float2(2.0f * (p.x + 0.5f) / size.x - 1.0f, 1.0f - 2.0f * (p.y + 0.5f) / size.y);
    return true;
}

vertex SplatVertexOut splat_vertex(uint vid                          [[vertex_id]],
                                   uint iid                          [[instance_id]],
                                   device const DisplaySplat* splats [[buffer(0)]],
                                   device const uint* order          [[buffer(1)]],
                                   constant float2& targetSize       [[buffer(2)]])
{
    DisplaySplat s = splats[order[iid]];
    float cx = ((vid & 1u) != 0u) ? 1.0f : -1.0f;
    float cy = ((vid & 2u) != 0u) ? 1.0f : -1.0f;
    SplatVertexOut o;
    float2 fitted;
    if (sp_fitted_corner(s, vid, targetSize, fitted)) {
        o.position = float4(fitted.x, fitted.y, 0.0f, 1.0f);
    } else {
        o.position = float4(s.bbox.x + cx * s.bbox.z,
                            s.bbox.y + cy * s.bbox.w, 0.0f, 1.0f);
    }
    o.h0 = s.h0;
    o.h1 = s.h1;
    o.h2 = s.h2;
    o.color = s.color;
    o.surfelId = s.surfelIndex;
#if defined(SP_SPATIAL_EDIT)
    o.editGain = float3(1.0f + as_type<float>(s.pad0), 1.0f + as_type<float>(s.pad1), 1.0f + as_type<float>(s.pad2));
#endif
    return o;
}

fragment float4 splat_fragment(SplatVertexOut in               [[stage_in]],
                               constant DisplayFragParams& fp  [[buffer(0)]],
                               device const float* texParams   [[buffer(1)]])
{
    float pxf = in.position.x - 0.5f;
    float pyf = in.position.y - 0.5f;
    float4 h0 = in.h0;
    float4 h1 = in.h1;
    float4 h2 = in.h2;
    float op = h2.w;
    float invZ = 1.0f / h2.z;
    float mx = h0.z * invZ;
    float my = h1.z * invZ;
    float dxS = pxf - mx;
    float dyS = pyf - my;
    float dScr2 = (dxS * dxS + dyS * dyS) * SP_LP_INV_VAR;

    // Near a grazing ray, interpolated corner cross products can lose the local texture coordinates.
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
        if (zHit > fp.nearZ) dObj2 = u * u + v * v;
    }

    bool useObj = (dObj2 <= dScr2);
    float rho = useObj ? dObj2 : dScr2;
    if (rho > h1.w) discard_fragment();
    float alpha = min(0.99f, op * exp(-0.5f * rho));
    if (alpha < (1.0f / 255.0f)) discard_fragment();

    float zUse = useObj ? zHit : h2.z;
    if (fp.outputDepth != 0u) return float4(zUse * alpha, 0.0f, 0.0f, alpha);

    float3 rgb = float3(in.color.x, in.color.y, in.color.z);
    if (fp.useTex != 0u) {
#if defined(SP_SPATIAL_EDIT)
        // Keep trained local texture in the same illumination as the base material.
        float3 editedBase = rgb;
        rgb = float3(0.0f);
#endif
        const float invSpan = 3.0f / (2.0f * SP_TEX_RADIUS);
        float uTex = useObj ? u : 0.0f;
        float vTex = useObj ? v : 0.0f;
        float tx = clamp((uTex + SP_TEX_RADIUS) * invSpan, 0.0f, 3.0f);
        float ty = clamp((vTex + SP_TEX_RADIUS) * invSpan, 0.0f, 3.0f);
        int x0 = min(int(floor(tx)), 2);
        int y0 = min(int(floor(ty)), 2);
        float fx = tx - float(x0);
        float fy = ty - float(y0);
        uint base = in.surfelId * uint(SP_TEX_FLOATS);
        uint i00 = base + uint(y0 * 4 + x0) * 3u;
        uint i10 = base + uint(y0 * 4 + (x0 + 1)) * 3u;
        uint i01 = base + uint((y0 + 1) * 4 + x0) * 3u;
        uint i11 = base + uint((y0 + 1) * 4 + (x0 + 1)) * 3u;
        float w00 = (1.0f - fx) * (1.0f - fy);
        float w10 = fx * (1.0f - fy);
        float w01 = (1.0f - fx) * fy;
        float w11 = fx * fy;
        rgb.x += w00 * texParams[i00 + 0u] + w10 * texParams[i10 + 0u] + w01 * texParams[i01 + 0u] + w11 * texParams[i11 + 0u];
        rgb.y += w00 * texParams[i00 + 1u] + w10 * texParams[i10 + 1u] + w01 * texParams[i01 + 1u] + w11 * texParams[i11 + 1u];
        rgb.z += w00 * texParams[i00 + 2u] + w10 * texParams[i10 + 2u] + w01 * texParams[i01 + 2u] + w11 * texParams[i11 + 2u];
#if defined(SP_SPATIAL_EDIT)
        rgb = editedBase + rgb * in.editGain;
#endif
    }
    if (in.color.w >= 2.0f) {
        rgb = mix(rgb, float3(0.78f, 1.0f, 0.44f), 0.78f * (in.color.w - 2.0f));
    } else if (in.color.w < 0.0f) {
        // Accent the real projected surfel lobes. Its learned texture, centre and transmittance
        // remain visible throughout. The tint reaches exactly zero at the end of the birth window.
        float shoulder = saturate(rho * 0.46f);
        float material = saturate(0.25f * rgb.x + 0.55f * rgb.y + 0.20f * rgb.z);
        float3 mint = float3(0.48f, 0.92f, 0.64f) * (0.55f + 0.45f * material);
        rgb = mix(rgb, mint, (-in.color.w) * (0.27f + 0.25f * shoulder));
    } else if (in.color.w > 0.0f) {
        float spark = in.color.w * saturate(1.0f - 0.13f * dScr2);
        rgb = mix(rgb, float3(0.76f, 1.0f, 0.38f), spark);
    }
    rgb = saturate(rgb);
    return float4(rgb.x * alpha, rgb.y * alpha, rgb.z * alpha, alpha);
}

#endif // shared textured vertices and fragments
#if !defined(SP_SPATIAL_FX) && !defined(SP_SPATIAL_EDIT)
struct CompositeVertexOut {
    float4 position [[position]];
};

vertex CompositeVertexOut composite_vertex(uint vid [[vertex_id]])
{
    CompositeVertexOut o;
    float x = (vid == 1u) ? 3.0f : -1.0f;
    float y = (vid == 2u) ? 3.0f : -1.0f;
    o.position = float4(x, y, 0.0f, 1.0f);
    return o;
}

static inline float3 sp_depth_color(float4 sp, float dmin, float dmax) {
    if (sp.w < 0.02f) return float3(0.0f);
    float d = sp.x / sp.w;
    float t = (d - dmin) / max(dmax - dmin, 1.0e-3f);
    return sp_turbo(t) * min(1.0f, sp.w * 1.5f);
}

fragment float4 composite_fragment(CompositeVertexOut in                     [[stage_in]],
                                   texture2d<float, access::sample> camY     [[texture(0)]],
                                   texture2d<float, access::sample> camCbCr  [[texture(1)]],
                                   texture2d<float, access::sample> splatTex [[texture(2)]],
                                   texture2d<float, access::sample> preview  [[texture(3)]],
                                   constant CompositeUniforms& u             [[buffer(0)]])
{
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    float vx = in.position.x * u.viewport.z;
    float vy = in.position.y * u.viewport.w;
    uint mode = u.mode;

    if (mode == SP_MODE_TRAIN) {
        // Two panels stacked vertically: the training render (top) and its target image (bottom).
        // The preview texture holds both in sensor (landscape) orientation; each panel is rotated
        // to portrait like ARKit's display transform (image u runs down, image v runs right-to-left).
        float aImg = max(u.params.w, 1.0e-3f);          // training image width / height
        float aLayout = 0.5f / aImg;                    // two rotated panels: (H/W) / 2
        float aView = u.viewport.x / u.viewport.y;
        float lx = vx, ly = vy;
        if (aLayout > aView) {
            float h = aView / aLayout;
            ly = (vy - 0.5f) / h + 0.5f;
        } else {
            float w = aLayout / aView;
            lx = (vx - 0.5f) / w + 0.5f;
        }
        if (lx < 0.0f || lx > 1.0f || ly < 0.0f || ly > 1.0f) return float4(0.0f, 0.0f, 0.0f, 1.0f);
        float panel = (ly < 0.5f) ? 0.0f : 1.0f;
        float iu = ly * 2.0f - panel;
        float iv = 1.0f - lx;
        float4 p = preview.sample(lin, float2(iu, (iv + panel) * 0.5f));
        return float4(p.x, p.y, p.z, 1.0f);
    }

    if (mode == SP_MODE_FREE_COLOR || mode == SP_MODE_FREE_DEPTH) {
        float3 bg = float3(0.06f, 0.065f, 0.075f);
        if (u.hasSplats == 0u) return float4(bg.x, bg.y, bg.z, 1.0f);
        float4 sp = splatTex.sample(lin, float2(vx, vy));
        float3 c;
        if (mode == SP_MODE_FREE_DEPTH) c = sp_depth_color(sp, u.params.y, u.params.z) + bg * (1.0f - min(1.0f, sp.w * 1.5f));
        else c = float3(sp.x, sp.y, sp.z) + bg * (1.0f - sp.w);
        return float4(c.x, c.y, c.z, 1.0f);
    }

    float ix = u.viewToImage0.x * vx + u.viewToImage0.y * vy + u.viewToImage0.z;
    float iy = u.viewToImage1.x * vx + u.viewToImage1.y * vy + u.viewToImage1.z;
    float2 iuv = float2(ix, iy);
    if (u.portal.w > 0.5f && u.hasSplats != 0u &&
        (mode == SP_MODE_CAMERA || mode == SP_MODE_SPLAT || mode == SP_MODE_BLEND)) {
        // v8.5 portal: Gaussian world inside the boundary, live camera outside, a glowing cyan edge between.
        // The splat target is rendered from the same ARKit pose and crop, so both layers line up.
        float yp = camY.sample(lin, iuv).r;
        float4 cp = camCbCr.sample(lin, iuv);
        float3 camc = saturate(sp_ycbcr_to_rgb(yp, cp.x, cp.y));
        float4 spc = splatTex.sample(lin, float2((ix - u.cropRect.x) / u.cropRect.z, (iy - u.cropRect.y) / u.cropRect.w));
        // v8.6 style 3 (jungle rift): a misty teal canopy sky behind the procedural jungle
        float3 voidColor = u.portal.w > 2.5f ? mix(float3(0.10f, 0.20f, 0.19f), float3(0.025f, 0.06f, 0.075f), saturate(1.2f - 1.6f * vy))
                                             : float3(0.015f, 0.03f, 0.05f);
        float3 world = float3(spc.x, spc.y, spc.z) + voidColor * (1.0f - spc.w);
        float2 px = float2(vx * u.viewport.x, vy * u.viewport.y);
        bool round = u.portal.w < 1.5f || u.portal.w > 2.5f;
        float sd = round ? length(px - float2(u.portal.x * u.viewport.x, u.portal.y * u.viewport.y)) - u.portal.z
                                       : px.y - u.portal.z;          // < 0 inside
        float inside = saturate(0.5f - sd / 1.5f);
        float3 c = mix(camc, world, inside);
        // v8.5.1: thin pearl edge with a slow iridescent drift (ice blue <-> lavender <-> pale gold) around the rim
        float lw = max(1.5f, 0.0012f * u.viewport.y);
        float q = sd / lw;
        float2 rel = px - float2(u.portal.x * u.viewport.x, u.portal.y * u.viewport.y);
        float ang = round ? atan2(rel.y, rel.x) : px.x / max(u.viewport.x, 1.0f) * 6.2831853f;
        float3 iceBlue = float3(0.72f, 0.86f, 1.0f), lavender = float3(0.86f, 0.78f, 1.0f), gold = float3(1.0f, 0.93f, 0.80f);
        float h = 0.5f + 0.5f * sin(2.0f * ang + 0.004f * u.portal.z);
        float3 tint = mix(mix(iceBlue, lavender, h), gold, 0.25f * (0.5f + 0.5f * sin(3.0f * ang - 0.006f * u.portal.z)));
        float core = exp(-q * q);
        float halo = 0.10f * exp(-fabs(sd) / (5.0f * lw));
        c = mix(c, tint, 0.65f * core) + tint * halo;
        // faint lens-like brightening just inside the rim
        c += 0.05f * tint * inside * exp(-fabs(sd) / (18.0f * lw));
        return float4(saturate(c), 1.0f);
    }
    if (mode == SP_MODE_SPLAT || mode == SP_MODE_DEPTH) {
        if (u.hasSplats == 0u) return float4(0.0f, 0.0f, 0.0f, 1.0f);
        float2 loc = float2((ix - u.cropRect.x) / u.cropRect.z, (iy - u.cropRect.y) / u.cropRect.w);
        float4 model = splatTex.sample(lin, loc);
        if (mode == SP_MODE_DEPTH) return float4(sp_depth_color(model, u.params.y, u.params.z), 1.0f);
        return float4(model.x, model.y, model.z, 1.0f);
    }
    float yv = camY.sample(lin, iuv).r;
    float4 cbcr = camCbCr.sample(lin, iuv);
    float3 cam = saturate(sp_ycbcr_to_rgb(yv, cbcr.x, cbcr.y));
    if (mode == SP_MODE_CAMERA || u.hasSplats == 0u) return float4(cam.x, cam.y, cam.z, 1.0f);

    float2 suv = float2((ix - u.cropRect.x) / u.cropRect.z, (iy - u.cropRect.y) / u.cropRect.w);
    float4 sp = splatTex.sample(lin, suv);
    float3 c;
    if (mode == SP_MODE_DEPTH) {
        c = sp_depth_color(sp, u.params.y, u.params.z);
    } else if (mode == SP_MODE_BLEND) {
        float3 over = float3(sp.x, sp.y, sp.z) + cam * (1.0f - sp.w);
        c = mix(cam, over, u.params.x);
    } else {
        c = float3(sp.x, sp.y, sp.z);
    }
    return float4(c.x, c.y, c.z, 1.0f);
}


struct ScanProjection {
    float4 row0, row1, row2;
    float4 normalizedIntrinsics;
    float4 viewXAndPixelScale, viewY;
};

struct ScanPointOut {
    float4 position [[position]];
    float size [[point_size]];
    float4 tint;
};

// Each vertex is the centre of an existing map surfel. Reject low-opacity points and require
// agreement with this camera frame's LiDAR depth to avoid shining through a nearer surface.
vertex ScanPointOut scan_point_vertex(uint vertexID [[vertex_id]],
                                     device const GaussianParams* points [[buffer(0)]],
                                     constant ScanProjection& camera [[buffer(1)]],
                                     constant uint4& sampling [[buffer(2)]],
                                     texture2d<float, access::read> liveDepth [[texture(0)]]) {
    ScanPointOut out;
    out.position = float4(-4.0f, -4.0f, 0.0f, 1.0f);
    out.size = 1.0f;
    out.tint = float4(0.0f);
    GaussianParams g = points[sampling.x + sampling.y * vertexID];
    if (g.posOpacity.w < -2.2f) return out;
    float4 world = float4(g.posOpacity.x, g.posOpacity.y, g.posOpacity.z, 1.0f);
    float z = dot(camera.row2, world);
    if (!(z > 0.08f)) return out;
    float4 k = camera.normalizedIntrinsics;
    float u = k.x * dot(camera.row0, world) / z + k.z;
    float v = k.y * dot(camera.row1, world) / z + k.w;
    if (!(u >= 0.0f && u < 1.0f && v >= 0.0f && v < 1.0f)) return out;
    float vx = camera.viewXAndPixelScale.x * u + camera.viewXAndPixelScale.y * v + camera.viewXAndPixelScale.z;
    float vy = camera.viewY.x * u + camera.viewY.y * v + camera.viewY.z;
    if (vx < 0.0f || vx > 1.0f || vy < 0.0f || vy > 1.0f) return out;
    uint2 depthPixel = uint2(uint(u * float(liveDepth.get_width())),
                             uint(v * float(liveDepth.get_height())));
    float depth = liveDepth.read(depthPixel).r;
    if (!(depth > 0.0f && fabs(depth - z) < 0.035f + 0.025f * z)) return out;
    bool fresh = sampling.z != 0u;
    float3 rgb = float3(g.color.x, g.color.y, g.color.z);
    float3 ink = fresh ? float3(0.82f, 1.0f, 0.39f) : float3(0.40f, 0.89f, 0.79f);
    out.tint = float4(mix(rgb, ink, fresh ? 0.88f : 0.68f), fresh ? 0.95f : 0.63f);
    out.position = float4(2.0f * vx - 1.0f, 1.0f - 2.0f * vy, 0.5f, 1.0f);
    float diameter = (fresh ? 2.8f : 1.8f) * clamp(1.1f / sqrt(z), 0.78f, 1.25f);
    out.size = max(2.2f, camera.viewXAndPixelScale.w * diameter);
    return out;
}

fragment float4 scan_point_fragment(ScanPointOut in [[stage_in]], float2 uv [[point_coord]]) {
    float2 q = 2.0f * uv - float2(1.0f);
    float r2 = dot(q,q);
    float a = in.tint.w * saturate((1.0f - r2) * 3.5f);
    float edge = saturate((r2 - 0.25f) * 1.7f);
    float3 rgb = float3(in.tint.x, in.tint.y, in.tint.z) * (1.0f - 0.64f * edge);
    return float4(rgb * a, a);
}
#endif // !SP_SPATIAL_FX
