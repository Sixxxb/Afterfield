// All writes target a frozen, private editing snapshot. Rendering only reads it.
#define SP_LIVE_EWA
#include "MetalCommon.h"

static inline float3 sp_edit_xyz(float4 v) { return float3(v.x, v.y, v.z); }

static inline bool sp_edit_hidden(SplatEditMeta m, constant EditAndLightUniforms& u) {
    return (m.flags & SP_EDIT_HIDDEN) != 0u ||
           (m.groupId < SP_EDIT_GROUPS && (u.hiddenGroups & (1u << m.groupId)) != 0u);
}

static inline float3 sp_edit_position(float3 p, uint group, constant EditAndLightUniforms& u) {
    if (group == 0u || group >= SP_EDIT_GROUPS) return p;
    constant GroupTransform& t = u.groups[group];
    return sp_edit_xyz(t.column0) * p.x + sp_edit_xyz(t.column1) * p.y +
           sp_edit_xyz(t.column2) * p.z + sp_edit_xyz(t.column3);
}

static inline float3 sp_edit_normal(thread const GaussianParams& g) {
    float3 axis = float3(0, 0, 1);
    if (g.scaleOwner.x < g.scaleOwner.z && g.scaleOwner.x <= g.scaleOwner.y) axis = float3(1, 0, 0);
    else if (g.scaleOwner.y < g.scaleOwner.z) axis = float3(0, 1, 0);
    // Normalise the trained wxyz quaternion in the rotation formula, including for prior maps.
    float4 q = g.rotation;
    float3 v(q.y, q.z, q.w);
    float norm2 = dot(q, q);
    if (norm2 <= 1.0e-12f) return axis;
    float3 qCross = cross(v, axis);
    return axis + (2.0f / norm2) * (q.x * qCross + cross(v, qCross));
}

static inline float3 sp_edit_irradiance(thread const GaussianParams& g, constant EditAndLightUniforms& u) {
    float3 p = sp_edit_xyz(g.posOpacity);
    float3 normal = sp_edit_normal(g);
    if (dot(normal, sp_edit_xyz(u.cameraTime) - p) < 0) normal = normal * -1.0f;
    float3 dir = sp_edit_xyz(u.lightDirectionOuter);
    dir = dir / max(length(dir), 1.0e-6f);
    float3 toLight = dir * -1.0f;
    float falloff = 1.0f;
    if (u.lightKind != 0u) {
        float3 delta = sp_edit_xyz(u.lightPositionIntensity) - p;
        float d2 = dot(delta, delta);
        toLight = delta / max(sqrt(d2), 1.0e-6f);
        falloff = 1.0f / (1.0f + 0.8f * d2);
        if (u.lightKind == 2u) {
            float cone = dot(dir, toLight * -1.0f);
            float t = saturate((cone - u.lightDirectionOuter.w) /
                               max(u.lightColorInner.w - u.lightDirectionOuter.w, 1.0e-4f));
            falloff *= t * t * (3.0f - 2.0f * t);
        }
    }
    float diffuse = max(dot(normal, toLight), 0.0f);
    float3 irradiance = sp_edit_xyz(u.ambientTintIntensity) * max(u.ambientTintIntensity.w, 0.0f) +
                        sp_edit_xyz(u.lightColorInner) * (max(u.lightPositionIntensity.w, 0.0f) * diffuse * falloff);
    return irradiance;
}

static inline float3 sp_edit_display(thread GaussianParams& g, SplatEditMeta m, constant EditAndLightUniforms& u) {
    if (m.groupId != 0u && m.groupId < SP_EDIT_GROUPS) {
        g.posOpacity = float4(sp_edit_position(sp_edit_xyz(g.posOpacity), m.groupId, u), g.posOpacity.w);
        g.rotation = sp_quat_mul(u.groups[m.groupId].rotationQuat, g.rotation);
    }
    float3 gain = u.lightingMode != 0u ? sp_edit_irradiance(g, u) : float3(1.0f);
    float3 rgb = sp_edit_xyz(g.color) * gain;
    if ((m.flags & SP_EDIT_SELECTED) != 0u && u.cameraTime.w >= 0.0f) {
        float3 view = sp_edit_xyz(u.cameraTime) - sp_edit_xyz(g.posOpacity);
        float rim = 1.0f - saturate(fabs(dot(sp_edit_normal(g), view)) / max(length(view), 1.0e-6f));
        float pulse = (0.23f + 0.24f * rim * rim) * (0.8f + 0.2f * sin(4.0f * u.cameraTime.w));
        rgb = mix(rgb, float3(0.02f, 0.96f, 0.73f), pulse);
        gain *= 1.0f - pulse;
    }
    g.color = float4(rgb, g.color.w);
    return gain;
}

// Selection is computed in the exact pose of the captured mask. Binary R8Unorm, top-left origin.
// The two affines allow a cropped viewport image or a full native image to be used explicitly.
static inline bool sp_edit_candidate(float3 world, constant SplatSelectionParams& p,
                                      texture2d<float, access::read> mask, thread float& distance2) {
    float3 seed = sp_edit_xyz(p.seedRadius);
    float3 d = world - seed;
    distance2 = dot(d, d);
    if (p.useMask == 0u) return p.seedRadius.w > 0 && distance2 <= p.seedRadius.w * p.seedRadius.w;
    // A merged Vision instance can include a tabletop. Keep the selection local to the tapped object.
    if (distance2 > 0.35f * 0.35f) return false;
    float3 camera = sp_xform(p.row0, p.row1, p.row2, world);
    float seedZ = dot(sp_edit_xyz(p.row2), seed) + p.row2.w;
    if (camera.z <= 0.05f || fabs(camera.z - seedZ) > p.depthTolerance) return false;
    float3 uv((p.intrinsics.x * camera.x / camera.z + p.intrinsics.z + 0.5f) / float(p.imageSize.x),
              (p.intrinsics.y * camera.y / camera.z + p.intrinsics.w + 0.5f) / float(p.imageSize.y), 1.0f);
    float x = dot(sp_edit_xyz(p.imageToMask0), uv), y = dot(sp_edit_xyz(p.imageToMask1), uv);
    if (x < 0.0f || y < 0.0f || x >= 1.0f || y >= 1.0f) return false;
    return mask.read(uint2(uint(x * mask.get_width()), uint(y * mask.get_height()))).x > 0.5f;
}

kernel void initSplatEdits(device SplatEditMeta* meta [[buffer(0)]], device uint* textureSources [[buffer(1)]],
                           constant uint& count [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    meta[i] = SplatEditMeta{0, 0};
    textureSources[i] = i;
}

// Pass 1 arbitrates overlapping original objects and moved/cloned groups by distance to the actual tapped point.
kernel void findSplatEditGroup(device const GaussianParams* gaussians [[buffer(0)]], device const SplatEditMeta* meta [[buffer(1)]],
                               constant EditAndLightUniforms& u [[buffer(2)]], constant SplatSelectionParams& p [[buffer(3)]],
                               device atomic_uint* pickKey [[buffer(4)]], texture2d<float, access::read> mask [[texture(0)]],
                               uint i [[thread_position_in_grid]]) {
    if (i >= p.count) return;
    SplatEditMeta m = meta[i];
    if (sp_edit_hidden(m, u) || gaussians[i].posOpacity.w < -5.537f || m.groupId >= SP_EDIT_GROUPS) return;
    float3 world = sp_edit_position(sp_edit_xyz(gaussians[i].posOpacity), m.groupId, u);
    float dist2;
    if (!sp_edit_candidate(world, p, mask, dist2)) return;
    // Quantisation to 0.1 mm gives a stable closest group, with five low bits for group ID.
    uint distanceKey = uint(min(sqrt(dist2) * 10000.0f, 1.e8f));
    uint closest = ~simd_max(~((distanceKey << 5u) | uint(m.groupId)));
    if (simd_is_first()) atomic_fetch_min_explicit(pickKey, closest, memory_order_relaxed);
}

// Pass 2 selects the entire winning existing group or assigns only ungrouped hits to a fresh group.
kernel void selectSplatsByMask(device const GaussianParams* gaussians [[buffer(0)]], device SplatEditMeta* meta [[buffer(1)]],
                               constant EditAndLightUniforms& u [[buffer(2)]], constant SplatSelectionParams& p [[buffer(3)]],
                               device atomic_uint* pickKey [[buffer(4)]], device atomic_uint* result [[buffer(5)]],
                               texture2d<float, access::read> mask [[texture(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.count) return;
    SplatEditMeta m = meta[i];
    m.flags &= ~SP_EDIT_SELECTED;
    uint picked = atomic_load_explicit(pickKey, memory_order_relaxed);
    uint group = picked & 31u;
    bool hit = false;
    if (picked != 0xffffffffu && !sp_edit_hidden(m, u)) {
        if (group != 0u) {
            hit = uint(m.groupId) == group;
        } else if (m.groupId == 0u && p.newGroup > 0u && p.newGroup < SP_EDIT_GROUPS &&
                   gaussians[i].posOpacity.w >= -5.537f) {
            float dist2;
            hit = sp_edit_candidate(sp_edit_xyz(gaussians[i].posOpacity), p, mask, dist2);
            if (hit) m.groupId = ushort(p.newGroup);
        }
    }
    if (hit) m.flags |= SP_EDIT_SELECTED;
    uint hits = simd_sum(hit ? 1u : 0u);
    if (simd_is_first() && hits > 0u) {
        atomic_fetch_add_explicit(result, hits, memory_order_relaxed);
        atomic_store_explicit(result + 1, group != 0u ? group : p.newGroup, memory_order_relaxed);
    }
    meta[i] = m;
}

kernel void cloneSelectedSplats(device GaussianParams* scratch [[buffer(0)]], device SplatEditMeta* meta [[buffer(1)]],
                                device uint* textureSources [[buffer(2)]], constant SplatCloneParams& p [[buffer(3)]],
                                device atomic_uint* count [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.count || p.newGroup == 0u || p.newGroup >= SP_EDIT_GROUPS || p.count > p.capacity ||
        p.selectedCount > p.capacity - p.count) return;
    SplatEditMeta m = meta[i];
    bool selected = (m.flags & (SP_EDIT_SELECTED | SP_EDIT_HIDDEN)) == SP_EDIT_SELECTED;
    uint rank = simd_prefix_exclusive_sum(selected ? 1u : 0u);
    uint total = simd_sum(selected ? 1u : 0u);
    uint base = 0u;
    if (simd_is_first() && total > 0u) base = atomic_fetch_add_explicit(count, total, memory_order_relaxed);
    uint offset = simd_broadcast_first(base) + rank;
    if (!selected) return;
    if (offset >= p.capacity - p.count) return;
    uint dst = p.count + offset;
    scratch[dst] = scratch[i];
    textureSources[dst] = textureSources[i];
    meta[dst] = SplatEditMeta{ushort(p.newGroup), ushort(SP_EDIT_SELECTED)};
    m.flags &= ~SP_EDIT_SELECTED;
    meta[i] = m;
}

kernel void updateSplatEditFlags(device SplatEditMeta* meta [[buffer(0)]], constant SplatFlagParams& p [[buffer(1)]],
                                 uint i [[thread_position_in_grid]]) {
    if (i >= p.count) return;
    SplatEditMeta m = meta[i];
    if (p.group == 0xffffffffu || p.group == uint(m.groupId))
        meta[i].flags = ushort((uint(m.flags) & ~p.clearFlags) | p.setFlags);
}

#define SP_SPATIAL_EDIT
#define display_preprocess display_preprocess_edit
#define live_ewa_preprocess live_ewa_preprocess_edit
#define splat_vertex splat_edit_vertex
#define splat_fragment splat_edit_fragment
#include "Display.metal"
#include "LegacyLive.metal"
