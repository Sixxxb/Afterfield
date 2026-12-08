// These two projection variants operate on a thread-local Gaussian only. The ordinary
// projection entry points compile separately without an FX argument or deformation code.
#define SP_LIVE_EWA
#include "MetalCommon.h"

static inline float3 sp_fx_xyz(float4 v) { return float3(v.x, v.y, v.z); }

// GaussianParams uses wxyz. Left multiplication rotates both material tangents in world space.
static inline float4 sp_fx_rotate_orientation(float4 q, float3 axis, float halfSin, float halfCos) {
    float3 v(q.y, q.z, q.w);
    float3 axisSin = axis * halfSin;
    float3 result = v * halfCos + axisSin * q.x + cross(axisSin, v);
    return float4(halfCos * q.x - dot(axisSin, v), result.x, result.y, result.z);
}

static inline void sp_fx_scale(thread GaussianParams& g, float multiplier) {
    float change = log(multiplier);
    g.scaleOwner = float4(g.scaleOwner.x + change, g.scaleOwner.y + change,
                          g.scaleOwner.z + change, g.scaleOwner.w);
}

static inline void sp_fx_waves(thread GaussianParams& g, constant SpatialFXUniforms& fx) {
    float3 p = sp_fx_xyz(g.posOpacity);
    float3 offset(0.0f);
    float energySum = 0.0f;
    float crestSum = 0.0f, magentaSum = 0.0f;
    for (uint i = 0; i < min(fx.activeWaveCount, 4u); ++i) {
        SpatialWaveGPU wave = fx.waves[i];
        float age = fx.currentTime - wave.originStart.w;
        float width = wave.parameters.z;
        if (age <= 0.0f || age > 3.5f || width < 1.0e-4f ||
            wave.parameters.x <= 0.0f || wave.parameters.y <= 0.0f) continue;
        float3 delta = p - sp_fx_xyz(wave.originStart);
        float distance = length(delta);
        float front = distance - age * wave.parameters.x;
        // exp(-x^2/2) < 0.01 outside this shell.
        if (front * front > 9.21034f * width * width) continue;
        float energy = exp(-front * front / (2.0f * width * width) - age * max(wave.parameters.w, 0.0f))
                     / (1.0f + 0.35f * distance);
        float3 up(0.0f, 1.0f, 0.0f);
        float3 radial = distance > 0.0001f ? delta / distance : up;
        offset += normalize(0.45f * radial + 0.89f * up) * (cos(10.0f * front) * energy * wave.parameters.y);
        energySum += energy;
        float phase = front / width;
        float crest = energy * saturate(1.0f - 0.75f * fabs(phase));
        crestSum += crest;
        magentaSum += crest * saturate(0.5f - 3.0f * phase);
    }
    if (energySum <= 0.0f) return;
    g.posOpacity = float4(p + offset, g.posOpacity.w);
    sp_fx_scale(g, 1.0f + energySum * 0.35f);
    if (crestSum > 0.0f) {
        // A cyan leading edge and magenta trailing edge retain chroma on a bright surface.
        // Mix only the base material; the original local texture residual is sampled downstream.
        float3 pigment = mix(float3(0.025f, 0.86f, 1.0f), float3(0.97f, 0.055f, 0.67f),
                             saturate(magentaSum / crestSum));
        g.color = float4(mix(sp_fx_xyz(g.color), pigment, min(0.72f, 3.5f * crestSum)), g.color.w);
    }
}

static inline void sp_fx_vortex(thread GaussianParams& g, constant SpatialFXUniforms& fx) {
    float strength = saturate(fx.vortexAxisStrength.w), radius = fx.vortexCenterRadius.w;
    float3 axis = sp_fx_xyz(fx.vortexAxisStrength);
    float3 center = sp_fx_xyz(fx.vortexCenterRadius);
    float3 delta = sp_fx_xyz(g.posOpacity) - center;
    float r = length(delta);
    if (strength < 0.0001f || r >= radius || r < 0.0001f || dot(axis, axis) < 1.0e-8f) return;
    axis = normalize(axis);
    float t = 1.0f - r / radius;
    float falloff = t * t * (3.0f - 2.0f * t);
    float halfAngle = 0.5f * strength * falloff * (5.5f / (r + 0.25f));
    float s = sin(halfAngle), c = cos(halfAngle);
    // Rodrigues rotation, sharing the half-angle terms with the surfel's quaternion.
    float3 axisCross = cross(axis, delta);
    float3 rotated = delta + 2.0f * s * (c * axisCross + s * cross(axis, axisCross));
    g.posOpacity = float4(center + rotated * (1.0f - 0.65f * strength * falloff), g.posOpacity.w);
    g.rotation = sp_fx_rotate_orientation(g.rotation, axis, s, c);
    sp_fx_scale(g, mix(1.0f, 0.45f, strength * falloff * falloff));
    float ring = (r / radius - 0.22f) / 0.14f;
    float glow = 0.85f * strength * exp(-ring * ring);
    g.color = float4(sp_fx_xyz(g.color) + float3(1.0f, 0.45f, 0.12f) * glow, g.color.w);
}

static inline void sp_fx_fold(thread GaussianParams& g, constant SpatialFXUniforms& fx) {
    float k = fx.foldForwardCurvature.w;
    float3 forward(fx.foldForwardCurvature.x, 0.0f, fx.foldForwardCurvature.z);
    if (k < 0.0001f || dot(forward, forward) < 1.0e-8f) return;
    forward = normalize(forward);
    float3 p = sp_fx_xyz(g.posOpacity);
    float3 rel = p - sp_fx_xyz(fx.foldOriginStart);
    float dz = dot(rel, forward) - fx.foldOriginStart.w;
    if (dz <= 0.0f) return;
    const float rightAngle = 1.57079632679f;
    float radius = 1.0f / k;
    float surfaceRadius = max(radius - rel.y, 0.25f);
    float angle = min(dz * k, rightAngle);
    float s = sin(0.5f * angle), c = cos(0.5f * angle);
    float advance = surfaceRadius * (2.0f * s * c);
    // 1-cos(angle) loses accuracy at small curvature. Keep the hinge continuous even for high ceilings.
    float rise = surfaceRadius * (2.0f * s * s) + max(dz - rightAngle * radius, 0.0f);
    float3 up(0.0f, 1.0f, 0.0f);
    g.posOpacity = float4(p + forward * (advance - dz) + up * rise, g.posOpacity.w);
    g.rotation = sp_fx_rotate_orientation(g.rotation, cross(forward, up), s, c);
}

static inline void sp_apply_spatial_fx(thread GaussianParams& g, constant SpatialFXUniforms& fx) {
    switch (fx.mode) {
        case 1u: sp_fx_waves(g, fx); break;
        case 2u: sp_fx_vortex(g, fx); break;
        case 3u: sp_fx_fold(g, fx); break;
    }
}

#define SP_SPATIAL_FX
#define display_preprocess display_preprocess_fx
#define live_ewa_preprocess live_ewa_preprocess_fx
#include "Display.metal"
#include "LegacyLive.metal"
