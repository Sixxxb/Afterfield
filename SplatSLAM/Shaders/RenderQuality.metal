#include "MetalCommon.h"

static inline float3 quality_camera_rgb(texture2d<float> y, texture2d<float> cbcr, float2 uv) {
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    float4 c = cbcr.sample(lin, uv);
    return saturate(sp_ycbcr_to_rgb(y.sample(lin, uv).r, c.x, c.y));
}

// The renderer and target both use sensor orientation. Crop-space q maps directly to the camera.
// Reduce an 8x8 group into two float4s. Only these statistics leave the GPU.
kernel void render_quality(texture2d<float> splats [[texture(0)]],
                           texture2d<float> y [[texture(1)]], texture2d<float> cbcr [[texture(2)]],
                           constant float4 &crop [[buffer(0)]], constant uint2 &grid [[buffer(1)]],
                           device float4 *rows [[buffer(2)]], uint2 p [[thread_position_in_grid]],
                           uint lane [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    const float3 luma(0.299f, 0.587f, 0.114f);
    threadgroup float4 color[64];
    threadgroup float2 edge[64];
    float4 c(0.0f);
    float2 e(0.0f);
    if (p.x < grid.x && p.y < grid.y) {
        float2 q = (float2(p) + 0.5f) / float2(grid);
        float2 extent(crop.z, crop.w);
        float2 uv = float2(crop.x, crop.y) + extent * q;
        float4 gs = splats.sample(lin, q);
        c.x = 1.0f;
        if (gs.a >= 0.5f) {
            float3 prediction = saturate(float3(gs.r, gs.g, gs.b));  // premultiplied over black, matching pure display
            float3 camera = quality_camera_rgb(y, cbcr, uv);
            float3 d = prediction - camera;
            c.y = 1.0f;
            c.z = dot(float3(fabs(d.x), fabs(d.y), fabs(d.z)), float3(1.0f / 3.0f));
            c.w = dot(d, d) / 3.0f;
            // Use offsets of two sensor pixels regardless of the adaptive splat-target resolution.
            float2 sensorStep = float2(2.0f) / float2(y.get_width(), y.get_height());
            float2 dq = sensorStep / extent;
            if (q.x + dq.x <= 1.0f && q.y + dq.y <= 1.0f) {
                float4 right = splats.sample(lin, q + float2(dq.x, 0));
                float4 down = splats.sample(lin, q + float2(0, dq.y));
                float2 measured = float2(
                    dot(quality_camera_rgb(y, cbcr, uv + float2(sensorStep.x, 0)) - camera, luma),
                    dot(quality_camera_rgb(y, cbcr, uv + float2(0, sensorStep.y)) - camera, luma));
                if (min(right.a, down.a) >= 0.5f && length(measured) >= 0.06f) {
                    float2 rendered = float2(dot(saturate(float3(right.r, right.g, right.b)) - prediction, luma),
                                             dot(saturate(float3(down.r, down.g, down.b)) - prediction, luma));
                    e = float2(1.0f, length(rendered - measured));
                }
            }
        }
    }
    color[lane] = c;
    edge[lane] = e;
    for (uint step = 32; step > 0; step >>= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < step) {
            color[lane] += color[lane + step];
            edge[lane] += edge[lane + step];
        }
    }
    if (lane == 0) {
        uint i = 2 * (group.y * ((grid.x + 7) / 8) + group.x);
        rows[i] = color[0];
        rows[i + 1] = float4(edge[0].x, edge[0].y, 0, 0);
    }
}
