#include "ShaderTypes.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <vector>

static_assert(sizeof(SpatialFXUniforms) == 208 && alignof(SpatialFXUniforms) == 16);
static_assert(sizeof(SpatialWaveGPU) == 32 && offsetof(SpatialFXUniforms, waves) == 80);
static_assert(offsetof(SpatialFXUniforms, vortexCenterRadius) == 16 &&
              offsetof(SpatialFXUniforms, foldForwardCurvature) == 64);

static simd_float3 xyz(simd_float4 v) { return {v.x, v.y, v.z}; }
static simd_float4 packXYZ(simd_float3 v, float w) { return {v.x, v.y, v.z, w}; }
static void rotate(GaussianParams &g, simd_quatf q) {
    auto r = g.rotation;
    auto product = simd_mul(q, simd_quaternion(r.y, r.z, r.w, r.x));
    g.rotation = {product.vector.w, product.vector.x, product.vector.y, product.vector.z};
}
static void scale(GaussianParams &g, float s) {
    for (int i = 0; i < 3; ++i)
        g.scaleOwner[i] += std::log(s);
}
static bool matches(simd_float4 a, simd_float4 b) {
    for (int j = 0; j < 4; ++j)
        if (!std::isfinite(a[j]) || std::fabs(a[j] - b[j]) > 0.001f * (1 + std::fabs(b[j])))
            return false;
    return true;
}

#include "../fixedview/RasterOne.h"

int main(int argc, const char **argv) {
    @autoreleasepool {
        assert(argc == 2);
        auto device = MTLCreateSystemDefaultDevice();
        auto queue = [device newCommandQueue];
        NSError *error = nil;
        auto lib = [device newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]]
                                       error:&error];
        assert(lib);
        auto buffer = [&](size_t size) {
            return [device newBufferWithLength:size options:MTLResourceStorageModeShared];
        };
        auto gauss = buffer(sizeof(GaussianParams)), record = buffer(sizeof(DisplaySplat)), key = buffer(4),
             order = buffer(4), num = buffer(4);
        GaussianParams input = {};
        input.posOpacity = {0.38f, 0.10f, 2.2f, 2.1f};
        input.scaleOwner = {-2.4f, -2.9f, -4.0f, 831.f};
        input.rotation = {.92387953f, 0, 0, .38268343f};
        input.color = {.14f, .24f, .31f, 0};
        DisplayCamera cam = {};
        cam.row0 = {1, 0, 0, 0};
        cam.row1 = {0, 1, 0, 0};
        cam.row2 = {0, 0, 1, 0};
        cam.intrinsics = {62, 62, 159.5f, 119.5f};
        cam.targetSize = {320, 240};
        cam.numGaussians = 1;
        cam.nearZ = .05f;
        cam.farZ = 100;
        cam.limX = 2;
        cam.limY = 2;

        struct Projected {
            DisplaySplat data;
            uint32_t key;
        };
        for (bool ellipse : {false, true}) {
            NSString *name = ellipse ? @"live_ewa_preprocess" : @"display_preprocess";
            auto normal = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&error];
            auto activated = [device
                newComputePipelineStateWithFunction:[lib newFunctionWithName:[name stringByAppendingString:@"_fx"]]
                                              error:&error];
            assert(normal && activated);
            auto project = [&](GaussianParams g, const SpatialFXUniforms *fx) -> Projected {
                memcpy(gauss.contents, &g, sizeof(g));
                memset(record.contents, 0, record.length);
                memset(num.contents, 0, 4);
                auto command = [queue commandBuffer];
                auto enc = [command computeCommandEncoder];
                [enc setComputePipelineState:fx ? activated : normal];
                [enc setBuffer:gauss offset:0 atIndex:0];
                [enc setBytes:&cam length:sizeof(cam) atIndex:1];
                [enc setBuffer:record offset:0 atIndex:2];
                [enc setBuffer:key offset:0 atIndex:3];
                [enc setBuffer:order offset:0 atIndex:4];
                [enc setBuffer:num offset:0 atIndex:5];
                simd_float2 disabled = {-1, 0};
                simd_float4 echo = {0, 0, 0, -1};
                uint32_t zero = 0;
                [enc setBytes:&disabled length:sizeof(disabled) atIndex:6];
                [enc setBytes:&zero length:4 atIndex:7];
                [enc setBytes:&zero length:4 atIndex:8];
                [enc setBytes:&zero length:4 atIndex:9];
                [enc setBytes:&echo length:sizeof(echo) atIndex:10];
                [enc setBuffer:num offset:0 atIndex:15];   // v8.1 index-mode inputs (unused in direct mode)
                [enc setBuffer:num offset:0 atIndex:16];
                if (fx)
                    [enc setBytes:fx length:sizeof(*fx) atIndex:11];
                [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc endEncoding];
                [command commit];
                [command waitUntilCompleted];
                assert(command.status == MTLCommandBufferStatusCompleted && *(uint32_t *)num.contents == 1);
                assert(memcmp(&g, gauss.contents, sizeof(g)) == 0);
                return {*(DisplaySplat *)record.contents, *(uint32_t *)key.contents};
            };
            auto equivalent = [&](GaussianParams g, SpatialFXUniforms fx, GaussianParams expected) {
                auto a = project(g, &fx), b = project(expected, nullptr);
                assert(matches(a.data.bbox, b.data.bbox) && matches(a.data.h0, b.data.h0));
                assert(matches(a.data.h1, b.data.h1) && matches(a.data.h2, b.data.h2));
                assert(matches(a.data.color, b.data.color) && a.key == b.key &&
                       a.data.surfelIndex == b.data.surfelIndex);
                return a;
            };
            SpatialFXUniforms f = {};
            equivalent(input, f, input);
            f.mode = 1;
            f.currentTime = 1.f;
            f.activeWaveCount = 1;
            f.waves[0].originStart = {.38f, .10f, 1.7f, 1.f - .15625f};
            f.waves[0].parameters = {3.2f, .14f, .22f, 1.6f};
            const simd_float3 up = {0, 1, 0}, axisZ = {0, 0, 1};
            float energy = std::exp(-.15625f * 1.6f) / (1 + .35f * .5f);
            auto waving = input;
            waving.posOpacity =
                packXYZ(xyz(input.posOpacity) + simd_normalize(.45f * axisZ + .89f * up) * (.14f * energy),
                        input.posOpacity.w);
            scale(waving, 1 + energy * .35f);
            simd_float3 cyan = {.025f, .86f, 1}, pink = {.97f, .055f, .67f};
            auto pigment = (cyan + pink) * 0.5f;
            waving.color = packXYZ(xyz(input.color) + (pigment - xyz(input.color)) * std::min(.72f, 3.5f * energy),
                                   input.color.w);
            auto active = equivalent(input, f, waving);
            auto bright = input;
            bright.color = {.9f, .9f, .9f, 0};
            bright.posOpacity.z += .055f;
            auto leading = project(bright, &f).data.color;
            bright.posOpacity.z -= .110f;
            auto trailing = project(bright, &f).data.color;
            assert(leading.z - leading.x > .5f && trailing.x - trailing.y > .5f);
            bright.posOpacity.z += .055f + 1.6f * .22f;
            assert(simd_all(project(bright, &f).data.color == project(bright, nullptr).data.color));
            auto neighbor = input;
            neighbor.posOpacity.x += 1.4f;
            neighbor.posOpacity.z += .012f;
            auto untouched = project(neighbor, nullptr), outside = project(neighbor, &f);
            assert(std::memcmp(&untouched.data, &outside.data, sizeof(DisplaySplat)) == 0 &&
                   untouched.key == outside.key);
            auto before = raster(device, queue, lib, untouched.data, ellipse),
                 after = raster(device, queue, lib, outside.data, ellipse);
            assert(before == after);
            size_t drawn = 0;
            for (size_t i = 3; i < before.size(); i += 4)
                drawn += before[i] != 0;
            assert(drawn > 0);
            printf("%s off-shell matched all %zu RGBA16F pixels, including %zu covered.\n", name.UTF8String,
                   before.size() / 4, drawn);
            printf("%s bright shell RGB leading (%.3f,%.3f,%.3f) trailing (%.3f,%.3f,%.3f); off-shell projection "
                   "bit-identical.\n",
                   name.UTF8String, leading.x, leading.y, leading.z, trailing.x, trailing.y, trailing.z);
            assert(project(input, nullptr).key > project(neighbor, nullptr).key &&
                   active.key < project(neighbor, &f).key);
            auto four = f;
            four.activeWaveCount = 4;
            for (int i = 1; i < 4; ++i)
                four.waves[i] = four.waves[0];
            auto extra = four;
            extra.activeWaveCount = 12;
            auto a4 = project(input, &four), a12 = project(input, &extra);
            assert(matches(a4.data.bbox, a12.data.bbox) && matches(a4.data.color, a12.data.color) &&
                   a4.key == a12.key);
            assert(a4.key != active.key);
            f.currentTime = 5;
            equivalent(input, f, input);
            f.currentTime = 0;
            equivalent(input, f, input);

            f = {};
            f.mode = 2;
            f.vortexCenterRadius = {0, 0, 2, 1.1f};
            f.vortexAxisStrength = {0, 1, 0, .82f};
            auto swirling = input;
            simd_float3 center = {0, 0, 2};
            auto d = xyz(input.posOpacity) - center;
            float r = simd_length(d);
            float t = 1 - r / 1.1f;
            float fall = t * t * (3 - 2 * t), s = .82f;
            auto spin = simd_quaternion(s * fall * 5.5f / (r + .25f), up);
            swirling.posOpacity = packXYZ(center + simd_act(spin, d) * (1 - .65f * s * fall), input.posOpacity.w);
            rotate(swirling, spin);
            scale(swirling, 1 - .55f * s * fall * fall);
            float ring = (r / 1.1f - .22f) / .14f;
            simd_float3 orange = {1, .45f, .12f};
            swirling.color =
                packXYZ(xyz(input.color) + orange * (.85f * s * std::exp(-ring * ring)), input.color.w);
            equivalent(input, f, swirling);
            f.vortexCenterRadius.w = .1f;
            equivalent(input, f, input);
            f.vortexCenterRadius.w = 1.1f;
            f.vortexAxisStrength.w = 0;
            equivalent(input, f, input);

            f = {};
            f.mode = 3;
            f.foldOriginStart = {0, 0, 0, .60f};
            f.foldForwardCurvature = {0, 0, 1, .65f};
            for (float depth : {0.4f, 2.20f, 4.30f}) {
                auto g = input;
                g.posOpacity.z = depth;
                auto bent = g;
                double dz = depth - .60, rad = 1. / .65;
                if (dz > 0) {
                    double angle = std::min(dz * .65, M_PI / 2), rr = rad - double(g.posOpacity.y);
                    bent.posOpacity.z = .60 + rr * std::sin(angle);
                    bent.posOpacity.y = rad - rr * std::cos(angle) + std::max(dz - rad * M_PI / 2, 0.);
                    rotate(bent, simd_quaternion(float(angle), simd_float3{-1, 0, 0}));
                }
                equivalent(g, f, bent);
            }
            f.foldForwardCurvature.w = 0;
            equivalent(input, f, input);
            printf("%s passed canonical immutability, shell expiry and four-wave cap, deformed depth sort, vortex "
                   "orientation, fold arc and vertical continuation.\n",
                   name.UTF8String);
        }
    }
}
