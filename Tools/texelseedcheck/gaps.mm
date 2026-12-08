#include "ShaderTypes.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

// One unobserved training ray, two translated calibrated historical views. The analytic
// surface z - slope*x = 1 supplies both the prior depth photographs and independent truth.
int checkDepthGaps(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLComputePipelineState> pipeline, bool old) {
    enum class Case {
        Flat,
        Slanted,
        ThreeWide,
        WideGap,
        Edge,
        One,
        SameCamera,
        NoMotion,
        StaleConfidence,
        PriorHole,
        PriorJump,
        Contradicted,
        NoFarFill,
        SmoothedBaseline,
        Disabled
    };
    struct Fixture {
        Case scene;
        const char *label;
        bool supported;
    };
    const Fixture cases[] = {{Case::Flat, "isolated hole", true},
                             {Case::Slanted, "slanted surface", true},
                             {Case::ThreeWide, "3x3 gap", true},
                             {Case::SmoothedBaseline, "smoothed baseline", false},
                             {Case::NoFarFill, "far fill off", true},
                             {Case::WideGap, "unbracketed gap", false},
                             {Case::Edge, "two depth layers", false},
                             {Case::One, "one measured view", false},
                             {Case::SameCamera, "duplicate prior pose", false},
                             {Case::NoMotion, "current pose repeated", false},
                             {Case::StaleConfidence, "weak prior confidence", false},
                             {Case::PriorHole, "missing prior depth", false},
                             {Case::PriorJump, "prior depth edge", false},
                             {Case::Contradicted, "contradictory third view", false},
                             {Case::Disabled, "verification off", false}};
    constexpr int W = 64, D = 32, voxelCount = 1024;
    auto tex = [&](MTLPixelFormat fmt, int size, const void *data, int row) -> id<MTLTexture> {
        auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                       width:size
                                                                      height:size
                                                                   mipmapped:NO];
        desc.storageMode = MTLStorageModeShared;
        desc.usage = MTLTextureUsageShaderRead;
        auto t = [dev newTextureWithDescriptor:desc];
        [t replaceRegion:MTLRegionMake2D(0, 0, size, size) mipmapLevel:0 withBytes:data bytesPerRow:row];
        return t;
    };
    auto buffer = [&](size_t n) { return [dev newBufferWithLength:n options:MTLResourceStorageModeShared]; };
    std::vector<uint8_t> photo(W * W * 4, 128), confidence(D * D, 2);
    auto rgb = tex(MTLPixelFormatRGBA8Unorm, W, photo.data(), 4 * W);
    auto yTex = tex(MTLPixelFormatR8Unorm, W, photo.data(), W);
    auto chroma = tex(MTLPixelFormatRG8Unorm, W / 2, photo.data(), W);
    auto cf = tex(MTLPixelFormatR8Uint, D, confidence.data(), D);
    int failures = 0;
    for (const auto &fixture : cases) {
        @autoreleasepool {
            auto scene = fixture.scene;
            DensifyParams d = {};
            d.trainSize = {W, W};
            d.depthSize = {D, D};
            d.trainIntrinsics = {64, 64, 31.5f, 31.5f};
            d.depthIntrinsics = {32, 32, 15.5f, 15.5f};
            d.camRow0 = {1, 0, 0, 0};
            d.camRow1 = {0, 1, 0, 0};
            d.camRow2 = {0, 0, 1, 0};
            d.stride = 64;
            d.minConfidence = 1;
            d.capacity = 1;
            d.voxelMask = voxelCount - 1;
            d.voxelMin = .008f;
            d.scaleFactor = .75f;
            d.alphaThreshold = .5f;
            d.minDepth = .15f;
            d.maxDepth = 4.5f;
            d.normalFlatten = .25f;
            d.mixedRadius = 2;
            d.useFallback = 1;
            d.farFillDepth = scene == Case::NoFarFill || scene == Case::SmoothedBaseline ? 0 : 5.5f;
            VerifyParams v = {};
            v.size = {D, D};
            v.numViews = scene == Case::One ? 1 : (scene == Case::Contradicted ? 3 : 2);
            v.checkFallback = scene == Case::Disabled ? 0 : 1;
            v.recoveryViews = scene == Case::StaleConfidence ? 1 : (1u << v.numViews) - 1u;
            if (scene == Case::SmoothedBaseline) v.recoveryViews = 0;
            v.minDepth = d.minDepth;
            v.tolAbs = .015f;
            v.tolRel = .01f;
            float slope = scene == Case::Slanted ? .35f : 0;
            auto plane = [&](float pixel, float cx) {
                return (1.f + slope * cx) / (1.f - slope * (pixel - 15.5f) / 32.f);
            };
            std::vector<float> depth(D * D);
            id<MTLTexture> history[SP_VERIFY_VIEWS];
            for (int y = 0; y < D; ++y)
                for (int x = 0; x < D; ++x) {
                    int radius = scene == Case::ThreeWide ? 1 : (scene == Case::WideGap ? 2 : 0);
                    depth[y * D + x] =
                        (std::abs(x - 16) <= radius && std::abs(y - 16) <= radius) ? 0 : plane(x, 0);
                    if (scene == Case::Edge && x >= 17)
                        depth[y * D + x] = 1.7f;
                }
            auto native = tex(MTLPixelFormatR32Float, D, depth.data(), 4 * D);
            for (int i = 0; i < SP_VERIFY_VIEWS; ++i) {
                float cx = i == 0 ? -.05f : (i == 1 ? .06f : .09f);
                if (scene == Case::SameCamera)
                    cx = -.05f;
                if (scene == Case::NoMotion && i == 0)
                    cx = 0;
                v.w2c0[i] = {1, 0, 0, -cx};
                v.w2c1[i] = {0, 1, 0, 0};
                v.w2c2[i] = {0, 0, 1, 0};
                v.intrinsics[i] = d.depthIntrinsics;
                for (int y = 0; y < D; ++y)
                    for (int x = 0; x < D; ++x) {
                        float z = plane(x, cx);
                        if (scene == Case::PriorHole && i == 1)
                            z = 0;
                        if (scene == Case::PriorJump && i == 1 && x >= 14)
                            z = 1.9f;
                        if (scene == Case::Contradicted && i == 2)
                            z = 2;
                        depth[y * D + x] = z;
                    }
                history[i] = tex(MTLPixelFormatR32Float, D, depth.data(), 4 * D);
            }
            id<MTLBuffer> b[] = {buffer(W * W * 16),
                                 buffer(W * W * 4),
                                 buffer(64),
                                 buffer(64),
                                 buffer(64),
                                 buffer(SP_COUNT_SLOTS * 4),
                                 buffer(sizeof d),
                                 buffer(voxelCount * 4),
                                 buffer(sizeof v),
                                 buffer(SP_TEX_FLOATS * 4),
                                 buffer(SP_TEX_FLOATS * 4),
                                 buffer(SP_TEX_FLOATS * 4)};
            for (auto m : b)
                std::memset(m.contents, 0, m.length);
            std::memcpy(b[6].contents, &d, sizeof d);
            std::memcpy(b[8].contents, &v, sizeof v);
            auto cmd = [queue commandBuffer];
            auto enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pipeline];
            for (int i = 0; i < 12; ++i)
                [enc setBuffer:b[i] offset:0 atIndex:i];
            id<MTLTexture> t[] = {native, cf, rgb, yTex, chroma};
            for (int i = 0; i < 5; ++i)
                [enc setTexture:t[i] atIndex:i];
            [enc setTexture:native atIndex:9];
            for (int i = 0; i < SP_VERIFY_VIEWS; ++i)
                [enc setTexture:history[i] atIndex:5 + i];
            [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) {
                NSLog(@"%@", cmd.error);
                return 1;
            }
            int count = ((uint32_t *)b[5].contents)[SP_COUNT_APPEND];
            bool recover = !old && fixture.supported;
            float truth = plane(15.75f, 0);
            float expected = recover ? truth : d.farFillDepth;
            const auto &g = *(GaussianParams *)b[2].contents;
            float actual = count ? g.posOpacity[2] : 0;
            bool ok = count == (expected > 0 ? 1 : 0) && std::fabs(actual - expected) < .0001f;
            if (recover) {
                // A recovered surface carries a flattened footprint, and no unmeasured high-frequency texture.
                ok = ok && std::fabs(std::exp(g.scaleOwner[2] - g.scaleOwner[0]) - .25f) < .001f;
                for (int i = 0; i < SP_TEX_FLOATS; ++i)
                    ok = ok && ((float *)b[9].contents)[i] == 0;
            }
            std::printf("%s gap %-26s  actual %.5f m  expected %.5f m  %s\n", old ? "baseline" : "checked",
                        fixture.label, actual, expected, ok ? "ok" : "FAIL");
            if (!ok)
                ++failures;
        }
    }
    return failures;
}
