#include "ShaderTypes.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
// Two calibrated fronto-parallel surfaces observed from three camera positions. A regular
// grid of 3x3 holes removes native depth from the current view only. Count unique current
// image rays recovered within 2.5 cm; use small voxels to keep this a per-ray comparison.
int checkGapCoverage(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLComputePipelineState> pipeline,
                     bool baseline) {
    int failures = 0;
    constexpr int W = 384, H = 288, w = 256, h = 192, cw = 960, ch = 720, n = W * H, voxelCount = 1 << 18;
    auto texture = [&](MTLPixelFormat fmt, int width, int height, void *data, int row) {
        auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                       width:width
                                                                      height:height
                                                                   mipmapped:NO];
        desc.storageMode = MTLStorageModeShared;
        desc.usage = MTLTextureUsageShaderRead;
        auto t = [dev newTextureWithDescriptor:desc];
        [t replaceRegion:MTLRegionMake2D(0, 0, width, height) mipmapLevel:0 withBytes:data bytesPerRow:row];
        return t;
    };
    std::vector<float> nativeDepth(w * h);
    std::vector<unsigned char> confidence(w * h, 2), Y(cw * ch), UV(cw * ch / 2, 128), target(n * 4);
    auto truth = [&](int x, int y, float cameraX) {
        float worldX = (x - 127.5f) / 230.f * .75f + cameraX, worldY = (y - 95.5f) / 230.f * .75f;
        return worldX > -.3f && worldX < .15f && worldY > -.25f && worldY < .05f ? .75f : 1.2f;
    };
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            nativeDepth[y * w + x] = truth(x, y, 0);
            if (x % 16 >= 6 && x % 16 <= 8 && y % 16 >= 6 && y % 16 <= 8)
                nativeDepth[y * w + x] = 0;
        }
    id<MTLTexture> history[SP_VERIFY_VIEWS];
    VerifyParams verification = {};
    verification.numViews = 2;
    verification.size = {256, 192};
    verification.checkFallback = 1;
    verification.recoveryViews = 3;
    verification.tolAbs = .015f;
    verification.tolRel = .01f;
    verification.minDepth = .15f;
    for (int i = 0; i < SP_VERIFY_VIEWS; i++) {
        float cameraX = i == 0 ? -.04 : .06;
        std::vector<float> priorDepth(w * h);
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                priorDepth[y * w + x] = truth(x, y, cameraX);
        history[i] = texture(MTLPixelFormatR32Float, w, h, priorDepth.data(), w * 4);
        verification.w2c0[i] = {1, 0, 0, -cameraX};
        verification.w2c1[i] = {0, 1, 0, 0};
        verification.w2c2[i] = {0, 0, 1, 0};
        verification.intrinsics[i] = {230, 230, 127.5, 95.5};
    }
    for (int y = 0; y < ch; y++)
        for (int x = 0; x < cw; x++)
            Y[y * cw + x] = 100 + 40 * sin(x * .18f) + 48 * cos(y * .04f);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++)
            for (int c = 0; c < 4; c++)
                target[(y * W + x) * 4 + c] = c == 3 ? 255 : Y[(y * ch / H) * cw + x * cw / W];
    auto depth = texture(MTLPixelFormatR32Float, w, h, nativeDepth.data(), w * 4),
         conf = texture(MTLPixelFormatR8Uint, w, h, confidence.data(), w),
         color = texture(MTLPixelFormatRGBA8Unorm, W, H, target.data(), W * 4),
         lum = texture(MTLPixelFormatR8Unorm, cw, ch, Y.data(), cw),
         chroma = texture(MTLPixelFormatRG8Unorm, cw / 2, ch / 2, UV.data(), cw);
    auto buffer = [&](int size) { return [dev newBufferWithLength:size options:MTLResourceStorageModeShared]; };
    id<MTLBuffer> buffers[] = {buffer(n * 16),
                               buffer(n * 4),
                               buffer(n * sizeof(GaussianParams)),
                               buffer(n * sizeof(GaussianParams)),
                               buffer(n * sizeof(GaussianParams)),
                               buffer(SP_COUNT_SLOTS * 4),
                               buffer(sizeof(DensifyParams)),
                               buffer(voxelCount * 4),
                               buffer(sizeof(VerifyParams)),
                               buffer(n * SP_TEX_FLOATS * 4),
                               buffer(n * SP_TEX_FLOATS * 4),
                               buffer(n * SP_TEX_FLOATS * 4)};
    DensifyParams params = {};
    params.camRow0 = {1, 0, 0, 0};
    params.camRow1 = {0, 1, 0, 0};
    params.camRow2 = {0, 0, 1, 0};
    params.depthSize = {256, 192};
    params.trainSize = {384, 288};
    params.trainIntrinsics = {345, 345, 191.5, 143.5};
    params.depthIntrinsics = {230, 230, 127.5, 95.5};
    params.minConfidence = 1;
    params.stride = 1;
    params.capacity = n;
    params.minDepth = .15;
    params.maxDepth = 4.5;
    params.voxelMask = voxelCount - 1;
    params.scaleFactor = .75;
    params.alphaThreshold = .5;
    params.normalFlatten = .25;
    params.planarThreshold = .985;
    params.colorErrThreshold = .12;
    params.depthErrAbs = .05;
    params.depthErrRel = .08;
    params.mixedRadius = 2;
    params.voxelMin = .001f;
    params.footprintFactor = 0;
    params.textureLow = -1;
    params.textureHigh = -1;
    params.farFillDepth = 5.5f;
    params.useFallback = 1;
    memcpy(buffers[6].contents, &params, sizeof(params));
    memcpy(buffers[8].contents, &verification, sizeof verification);
    for (int scene = 0; scene < 2; scene++) {
        float *rgb = (float *)buffers[0].contents;
        float *z = (float *)buffers[1].contents;
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                int idx = y * W + x;
                bool covered = scene && ((x / 16 + y / 16) % 8) != 0;
                for (int c = 0; c < 3; c++)
                    rgb[idx * 4 + c] = covered ? target[idx * 4 + c] / 255.f : 0;
                rgb[idx * 4 + 3] = covered ? 1 : 0;
                z[idx] = covered ? nativeDepth[(y * h / H) * w + x * w / W] : 0;
            }
        memset(buffers[7].contents, 0, buffers[7].length);
        memset(buffers[5].contents, 0, buffers[5].length);
        auto cb = [queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pipeline];
        for (int v = 0; v < 12; v++)
            [enc setBuffer:buffers[v] offset:0 atIndex:v];
        id<MTLTexture> textures[] = {depth, conf, color, lum, chroma};
        for (int v = 0; v < 5; v++)
            [enc setTexture:textures[v] atIndex:v];
        [enc setTexture:depth atIndex:9];
        for (int v = 0; v < SP_VERIFY_VIEWS; v++)
            [enc setTexture:history[v] atIndex:5 + v];
        [enc dispatchThreads:MTLSizeMake(W, H, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted)
            return 3;
        int count = ((uint32_t *)buffers[5].contents)[SP_COUNT_APPEND];
        int missingRays = 0, accurate = 0, far = 0, other = 0;
        std::vector<int> seen(n);
        GaussianParams *surfels = (GaussianParams *)buffers[2].contents;
        for (int k = 0; k < count; k++) {
            auto g = surfels[k];
            float z = g.posOpacity.z;
            int x = std::round(params.trainIntrinsics.x * g.posOpacity.x / z + params.trainIntrinsics.z),
                y = std::round(params.trainIntrinsics.y * g.posOpacity.y / z + params.trainIntrinsics.w);
            if (x < 0 || y < 0 || x >= W || y >= H)
                continue;
            int u = (x + .5f) * w / W, v = (y + .5f) * h / H;
            if (nativeDepth[v * w + u] != 0 || seen[y * W + x]++ || (scene && ((x / 16 + y / 16) % 8) != 0))
                continue;
            if (fabs(truth(u, v, 0) - z) < .025f)
                accurate++;
            else if (z > 5)
                far++;
            else
                other++;
        }
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                int u = (x + .5f) * w / W, v = (y + .5f) * h / H;
                if (nativeDepth[v * w + u] == 0 && (!scene || ((x / 16 + y / 16) % 8) == 0))
                    missingRays++;
            }

        std::printf("%s grid %s: missing %d, recovered %d, far fill %d, other depths %d\n",
                    baseline ? "baseline" : "checked", scene ? "sparse" : "empty", missingRays, accurate, far,
                    other);
        if (other != 0 || (baseline ? accurate != 0 : accurate < .85f * missingRays))
            ++failures;
    }
    return failures;
}
