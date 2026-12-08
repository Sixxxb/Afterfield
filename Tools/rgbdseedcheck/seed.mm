#include "ShaderTypes.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cmath>
#include <cstdio>
#include <vector>

#include <fstream>
#include <string>
using namespace std;
template <class T> vector<T> readFile(const string &path, size_t elems) {
    vector<T> out(elems);
    ifstream f(path, ios::binary);
    if (!f.read((char *)out.data(), elems * sizeof(T))) {
        fprintf(stderr, "read error: %s", path.c_str());
        exit(2);
    }
    return out;
}
int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 8) {
            fprintf(
                stderr,
                "seed LIB INPUT_DIR VOXEL_METRES FAR_METRES RAW_RECOVERY SINGLE_DIGIT_FRAME_IDS OUTPUT_BIN\n");
            return 1;
        }
        // Maps are seeded without optimization. The empty RGB/depth render makes every sensor ray eligible;
        // the persistent voxel hash and measured prior views de-duplicate and check seeds.
        auto dev = MTLCreateSystemDefaultDevice();
        NSError *error = nil;
        auto lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]]
                                    error:&error];
        auto pipeline = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"densify_from_depth"]
                                                           error:&error];
        if (!pipeline) {
            NSLog(@"%@", error);
            return 2;
        }
        auto queue = [dev newCommandQueue];
        string folder = argv[2];
        float voxel = atof(argv[3]), far = atof(argv[4]);
        int mask = atoi(argv[5]);
        string frames = argv[6];
        const int W = 384, H = 288, w = 256, h = 192, cw = 640, ch = 480, n = W * H, voxelCount = 1 << 22,
                  capacity = 250000;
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
        auto buffer = [&](int size) {
            return [dev newBufferWithLength:size options:MTLResourceStorageModeShared];
        };
        id<MTLBuffer> buffers[] = {buffer(n * 16),
                                   buffer(n * 4),
                                   buffer(capacity * sizeof(GaussianParams)),
                                   buffer(capacity * sizeof(GaussianParams)),
                                   buffer(capacity * sizeof(GaussianParams)),
                                   buffer(SP_COUNT_SLOTS * 4),
                                   buffer(sizeof(DensifyParams)),
                                   buffer(voxelCount * 4),
                                   buffer(sizeof(VerifyParams)),
                                   buffer(capacity * SP_TEX_FLOATS * 4),
                                   buffer(capacity * SP_TEX_FLOATS * 4),
                                   buffer(capacity * SP_TEX_FLOATS * 4)};
        DensifyParams params = {};
        const bool legacyThreeDimensional = std::string(argv[1]).find("four.metallib") != std::string::npos;
        params.depthSize = {w, h};
        params.trainSize = {W, H};
        params.trainIntrinsics = {315, 315, 191.5, 143.5};
        params.depthIntrinsics = {210, 210, 127.5, 95.5};
        params.minConfidence = 1;
        params.stride = 1;
        params.capacity = capacity;
        params.minDepth = .15f;
        params.maxDepth = 4.5f;
        params.voxelMask = voxelCount - 1;
        params.scaleFactor = legacyThreeDimensional ? .6f : .75f;
        params.initOpacityLogit = legacyThreeDimensional ? log(.7f / .3f) : log(.4f / .6f);
        params.alphaThreshold = .5f;
        params.normalFlatten = .25f;
        params.planarThreshold = .985f;
        params.colorErrThreshold = .2f;
        params.depthErrAbs = .05f;
        params.depthErrRel = .08f;
        params.mixedRadius = 2;
        params.voxelMin = voxel;
        params.footprintFactor = 1.5f;
        params.textureLow = .03f;
        params.textureHigh = .08f;
        params.farFillDepth = far;
        params.useFallback = 1;
        params.useInfront = 1;
        params.fallbackEdge = legacyThreeDimensional ? 0.f : .05f;
        id<MTLTexture> priors[SP_VERIFY_VIEWS];
        std::vector<std::vector<float>> worldPoses;
        int num = 0;
        for (char frame : frames) {
            if (frame < '0' || frame > '9')
                return 2;
            int frameIdx = frame - '0';
            string prefix = folder + "/" + string(1, frame) + ".";
            auto nativeDepth = readFile<float>(prefix + "depth", w * h);
            auto mat = readFile<float>(prefix + "pose", 16);
            auto target = readFile<uint8_t>(prefix + "rgba", n * 4),
                 Y = readFile<uint8_t>(prefix + "Y", cw * ch),
                 UV = readFile<uint8_t>(prefix + "UV", cw * ch / 2);
            std::vector<uint8_t> confidence(w * h);
            for (int i = 0; i < w * h; i++)
                confidence[i] = nativeDepth[i] != 0 ? 2 : 0;
            auto depth = texture(MTLPixelFormatR32Float, w, h, nativeDepth.data(), w * 4),
                 conf = texture(MTLPixelFormatR8Uint, w, h, confidence.data(), w),
                 color = texture(MTLPixelFormatRGBA8Unorm, W, H, target.data(), W * 4),
                 lum = texture(MTLPixelFormatR8Unorm, cw, ch, Y.data(), cw),
                 chroma = texture(MTLPixelFormatRG8Unorm, cw / 2, ch / 2, UV.data(), cw);
            memcpy(&params.camRow0, mat.data(), 16);
            memcpy(&params.camRow1, mat.data() + 4, 16);
            memcpy(&params.camRow2, mat.data() + 8, 16);
            params.ownerIndex = frameIdx;
            VerifyParams vp = {};
            vp.size = {w, h};
            vp.checkFallback = 1;
            vp.minDepth = .15;
            vp.numViews = num;
            vp.tolAbs = .015;
            vp.tolRel = .01;
            vp.recoveryViews = mask ? ((1u << num) - 1u) : 0u;
            for (int j = 0; j < num; j++) {
                auto a = worldPoses[j];
                SPFloat4 *rows[3] = {&vp.w2c0[j], &vp.w2c1[j], &vp.w2c2[j]};
                for (int r = 0; r < 3; r++) {
                    *rows[r] = {a[r], a[4 + r], a[8 + r], -(a[r] * a[3] + a[4 + r] * a[7] + a[8 + r] * a[11])};
                }
                vp.intrinsics[j] = params.depthIntrinsics;
            }
            memcpy(buffers[6].contents, &params, sizeof(params));
            memcpy(buffers[8].contents, &vp, sizeof(vp));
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
                [enc setTexture:v < num ? priors[v] : depth atIndex:5 + v];
            [enc dispatchThreads:MTLSizeMake(W, H, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted)
                return 3;

            if (num < SP_VERIFY_VIEWS) {
                priors[num++] = depth;
                worldPoses.push_back(mat);
            }
            uint32_t count = ((uint32_t *)buffers[5].contents)[SP_COUNT_APPEND];
            printf("%d %u %.3f\n", frameIdx, count, 1000.0 * (cb.GPUEndTime - cb.GPUStartTime));
        }
        uint32_t count = ((uint32_t *)buffers[5].contents)[SP_COUNT_APPEND];
        if (count > capacity)
            return 3;
        ofstream out(argv[7], ios::binary);
        out.write((char *)buffers[2].contents, count * sizeof(GaussianParams));
        ofstream textureFile(string(argv[7]).substr(0, string(argv[7]).size() - 4) + ".tex", ios::binary);
        textureFile.write((char *)buffers[9].contents, count * SP_TEX_FLOATS * 4);
        return 0;
    }
}
