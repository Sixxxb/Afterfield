#include "../fixedview/RasterOne.h"
#include "ShaderTypes.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static_assert(sizeof(SplatEditMeta) == 4 && sizeof(GroupTransform) == 80 && alignof(GroupTransform) == 16);
static_assert(sizeof(EditAndLightUniforms) == 2656 && alignof(EditAndLightUniforms) == 16);
static_assert(offsetof(EditAndLightUniforms, cameraTime) == 2576);
static_assert(sizeof(SplatSelectionParams) == 144 && alignof(SplatSelectionParams) == 16);
static_assert(sizeof(SplatCloneParams) == 16 && sizeof(SplatFlagParams) == 16);
static_assert(alignof(SplatCloneParams) == 16 && alignof(SplatFlagParams) == 16);

static GroupTransform identity() { return {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}, {1, 0, 0, 0}}; }

int main(int argc, const char **argv) {
    @autoreleasepool {
        assert(argc == 2);
        auto device = MTLCreateSystemDefaultDevice();
        auto queue = [device newCommandQueue];
        NSError *error = nil;
        auto library = [device newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]]
                                           error:&error];
        assert(library);
        auto buffer = [&](size_t count) {
            return [device newBufferWithLength:count options:MTLResourceStorageModeShared];
        };
        auto dispatch = [&](NSString *name, unsigned n, void (^bind)(id<MTLComputeCommandEncoder>)) {
            auto pipeline = [device newComputePipelineStateWithFunction:[library newFunctionWithName:name]
                                                                  error:&error];
            assert(pipeline);
            auto cb = [queue commandBuffer];
            auto ce = [cb computeCommandEncoder];
            [ce setComputePipelineState:pipeline];
            bind(ce);
            [ce dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [ce endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted);
        };
        const uint32_t initial = 5, capacity = 12;
        auto canonical = buffer(initial * sizeof(GaussianParams)),
             scratch = buffer(capacity * sizeof(GaussianParams));
        auto meta = buffer(capacity * sizeof(SplatEditMeta)), src = buffer(capacity * 4), pick = buffer(4),
             result = buffer(8);
        auto gaussians = (GaussianParams *)canonical.contents;
        for (unsigned i = 0; i < initial; ++i) {
            gaussians[i] = {};
            gaussians[i].posOpacity = {0, 0, 1, 3};
            gaussians[i].scaleOwner = {-3.f, -4.f, -5.f, 77};
            gaussians[i].rotation = {2, 0, 0, 0}; // real maps may contain nonunit quaternions
            gaussians[i].color = {.52f, .42f, .32f, 0};
        }
        gaussians[1].posOpacity.x = .02f;
        gaussians[2].posOpacity.x = -.02f;
        gaussians[3].posOpacity.x = .36f;
        gaussians[4].posOpacity.z = 1.27f; // within the 35 cm sphere, behind the 25 cm depth gate
        std::vector<GaussianParams> original(gaussians, gaussians + initial);
        memcpy(scratch.contents, canonical.contents, initial * sizeof(GaussianParams));
        dispatch(@"initSplatEdits", initial, ^(id<MTLComputeCommandEncoder> e) {
          [e setBuffer:meta offset:0 atIndex:0];
          [e setBuffer:src offset:0 atIndex:1];
          [e setBytes:&initial length:4 atIndex:2];
        });
        auto metadata = (SplatEditMeta *)meta.contents;
        auto sources = (uint32_t *)src.contents;
        for (unsigned i = 0; i < initial; ++i)
            assert(sources[i] == i && metadata[i].flags == 0 && metadata[i].groupId == 0);
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
                                                                     width:8
                                                                    height:8
                                                                 mipmapped:NO];
        td.storageMode = MTLStorageModeShared;
        td.usage = MTLTextureUsageShaderRead;
        auto mask = [device newTextureWithDescriptor:td];
        std::array<uint8_t, 64> maskPixels = {};
        maskPixels[35] = maskPixels[36] = 255;
        [mask replaceRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0 withBytes:maskPixels.data() bytesPerRow:8];
        EditAndLightUniforms u = {};
        for (auto &group : u.groups)
            group = identity();
        SplatSelectionParams p = {};
        p.row0 = {1, 0, 0, 0};
        p.row1 = {0, 1, 0, 0};
        p.row2 = {0, 0, 1, 0};
        p.intrinsics = {32, 32, 31.5f, 31.5f};
        p.imageToMask0 = {1, 0, 0, 0};
        p.imageToMask1 = {0, 1, 0, 0};
        p.imageSize = {64, 64};
        p.seedRadius = {0, 0, 1, .18f};
        p.count = initial;
        p.newGroup = 1;
        p.useMask = 1;
        p.depthTolerance = .25f;
        auto select = [&]() {
            memset(pick.contents, 255, 4);
            memset(result.contents, 0, 8);
            for (NSString *name in @[ @"findSplatEditGroup", @"selectSplatsByMask" ]) {
                dispatch(name, p.count, ^(id<MTLComputeCommandEncoder> e) {
                  [e setBuffer:scratch offset:0 atIndex:0];
                  [e setBuffer:meta offset:0 atIndex:1];
                  [e setBytes:&u length:sizeof(u) atIndex:2];
                  [e setBytes:&p length:sizeof(p) atIndex:3];
                  [e setBuffer:pick offset:0 atIndex:4];
                  [e setTexture:mask atIndex:0];
                  if ([name isEqualToString:@"selectSplatsByMask"])
                      [e setBuffer:result offset:0 atIndex:5];
                });
            }
            return *(simd_uint2 *)result.contents;
        };
        p.imageToMask0 = {0,0,0,0}; // map the same surface to a background pixel
        assert(select().x == 0);
        p.imageToMask0 = {1,0,0,0};
        maskPixels.fill(255); // even a merged Vision foreground must reject both geometric outliers
        [mask replaceRegion:MTLRegionMake2D(0,0,8,8) mipmapLevel:0 withBytes:maskPixels.data() bytesPerRow:8];
        auto s = select();
        assert(s.x == 3 && s.y == 1 && metadata[3].flags == 0 && metadata[4].flags == 0);
        auto clone = [&](unsigned cap, unsigned newGroup, unsigned selected) {
            SplatCloneParams cp = {p.count, cap, newGroup, selected};
            memset(result.contents, 0, 4);
            dispatch(@"cloneSelectedSplats", p.count, ^(id<MTLComputeCommandEncoder> e) {
              [e setBuffer:scratch offset:0 atIndex:0];
              [e setBuffer:meta offset:0 atIndex:1];
              [e setBuffer:src offset:0 atIndex:2];
              [e setBytes:&cp length:sizeof(cp) atIndex:3];
              [e setBuffer:result offset:0 atIndex:4];
            });
            return *(uint32_t *)result.contents;
        };
        assert(clone(7, 31, 3) == 0 && metadata[0].flags == SP_EDIT_SELECTED);
        assert(clone(capacity, 31, 3) == 3);
        p.count += 3;
        for (unsigned i = initial; i < p.count; ++i) {
            assert(metadata[i].flags == 1 && metadata[i].groupId == 31 && sources[i] < 3);
            assert(memcmp((GaussianParams *)scratch.contents + i, gaussians + sources[i],
                          sizeof(GaussianParams)) == 0);
        }
        // A 90 degree yaw about the tapped point, plus 45 cm to the right.
        u.groups[31] = {
            {0, 0, -1, 0}, {0, 1, 0, 0}, {1, 0, 0, 0}, {-.55f, 0, 1, 1}, {.70710678f, 0, .70710678f, 0}};
        p.seedRadius = {.45f, 0, 1, .005f};
        p.useMask = 0;
        p.newGroup = 2;
        s = select();
        assert(s.x == 3 && s.y == 31); // the small brush hit only one member of a moved group
        u.hiddenGroups = 1u << 31;
        s = select();
        assert(s.x == 0);
        u.hiddenGroups = 0;
        s = select();
        assert(s.x == 3 && s.y == 31);
        assert(clone(capacity, 2, 3) == 3);
        for (unsigned i = p.count; i < p.count + 3; ++i)
            assert(sources[i] < 3 && metadata[i].groupId == 2);
        p.count += 3;
        auto flags = [&](unsigned group, unsigned set, unsigned clear) {
            SplatFlagParams f = {p.count, group, set, clear};
            dispatch(@"updateSplatEditFlags", p.count, ^(id<MTLComputeCommandEncoder> e) {
              [e setBuffer:meta offset:0 atIndex:0];
              [e setBytes:&f length:sizeof(f) atIndex:1];
            });
        };
        flags(UINT32_MAX, 0, SP_EDIT_SELECTED);
        flags(1, SP_EDIT_HIDDEN, 0);
        assert((metadata[0].flags & SP_EDIT_HIDDEN) != 0);
        flags(1, 0, SP_EDIT_HIDDEN);
        assert(memcmp(canonical.contents, original.data(), initial * sizeof(GaussianParams)) == 0);
        auto records = buffer(capacity * sizeof(DisplaySplat)), keys = buffer(capacity * 4),
             indices = buffer(capacity * 4), visible = buffer(4);
        DisplayCamera camera = {};
        camera.row0 = p.row0;
        camera.row1 = p.row1;
        camera.row2 = p.row2;
        camera.intrinsics = p.intrinsics;
        camera.targetSize = {64, 64};
        camera.nearZ = .05f;
        camera.farZ = 100;
        camera.limX = 1.3f;
        camera.limY = 1.3f;
        auto project = [&](NSString *base, bool editing, unsigned n) {
            const auto count = n;
            auto cam = camera;
            cam.numGaussians = count;
            memset(visible.contents, 0, 4);
            memset(records.contents, 0, records.length);
            dispatch(editing ? [base stringByAppendingString:@"_edit"] : base, n,
                     ^(id<MTLComputeCommandEncoder> e) {
                       [e setBuffer:scratch offset:0 atIndex:0];
                       [e setBytes:&cam length:sizeof(cam) atIndex:1];
                       [e setBuffer:records offset:0 atIndex:2];
                       [e setBuffer:keys offset:0 atIndex:3];
                       [e setBuffer:indices offset:0 atIndex:4];
                       [e setBuffer:visible offset:0 atIndex:5];
                       simd_float2 off = {-1, 0};
                       uint32_t zero = 0;
                       simd_float4 echo = {0, 0, 0, -1};
                       [e setBytes:&off length:sizeof(off) atIndex:6];
                       [e setBytes:&zero length:4 atIndex:7];
                       [e setBytes:&zero length:4 atIndex:8];
                       [e setBytes:&zero length:4 atIndex:9];
                       [e setBytes:&echo length:sizeof(echo) atIndex:10];
                       [e setBuffer:visible offset:0 atIndex:15];   // v8.1 index-mode inputs (unused in direct mode)
                       [e setBuffer:visible offset:0 atIndex:16];
                       if (editing) {
                           [e setBytes:&u length:sizeof(u) atIndex:12];
                           [e setBuffer:meta offset:0 atIndex:13];
                           [e setBuffer:src offset:0 atIndex:14];
                       }
                     });
            const unsigned kept = *(uint32_t *)visible.contents;
            auto ds = (DisplaySplat *)records.contents;
            return std::vector<DisplaySplat>(ds, ds + kept);
        };
        for (NSString *base in @[ @"live_ewa_preprocess", @"display_preprocess" ]) {
            u.hiddenGroups = 0;
            u.lightingMode = 0;
            auto ref = project(base, false, initial), edit = project(base, true, initial);
            assert(ref.size() == initial && edit.size() == ref.size());
            assert(memcmp(ref.data(), edit.data(), ref.size() * sizeof(DisplaySplat)) == 0);
            u.hiddenGroups = (1u << 1) | (1u << 2);
            auto transformed = project(base, true, p.count);
            assert(transformed.size() == 5);
            unsigned withOriginalTexture = 0;
            for (auto &ds : transformed)
                if (ds.surfelIndex < 3) {
                    assert(ds.bbox.x > .38f);
                    ++withOriginalTexture;
                }
            assert(withOriginalTexture == 3);
            u.hiddenGroups = 0;
            flags(1, SP_EDIT_SELECTED, 0);
            auto selected = project(base, true, initial);
            assert(selected[0].color.y > ref[0].color.y && selected[0].color.x < ref[0].color.x);
            u.cameraTime.w = -1;
            auto unhighlighted = project(base, true, initial);
            assert(memcmp(&unhighlighted[0].color, &ref[0].color, sizeof(simd_float4)) == 0);
            u.cameraTime.w = 0;
            flags(1, 0, SP_EDIT_SELECTED);
            u.cameraTime = {0, 0, 0, 0};
            u.lightingMode = 3;
            u.lightKind = 2;
            u.ambientTintIntensity = {1, 1, 1, .1f};
            u.lightPositionIntensity = {0, 0, 0, 1};
            u.lightDirectionOuter = {0, 0, 1, .92f};
            u.lightColorInner = {1, 1, 1, .98f};
            auto illuminated = project(base, true, initial);
            if ([base isEqualToString:@"display_preprocess"]) {
                auto baseline = raster(device, queue, library, ref[0], false, false, 64, 64);
                auto neutral = raster(device, queue, library, edit[0], false, true, 64, 64);
                assert(neutral == baseline);
                auto saved = u;
                u.ambientTintIntensity.w = 0;
                u.lightPositionIntensity.w = 0;
                auto black = project(base, true, initial);
                auto unlit = raster(device, queue, library, black[0], false, true, 64, 64);
                size_t covered = 0;
                for (size_t i = 0; i < unlit.size(); i += 4) {
                    assert(unlit[i] == 0 && unlit[i + 1] == 0 && unlit[i + 2] == 0 &&
                           unlit[i + 3] == baseline[i + 3]);
                    if (unlit[i + 3] != 0)
                        ++covered;
                }
                assert(covered > 0);
                printf("Detailed textured edit: %zu exact neutral RGBA16F pixels; zero light disabled the full "
                       "4x4 residual on all %zu covered pixels.\n",
                       baseline.size() / 4, covered);
                u = saved;
            }
            u.lightDirectionOuter.z = -1;
            auto dark = project(base, true, initial);
            assert(fabs(illuminated[0].color.x - .52f * (.1f + 1 / 1.8f)) < .001f);
            assert(fabs(dark[0].color.x - .052f) < .001f);
            u.lightKind = 1;
            auto point = project(base, true, initial);
            assert(fabs(point[0].color.x - illuminated[0].color.x) < .001f);
            u.lightKind = 0;
            u.lightingMode = 1;
            u.lightDirectionOuter.z = 1;
            auto day = project(base, true, initial);
            assert(fabs(day[0].color.x - .572f) < .001f);
            // Rotate the shortest axis sideways. Sun is now tangent, leaving only ambient.
            u.groups[1] = identity();
            u.groups[1].rotationQuat = {.70710678f, 0, .70710678f, 0};
            auto sideways = project(base, true, initial);
            assert(fabs(sideways[0].color.x - .052f) < .001f);
            u.groups[1] = identity();
            u.lightingMode = 0;
            printf("%s passed exact neutral records, hidden low lanes, clone texture indices, transformed "
                   "surfels, selection tint, shortest-axis lighting, point and torch.\n",
                   base.UTF8String);
        }
        assert(memcmp(canonical.contents, original.data(), initial * sizeof(GaussianParams)) == 0);
        puts("Mask and depth rejected occluded background; transformed clones were selected as a whole; clone "
             "capacity, clone-of-clone texture and hidden/undo passed.");
    }
}
