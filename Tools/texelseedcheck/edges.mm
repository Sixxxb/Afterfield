#include "ShaderTypes.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cmath>
#include <cstdio>
#include <vector>

// A 15.6 cm desk leg subtends only 2.5 native depth pixels. Its contour crosses a native pixel
// differently from the higher-resolution estimator. Render every depth camera from the same geometry.
int checkLearnedEdges(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLComputePipelineState> pso) {
    constexpr int D = 16, W = 64, P = 128, hashSize = 256;
    enum Scene { Near, Far, Flat, Reversed, Midpoint, NoHistory, Duplicate, Contradiction,
                 LowConfidence, UnmeasuredLeg, Range, Capacity, Absent };
    const char* names[] = {"thin foreground leg", "true background beside leg", "flat surface", "inverted model",
                           "uncertain prediction", "one historical view", "duplicate historical pose", "free-space veto",
                           "weak donor confidence", "unmeasured foreground", "extrapolated depth",
                           "capacity full", "model absent"};
    auto tex = [&](MTLPixelFormat f, int w, const void* data, int row) {
        auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:w mipmapped:NO];
        desc.storageMode = MTLStorageModeShared; desc.usage = MTLTextureUsageShaderRead;
        auto t = [device newTextureWithDescriptor:desc];
        [t replaceRegion:MTLRegionMake2D(0,0,w,w) mipmapLevel:0 withBytes:data bytesPerRow:row];
        return t;
    };
    std::vector<unsigned char> camera(W*W*4, 128);
    auto rgb = tex(MTLPixelFormatRGBA8Unorm, W, camera.data(), 4*W);
    auto luma = tex(MTLPixelFormatR8Unorm, W, camera.data(), W);
    auto chroma = tex(MTLPixelFormatRG8Unorm, W/2, camera.data(), W);
    int failures = 0;
    for (int scene=Near; scene<=Absent; ++scene) @autoreleasepool {
        bool behind = scene == Far;
        auto truth = [&](float nativePixel, float cameraX) {
            // World x at z=1, expressed in native pixel units of the current camera.
            float x = nativePixel + 16.f*cameraX;
            bool leg = behind ? x >= 7.75f && x < 10.25f : x > 5.25f && x < 7.75f;
            return leg && scene != Flat ? 1.f : 2.f;
        };
        std::vector<float> native(D*D), relative(P*P);
        std::vector<uint8_t> confidence(D*D, 2);
        for (int y=0; y<D; y++) for (int x=0; x<D; x++) {
            float z = truth(x,0);
            native[y*D+x] = scene == UnmeasuredLeg ? 2 : z;
            if (scene == LowConfidence && z == 1.f) confidence[y*D+x] = 0;
        }
        for (int y=0; y<P; y++) for (int x=0; x<P; x++) {
            float q = (x+.5f)*D/P-.5f;
            float r = 1/truth(q,0);
            if (scene == Reversed) r = 1.5f-r;
            if (scene == Midpoint && std::abs(q-7.625f)<.16f) r = .73f;
            relative[y*P+x] = 3*r + 10;
        }
        auto depth = tex(MTLPixelFormatR32Float, D, native.data(), 4*D);
        auto conf = tex(MTLPixelFormatR8Uint, D, confidence.data(), D);
        auto learned = tex(MTLPixelFormatR32Float, P, relative.data(), 4*P);
        DensifyParams dp = {};
        dp.trainSize={W,W}; dp.depthSize={D,D}; dp.trainIntrinsics={64,64,31.5,31.5}; dp.depthIntrinsics={16,16,7.5,7.5};
        dp.camRow0={1,0,0,0}; dp.camRow1={0,1,0,0}; dp.camRow2={0,0,1,0};
        dp.stride=W; dp.minConfidence=1; dp.capacity=scene == Capacity ? 0 : 1; dp.voxelMask=hashSize-1;
        dp.voxelMin=.008f; dp.scaleFactor=.75f; dp.alphaThreshold=.5f; dp.minDepth=.15f; dp.maxDepth=4.5f;
        dp.normalFlatten=.25f; dp.mixedRadius=2;
        VerifyParams vp={}; vp.size={D,D}; vp.numViews=scene == NoHistory ? 1 : (scene == Contradiction ? 3 : 2);
        vp.recoveryViews=(1u<<vp.numViews)-1; vp.minDepth=dp.minDepth; vp.tolAbs=.015f; vp.tolRel=.01f;
        id<MTLTexture> prior[SP_VERIFY_VIEWS];
        for (int j=0; j<SP_VERIFY_VIEWS; j++) {
            float origin = behind ? (j == 0 ? -.13f : -.18f) : (j == 0 ? -.34f/16.f : .66f/16.f);
            if (scene == Duplicate) origin = -.34f/16.f;
            for (int y=0;y<D;y++) for (int x=0;x<D;x++)
                native[y*D+x] = (scene==Contradiction && j==2) ? 3.f : truth(x,origin);
            prior[j]=tex(MTLPixelFormatR32Float,D,native.data(),D*4);
            vp.w2c0[j]={1,0,0,-origin}; vp.w2c1[j]={0,1,0,0}; vp.w2c2[j]={0,0,1,0};
            vp.intrinsics[j]=dp.depthIntrinsics;
        }
        float actual[2]={}, estimated = truth(7.625f,0);
        unsigned int accepted[2]={};
        for (int enabled=0;enabled<2;enabled++) {
            dp.learnedCalibration={enabled && scene!=Absent ? 1.f/3.f : 0, -10.f/3.f, .45f, scene==Range ? .82f : 1.1f};
            size_t lengths[]={W*W*16,W*W*4,64,64,64,SP_COUNT_SLOTS*4,sizeof dp,hashSize*4,sizeof vp,
                              SP_TEX_FLOATS*4,SP_TEX_FLOATS*4,SP_TEX_FLOATS*4};
            id<MTLBuffer> b[12];
            auto cmd=[queue commandBuffer]; auto enc=[cmd computeCommandEncoder]; [enc setComputePipelineState:pso];
            for(int i=0;i<12;i++) {
                b[i]=[device newBufferWithLength:lengths[i] options:MTLResourceStorageModeShared];
                memset(b[i].contents,0,lengths[i]); [enc setBuffer:b[i] offset:0 atIndex:i];
            }
            memcpy(b[6].contents,&dp,sizeof dp); memcpy(b[8].contents,&vp,sizeof vp);
            id<MTLTexture> t[]={depth,conf,rgb,luma,chroma,prior[0],prior[1],prior[2],prior[3],learned};
            for(int i=0;i<10;i++) [enc setTexture:t[i] atIndex:i];
            [enc dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
            [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
            if (cmd.status!=MTLCommandBufferStatusCompleted) { NSLog(@"%@",cmd.error); return 1; }
            auto counts=static_cast<uint32_t*>(b[5].contents);
            accepted[enabled]=counts[SP_COUNT_LEARNED];
            if (counts[SP_COUNT_APPEND] && dp.capacity) actual[enabled]=static_cast<GaussianParams*>(b[2].contents)->posOpacity.z;
        }
        bool expect = scene==Near || scene==Far;
        bool ok = accepted[0]==0 && accepted[1]==unsigned(expect) &&
                  (expect ? actual[0]!=estimated && actual[1]==estimated : actual[0]==actual[1]);
        printf("checked learned %-27s truth %.2f baseline %.2f fused %.2f written %u  %s\n",
               names[scene], estimated, actual[0], actual[1], accepted[1], ok?"ok":"FAIL");
        failures += !ok;
    }
    return failures;
}
