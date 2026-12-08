#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "ShaderTypes.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
using std::min;
using std::max;
#include "SplatMath.h"

int checkGapCoverage(id<MTLDevice>, id<MTLCommandQueue>, id<MTLComputePipelineState>, bool);
int checkLearnedEdges(id<MTLDevice>, id<MTLCommandQueue>, id<MTLComputePipelineState>);
int checkDepthGaps(id<MTLDevice>, id<MTLCommandQueue>, id<MTLComputePipelineState>, bool);

// Dispatch the production densifier for a single seed. The calibrated camera is twice as
// fine as the training grid and four times as fine as LiDAR. Inspect base + all 16 residuals.
int main(int argc, char** argv) { @autoreleasepool {
    if (argc != 3) return 1;
    bool baseline = std::strcmp(argv[2], "baseline") == 0;
    auto device = MTLCreateSystemDefaultDevice();
    if (!device) return 1;
    NSError* error = nil;
    auto lib = [device newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]] error:&error];
    auto pso = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"densify_from_depth"] error:&error];
    if (!pso) { NSLog(@"%@", error); return 1; }
    auto queue = [device newCommandQueue];
    if (std::strcmp(argv[2], "research") == 0) return checkLearnedEdges(device, queue, pso);
    constexpr int train = 64, native = 32, cam = 128, voxels = 1024;
    auto texture = [&](MTLPixelFormat fmt, int n, const void* data, int stride) -> id<MTLTexture> {
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:n height:n mipmapped:NO];
        d.storageMode = MTLStorageModeShared; d.usage = MTLTextureUsageShaderRead;
        auto t = [device newTextureWithDescriptor:d];
        [t replaceRegion:MTLRegionMake2D(0,0,n,n) mipmapLevel:0 withBytes:data bytesPerRow:stride];
        return t;
    };
    auto buf = [&](size_t size) { return [device newBufferWithLength:size options:MTLResourceStorageModeShared]; };
    std::vector<float> neutral(cam*cam*2,.5f), target(train*train*4,.5f);
    auto cbcr = texture(MTLPixelFormatRG32Float,cam,neutral.data(),cam*8);
    auto kf = texture(MTLPixelFormatRGBA32Float,train,target.data(),train*16);
    const char* scenarios[] = {"textured plane","textured slanted plane","foreground patch","background patch",
                               "low-confidence neighbour","zero depth neighbour","fallback seed","out of image","textured foreground edge","painted stripe on plane"};
    int errors = 0;
    for (int mode=0; mode<10; ++mode) {
        DensifyParams d = {};
        d.trainSize = {train,train}; d.depthSize = {native,native};
        d.trainIntrinsics = {64,64,31.5f,31.5f}; d.depthIntrinsics = {32,32,15.5f,15.5f};
        d.camRow0 = {1,0,0,0}; d.camRow1 = {0,1,0,0}; d.camRow2 = {0,0,1,0};
        d.stride = mode == 7 ? 4 : 64; d.capacity = 1; d.voxelMask = voxels-1;
        d.minConfidence = 1; d.minDepth = .15f; d.maxDepth = 4.5f;
        d.voxelMin = mode == 3 ? .12f : .06f; d.scaleFactor = 1; d.normalFlatten = .25f;
        d.alphaThreshold = .5f; d.planarThreshold = .98f;
        d.useFallback = 1; d.textureLow = -1; d.textureHigh = -1;
        std::vector<float> depth(native*native,1), luma(cam*cam);
        std::vector<uint8_t> conf(native*native,2);
        for (int y=0; y<native; ++y) for (int x=0; x<native; ++x) {
            int i = y*native+x;
            if (mode == 1) depth[i] = 1.f/(1-.9f*(x-15.5f)/32);
            if ((mode == 2 || mode == 8) && x>=18) depth[i]=2;
            if (mode == 3 && x<15) depth[i]=1; else if(mode==3) depth[i]=2;
            if ((mode == 4 && x>=18) || mode==6) conf[i]=0;
            if (mode == 5 && x>=18) depth[i]=0;
        }
        float base = .25f, other = .8f;
        for (int y=0; y<cam; ++y) for (int x=0; x<cam; ++x) {
            bool contaminant = mode==3 ? x<60 : mode==7 ? x==0 || y==0 : x>=72;
            float value = contaminant ? other : base;
            if (mode<2) value=.15f+.55f*x/cam+.07f*std::sin(.3f*y);
            if (mode==8 && !contaminant) value = base+.08f*std::sin(.23f*y);
            luma[y*cam+x]=value;
        }
        auto depthTex=texture(MTLPixelFormatR32Float,native,depth.data(),native*4);
        auto confTex=texture(MTLPixelFormatR8Uint,native,conf.data(),native);
        auto photo=texture(MTLPixelFormatR32Float,cam,luma.data(),cam*4);
        id<MTLBuffer> buffers[12]={buf(train*train*16),buf(train*train*4),buf(sizeof(GaussianParams)),
            buf(sizeof(GaussianParams)),buf(sizeof(GaussianParams)),buf(SP_COUNT_SLOTS*4),buf(sizeof(d)),buf(voxels*4),
            buf(sizeof(VerifyParams)),buf(SP_TEX_FLOATS*4),buf(SP_TEX_FLOATS*4),buf(SP_TEX_FLOATS*4)};
        for (auto b:buffers) std::memset(b.contents,0,b.length);
        std::memcpy(buffers[6].contents,&d,sizeof d);
        auto cm=[queue commandBuffer];auto enc=[cm computeCommandEncoder];[enc setComputePipelineState:pso];
        for (int j=0; j<12; ++j) [enc setBuffer:buffers[j] offset:0 atIndex:j];
        id<MTLTexture> tex[]={depthTex,confTex,kf,photo,cbcr};
        for (int j=0; j<5; ++j) [enc setTexture:tex[j] atIndex:j];
        [enc setTexture:depthTex atIndex:9];
        for (int j=0; j<SP_VERIFY_VIEWS; ++j) [enc setTexture:depthTex atIndex:5+j];
        [enc dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        [enc endEncoding];[cm commit];[cm waitUntilCompleted];
        if (cm.status!=MTLCommandBufferStatusCompleted) {NSLog(@"%@",cm.error);return 1;}
        if (((unsigned*)buffers[5].contents)[SP_COUNT_APPEND]!=1) {std::fprintf(stderr,"Missing seed: %s\n",scenarios[mode]);return 1;}
        auto g=*(GaussianParams*)buffers[2].contents;const auto* residual=(float*)buffers[9].contents;
        auto R=sm_quat_to_rot(g.rotation[0],g.rotation[1],g.rotation[2],g.rotation[3]);
        float sigma=std::exp(g.scaleOwner[0]), maxError=0, supportedError=0, sum=0;
        float footprintSum=0, weightSum=0, minimum=1, maximum=0;
        for(int j=0;j<16;++j){
            float u=(float(j%4)/3-.5f)*2*SP_TEX_RADIUS*sigma, v=(float(j/4)/3-.5f)*2*SP_TEX_RADIUS*sigma;
            float z=g.posOpacity[2]+R.m20*u+R.m21*v;
            float x=64*(g.posOpacity[0]+R.m00*u+R.m01*v)/z+31.5f, y=64*(g.posOpacity[1]+R.m10*u+R.m11*v)/z+31.5f;
            float expected=base;
            if(mode<2 || mode==9){
                // Independent bilinear sampling of the original high-resolution plane texture.
                float px=(x+.5f)*2-.5f,py=(y+.5f)*2-.5f;
                int ix=int(std::floor(px)),iy=int(std::floor(py));float ax=px-ix,ay=py-iy;
                expected=(1-ay)*((1-ax)*luma[iy*cam+ix]+ax*luma[iy*cam+ix+1])
                         +ay*((1-ax)*luma[(iy+1)*cam+ix]+ax*luma[(iy+1)*cam+ix+1]);
            }
            if(mode==8){
                // Known colour of the foreground even behind the occluder. The unseen
                // texture cannot be recovered from this view, so allow a neutral fill there.
                float py=(y+.5f)*2-.5f;int iy=int(std::floor(py));float ay=py-iy;
                expected=base+.08f*((1-ay)*std::sin(.23f*iy)+ay*std::sin(.23f*(iy+1)));
            }
            if (mode == 0 || mode == 9) {
                float weight = std::exp(-0.5f * (u*u + v*v) / (sigma*sigma));
                footprintSum += weight * expected;
                weightSum += weight;
                minimum = std::min(minimum, expected);
                maximum = std::max(maximum, expected);
            }
            for(int c=0;c<3;++c){
                float err=std::fabs(g.color[c]+residual[j*3+c]-expected);
                if(!std::isfinite(err))return 1;
                sum+=err;maxError=std::max(maxError,err);
                if(mode==8 && x<33.f) supportedError=std::max(supportedError,err);
            }
        }
        std::printf("%s  %-26s mean |error| %.6f  max %.6f  base %.4f\n",argv[2],scenarios[mode],sum/48,maxError,g.color[0]);
        if (!baseline && weightSum > 0) {
            const float baseExpected = std::clamp(footprintSum / weightSum, maximum - .75f, minimum + .75f);
            if (std::fabs(g.color[0] - baseExpected) > .0015f) ++errors;
        }
        if (mode==8) {
            if (!baseline && (maxError>.10f || supportedError>.0015f || sum/48>.04f)) ++errors;
        } else if ((!baseline || mode<2 || mode==9) && maxError>.0015f) ++errors;
    }
    errors += checkGapCoverage(device, queue, pso, baseline);
    errors += checkDepthGaps(device, queue, pso, baseline);
    return errors ? 1 : 0;
}}
