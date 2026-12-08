#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "ShaderTypes.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <vector>

// A large surfel at z=0.18 m, tilted 90.0573 degrees and crossing the camera plane.
// Replay its production preprocessing record to isolate fragment precision at a grazing ray.
static bool checkGrazingTexture(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLLibrary> lib) {
    DisplaySplat surfel = {};
    surfel.bbox = {-6.394761562f, 1.906918406f, 6.406801701f, 15.16183281f};
    surfel.h0 = {-47.9999733f, 0, 57.60000229f, 0.1800000072f};
    surfel.h1 = {-35.92498398f, 53.90000153f, 43.20000076f, 11.07152367f};
    surfel.h2 = {-0.1499999315f, 0, 0.1800000072f, 0.9945137501f};
    surfel.color = {0.5f, 0.5f, 0.5f, 0};
    std::array<float, SP_TEX_FLOATS> material{};
    for (int y=0; y<4; y++) for (int x=0; x<4; x++) {
        bool cyan = x==0 || y==2 || (x==3 && y==0);
        auto base = 3*(4*y+x);
        material[base] = cyan ? -0.5f : 0.5f;
        material[base+1] = material[base+2] = -material[base];
    }
    auto desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = [lib newFunctionWithName:@"splat_vertex"];
    desc.fragmentFunction = [lib newFunctionWithName:@"splat_fragment"];
    desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
    NSError *error = nil;
    auto pso = [device newRenderPipelineStateWithDescriptor:desc error:&error];
    if (!pso) { NSLog(@"%@", error); return false; }
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:640 height:480 mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageRenderTarget;
    auto texture = [device newTextureWithDescriptor:td];
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    auto color = pass.colorAttachments[0];
    color.texture = texture;
    color.loadAction = MTLLoadActionClear;
    color.storeAction = MTLStoreActionStore;
    color.clearColor = MTLClearColorMake(0,0,0,0);
    auto command = [queue commandBuffer];
    auto draw = [command renderCommandEncoderWithDescriptor:pass];
    uint32_t index = 0;
    simd_float2 size = {640,480};
    DisplayFragParams fp{}; fp.nearZ=0.05f; fp.useTex=1;
    [draw setRenderPipelineState:pso];
    [draw setVertexBytes:&surfel length:sizeof(surfel) atIndex:0];
    [draw setVertexBytes:&index length:sizeof(index) atIndex:1];
    [draw setVertexBytes:&size length:sizeof(size) atIndex:2];
    [draw setFragmentBytes:&fp length:sizeof(fp) atIndex:0];
    [draw setFragmentBytes:material.data() length:sizeof(material) atIndex:1];
    [draw drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
    [draw endEncoding]; [command commit]; [command waitUntilCompleted];
    if (command.error) { NSLog(@"%@", command.error); return false; }
    // Double-precision ray/plane intersection, bilinear texels, premultiplied RGB and alpha.
    struct Pixel { int y; simd_float4 rgba; };
    const Pixel probes[] = {{8,{.73666f,0,0,.73666f}}, {144,{.72473f,.21996f,.21996f,.94470f}},
                            {400,{.04719f,.81502f,.81502f,.86221f}}};
    float worst = 0;
    for (const Pixel &probe : probes) {
        __fp16 rgba[4];
        [texture getBytes:rgba bytesPerRow:sizeof(rgba) fromRegion:MTLRegionMake2D(320,probe.y,1,1) mipmapLevel:0];
        for (int channel=0; channel<4; channel++)
            worst = std::max(worst, std::fabs(float(rgba[channel]) - probe.rgba[channel]));
    }
    printf("Grazing high-contrast texels vs ray/plane reference: max channel error %.6f\n", worst);
    return worst < 0.004f;
}

int main(int argc, const char** argv) { @autoreleasepool {
    if (argc!=2) return 2;
    auto device=MTLCreateSystemDefaultDevice(); auto queue=[device newCommandQueue];
    NSError* error=nil;
    auto lib=[device newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]] error:&error];
    auto projection=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"live_ewa_preprocess"] error:&error];
    auto indirect=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"make_draw_args"] error:&error];
    auto desc=[MTLRenderPipelineDescriptor new];
    desc.vertexFunction=[lib newFunctionWithName:@"live_ewa_vertex"]; desc.fragmentFunction=[lib newFunctionWithName:@"live_ewa_fragment"];
    auto attachment=desc.colorAttachments[0]; attachment.pixelFormat=MTLPixelFormatRGBA32Float; attachment.blendingEnabled=YES;
    attachment.sourceRGBBlendFactor=MTLBlendFactorOne; attachment.sourceAlphaBlendFactor=MTLBlendFactorOne;
    attachment.destinationRGBBlendFactor=MTLBlendFactorOneMinusSourceAlpha; attachment.destinationAlphaBlendFactor=MTLBlendFactorOneMinusSourceAlpha;
    auto pso=[device newRenderPipelineStateWithDescriptor:desc error:&error]; if(!pso||!projection||!indirect){NSLog(@"%@",error);return 2;}
    constexpr int W=96,H=80,N=3;
    auto texDesc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:W height:H mipmapped:NO];
    texDesc.usage=MTLTextureUsageRenderTarget; texDesc.storageMode=MTLStorageModeShared;
    auto target=[device newTextureWithDescriptor:texDesc];
    auto buffer=[&](size_t bytes){return [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];};
    auto gs=buffer(N*sizeof(GaussianParams)), splats=buffer(N*sizeof(DisplaySplat)), keys=buffer(N*4),order=buffer(N*4),cnt=buffer(4),args=buffer(16);
    auto g=static_cast<GaussianParams*>(gs.contents);
    for(int i=0;i<N;i++){
        g[i].posOpacity={0,0,2,std::log(.8f/.2f)};g[i].scaleOwner={std::log(.13f),std::log(.03f),std::log(.015f),0};
        g[i].rotation={std::cos(.35f),0,0,std::sin(.35f)}; g[i].color={.4f,.2f,.65f,0};
    }
    g[1].posOpacity.z=1;g[1].posOpacity.w=8;g[1].color={.2f,.1f,.1f,0};g[2].posOpacity.z=-1;
    DisplayCamera cam={};cam.row0={1,0,0,0};cam.row1={0,1,0,0};cam.row2={0,0,1,0};
    cam.targetSize={W,H};cam.intrinsics={100,100,47.5,39.5};cam.nearZ=.05;cam.farZ=10;cam.limX=1;cam.limY=1;
    int failures=0;
    auto render=[&](int n,bool zOut,float formation,simd_float4 echo) {
        cam.numGaussians=n; memset(cnt.contents,0,4);
        auto cb=[queue commandBuffer];auto c=[cb computeCommandEncoder];[c setComputePipelineState:projection];
        [c setBuffer:gs offset:0 atIndex:0];[c setBytes:&cam length:sizeof(cam) atIndex:1];[c setBuffer:splats offset:0 atIndex:2];
        [c setBuffer:keys offset:0 atIndex:3];[c setBuffer:order offset:0 atIndex:4];[c setBuffer:cnt offset:0 atIndex:5];
        simd_float2 effect={-1,15};uint32_t start=0,batches=formation>0?1:0;
        [c setBytes:&effect length:sizeof(effect) atIndex:6];[c setBytes:&start length:4 atIndex:7];[c setBytes:&formation length:4 atIndex:8];
        [c setBytes:&batches length:4 atIndex:9];[c setBytes:&echo length:sizeof(echo) atIndex:10];
        [c setBuffer:cnt offset:0 atIndex:15];[c setBuffer:cnt offset:0 atIndex:16]; // v8.1 index-mode inputs
        [c dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [c setComputePipelineState:indirect];[c setBuffer:cnt offset:0 atIndex:0];[c setBuffer:args offset:0 atIndex:1];
        [c dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];[c endEncoding];
        [cb commit];[cb waitUntilCompleted];if(cb.error){NSLog(@"%@",cb.error);exit(2);}
        auto count=*static_cast<uint32_t*>(cnt.contents);auto dk=static_cast<uint32_t*>(keys.contents);auto ids=static_cast<uint32_t*>(order.contents);
        std::sort(ids,ids+count,[&](auto a,auto b){return dk[a]<dk[b];});
        failures+=count!=std::min(n,2) || static_cast<uint32_t*>(args.contents)[1]!=count;
        auto draw=[queue commandBuffer];auto pass=[MTLRenderPassDescriptor renderPassDescriptor];auto a=pass.colorAttachments[0];
        a.texture=target;a.loadAction=MTLLoadActionClear;a.storeAction=MTLStoreActionStore;a.clearColor=MTLClearColorMake(0,0,0,0);
        auto r=[draw renderCommandEncoderWithDescriptor:pass];[r setRenderPipelineState:pso];
        [r setVertexBuffer:splats offset:0 atIndex:0];[r setVertexBuffer:order offset:0 atIndex:1];
        DisplayFragParams fp={};fp.outputDepth=zOut;[r setFragmentBytes:&fp length:sizeof(fp) atIndex:0];
        [r drawPrimitives:MTLPrimitiveTypeTriangleStrip indirectBuffer:args indirectBufferOffset:0];[r endEncoding];
        [draw commit];[draw waitUntilCompleted];if(draw.error){NSLog(@"%@",draw.error);exit(2);}
        std::vector<simd_float4> pixels(W*H);[target getBytes:pixels.data() bytesPerRow:W*16 fromRegion:MTLRegionMake2D(0,0,W,H) mipmapLevel:0];return pixels;
    };
    const simd_float4 off={0,0,0,-1},echo={0,0,2,0};
    auto base=render(1,false,0,off);auto depth=render(1,true,0,off);auto birth=render(1,false,1,off);
    auto visibleEcho=render(1,false,0,echo); auto old=render(3,false,0,off); auto occluded=render(3,false,0,echo);
    const int center=40*W+48; float maxAlphaError=0,maxDepthError=0;
    for(int y=0;y<H;y++) for(int x=0;x<W;x++) {
        float dx=x-47.5f,dy=y-39.5f, u=std::cos(.7f)*dx+std::sin(.7f)*dy,v=-std::sin(.7f)*dx+std::cos(.7f)*dy;
        // v4 applies a 0.3 pixel^2 low-pass variance to the rotated world covariance.
        float expected=.8f*std::exp(-.5f*(u*u/(6.5f*6.5f+.3f)+v*v/(1.5f*1.5f+.3f)));
        if(expected<1.f/255)expected=0;
        auto i=y*W+x;
        maxAlphaError=std::max(maxAlphaError,std::fabs(expected-base[i].w));
        maxDepthError=std::max(maxDepthError,std::fabs(depth[i].x-2*expected));
        failures+=std::fabs(base[i].x-.4f*base[i].w)>.001f || std::fabs(birth[i].w-base[i].w)>.0001f;
    }
    failures+=maxAlphaError>.004f || maxDepthError>.008f || birth[center].y<=base[center].y ||
              visibleEcho[center].y<=base[center].y+.2f || std::fabs(occluded[center].y-old[center].y)>.02f;
    printf("v4 rotated covariance vs rendered alpha max %.6f; premultiplied depth max %.6f; formation, echo occlusion, culling & indirect count: %s\n",
           maxAlphaError,maxDepthError,failures?"FAIL":"PASS");
    return failures || !checkGrazingTexture(device,queue,lib) ? 1 : 0;
}}
