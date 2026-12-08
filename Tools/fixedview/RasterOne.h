#pragma once
#include "ShaderTypes.h"
#import <Metal/Metal.h>
#include <cassert>
#include <vector>

// Draw one isolated surface. With no equal-depth neighbours, the output is deterministic.
static std::vector<uint16_t> raster(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLLibrary> lib,
                                    const DisplaySplat &surface, bool ellipse, bool edit = false,
                                    size_t width = 320, size_t height = 240) {
    auto desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction =
        [lib newFunctionWithName:ellipse ? @"live_ewa_vertex" : (edit ? @"splat_edit_vertex" : @"splat_vertex")];
    desc.fragmentFunction = [lib
        newFunctionWithName:ellipse ? @"live_ewa_fragment" : (edit ? @"splat_edit_fragment" : @"splat_fragment")];
    desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
    NSError *error = nil;
    auto pipeline = [device newRenderPipelineStateWithDescriptor:desc error:&error];
    assert(pipeline);
    auto texDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                      width:width
                                                                     height:height
                                                                  mipmapped:NO];
    texDesc.storageMode = MTLStorageModeShared;
    texDesc.usage = MTLTextureUsageRenderTarget;
    auto target = [device newTextureWithDescriptor:texDesc];
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = target;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
    auto command = [queue commandBuffer];
    auto encoder = [command renderCommandEncoderWithDescriptor:pass];
    [encoder setRenderPipelineState:pipeline];
    uint32_t order = 0;
    DisplayFragParams fp = {0, 1, .05f, 0};
    float residual[48] = {};
    for (size_t i = 0; i < 48; ++i)
        residual[i] = (i % 7) * .015f;
    [encoder setVertexBytes:&surface length:sizeof(surface) atIndex:0];
    [encoder setVertexBytes:&order length:sizeof(order) atIndex:1];
    [encoder setFragmentBytes:&fp length:sizeof(fp) atIndex:0];
    if (!ellipse)
        [encoder setFragmentBytes:residual length:sizeof(residual) atIndex:1];
    [encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];
    assert(command.status == MTLCommandBufferStatusCompleted);
    std::vector<uint16_t> image(width * height * 4);
    [target getBytes:image.data()
         bytesPerRow:width * 8
          fromRegion:MTLRegionMake2D(0, 0, width, height)
         mipmapLevel:0];
    return image;
}
