#include "ShaderTypes.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

constexpr unsigned W = 640, H = 480;
struct Stats {
    std::vector<float> opaqueErrors;
    int sampled = 0, big = 0, flips = 0, frames = 0;
    double absReference = 0, absCandidate = 0;
    int referenceWins = 0, candidateWins = 0;
    float max = 0, jitter = 0, alphaMax = 0, repeatedMax = 0;
    double sum = 0, texBenefit = 0, ewaRGB = 0;
    float maxFullRGBA = 0;
    void print(const char *variant, const char *name) {
        std::sort(opaqueErrors.begin(), opaqueErrors.end());
        double number = std::max(1, sampled);
        printf("%s,%s,%d,%d,%zu,%.8f,%.8f,%d,%.8f,%d,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%d,%d\n",
               variant, name, frames, sampled, opaqueErrors.size(), max, sum / number, big,
               opaqueErrors.empty() ? 0 : opaqueErrors[opaqueErrors.size() * 99 / 100], flips, alphaMax,
               jitter, repeatedMax, maxFullRGBA, texBenefit / number, ewaRGB / number,
               big ? absReference / big : 0, big ? absCandidate / big : 0, referenceWins, candidateWins);
    }
};
int main(int argc, const char **argv) {
    @autoreleasepool {
        if (argc != 5) {
            fprintf(stderr, "Usage: sweep candidate.metallib v7.metallib result-directory variant\n");
            return 1;
        }
        const std::string directory = argv[3];
        const char *variant = argv[4];
        auto d = MTLCreateSystemDefaultDevice();
        auto q = [d newCommandQueue];
        NSError *err = nil;
        auto load = [&](const char *file) {
            return [d newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:file]]
                                  error:&err];
        };
        auto current = load(argv[1]), ref = load(argv[2]);
        auto pipeline = [&](id<MTLLibrary> lib, bool ewa) {
            auto pd = [MTLRenderPipelineDescriptor new];
            pd.vertexFunction = [lib newFunctionWithName:ewa ? @"live_ewa_vertex" : @"splat_vertex"];
            pd.fragmentFunction = [lib newFunctionWithName:ewa ? @"live_ewa_fragment" : @"splat_fragment"];
            auto a = pd.colorAttachments[0];
            a.pixelFormat = MTLPixelFormatRGBA16Float;
            a.blendingEnabled = YES;
            a.sourceAlphaBlendFactor = MTLBlendFactorOne;
            a.sourceRGBBlendFactor = MTLBlendFactorOne;
            a.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            a.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            return [d newRenderPipelineStateWithDescriptor:pd error:&err];
        };
        struct Pipeline {
            id<MTLRenderPipelineState> draw;
            id<MTLComputePipelineState> prep;
        };
        auto prep = [&](NSString *n) {
            return [d newComputePipelineStateWithFunction:[current newFunctionWithName:n] error:&err];
        };
        Pipeline orig = {pipeline(ref, false), prep(@"display_preprocess")},
                 cand = {pipeline(current, false), prep(@"display_preprocess")},
                 cheap = {pipeline(current, true), prep(@"live_ewa_preprocess")};
        if (!orig.draw || !cand.draw || !cheap.draw || !orig.prep || !cheap.prep) {
            NSLog(@"%@", err);
            return 3;
        }
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                     width:W
                                                                    height:H
                                                                 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        td.storageMode = MTLStorageModeShared;
        auto target = [d newTextureWithDescriptor:td];
        auto b = [&](int bytes) {
            return [d newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        };
        auto gs = b(sizeof(GaussianParams)), ds = b(sizeof(DisplaySplat)), key = b(4), order = b(4),
             cnt = b(4), tex = b(16 * 3 * 4);
        auto *g = (GaussianParams *)gs.contents;
        float *mt = (float *)tex.contents;
        DisplayCamera cam{};
        cam.row0 = {1, 0, 0, 0};
        cam.row1 = {0, 1, 0, 0};
        cam.row2 = {0, 0, 1, 0};
        cam.intrinsics = {500, 490, 319.5, 239.5};
        cam.targetSize = {W, H};
        cam.nearZ = .05;
        cam.farZ = 100;
        cam.numGaussians = 1;
        cam.limX = .832;
        cam.limY = .637;
        using Img = std::vector<simd_float4>;
        auto render = [&](Pipeline p, bool material) -> Img {
            *(uint32_t *)cnt.contents = 0;
            auto cmd = [q commandBuffer];
            auto c = [cmd computeCommandEncoder];
            [c setComputePipelineState:p.prep];
            [c setBuffer:gs offset:0 atIndex:0];
            [c setBytes:&cam length:sizeof(cam) atIndex:1];
            [c setBuffer:ds offset:0 atIndex:2];
            [c setBuffer:key offset:0 atIndex:3];
            [c setBuffer:order offset:0 atIndex:4];
            [c setBuffer:cnt offset:0 atIndex:5];
            simd_float2 effect = {-1, 15};
            uint32_t zero = 0;
            simd_float4 echo = {0, 0, 0, -1};
            [c setBytes:&effect length:8 atIndex:6];
            [c setBytes:&zero length:4 atIndex:7];
            [c setBytes:&zero length:4 atIndex:8];
            [c setBytes:&zero length:4 atIndex:9];
            [c setBytes:&echo length:16 atIndex:10];
            [c setBuffer:cnt offset:0 atIndex:15];   // v8.1 index-mode inputs (unused in direct mode)
            [c setBuffer:cnt offset:0 atIndex:16];
            [c dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [c endEncoding];
            auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
            auto a = pass.colorAttachments[0];
            a.texture = target;
            a.loadAction = MTLLoadActionClear;
            a.storeAction = MTLStoreActionStore;
            a.clearColor = MTLClearColorMake(0, 0, 0, 0);
            auto r = [cmd renderCommandEncoderWithDescriptor:pass];
            [r setRenderPipelineState:p.draw];
            [r setVertexBuffer:ds offset:0 atIndex:0];
            [r setVertexBuffer:order offset:0 atIndex:1];
            simd_float2 size = {W, H};
            [r setVertexBytes:&size length:8 atIndex:2];
            DisplayFragParams fp{};
            fp.useTex = material;
            fp.nearZ = cam.nearZ;
            [r setFragmentBuffer:tex offset:0 atIndex:1];
            [r setFragmentBytes:&fp length:sizeof(fp) atIndex:0];
            [r drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:1];
            [r endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.error) {
                NSLog(@"%@", cmd.error);
                exit(4);
            }
            if (*(uint32_t *)cnt.contents != 1) {
                fprintf(stderr, "unexpected cull\n");
                exit(5);
            }
            std::vector<__fp16> raw(W * H * 4);
            [target getBytes:raw.data()
                 bytesPerRow:W * 8
                  fromRegion:MTLRegionMake2D(0, 0, W, H)
                 mipmapLevel:0];
            Img out(W * H);
            for (int i = 0; i < W * H; i++)
                out[i] = {float(raw[i * 4]), float(raw[i * 4 + 1]), float(raw[i * 4 + 2]),
                          float(raw[i * 4 + 3])};
            return out;
        };
        struct Scene {
            const char *name;
            float offsetX, offsetY, z, su, sv;
            std::vector<float> angles;
        };
        std::vector<Scene> scenes = {
            {"magnified", .0, .0, 1, .19, .14, {0, 27, 48}},
            {"grazing", 0, 0, 1, .20, .14, {84, 88.8, 89.8, 89.95, 89.99, 89.999, 90, 90.001, 90.01}},
            {"near-crossing", .03, .01, .17, .12, .10, {67, 79, 88, 89.99}},
            {"offaxis-grazing",
             .55,
             .21,
             1,
             .11,
             .13,
             {118.4, 118.70, 118.8, 118.81, 118.811, 118.82, 118.85, 119}},
            {"subpixel", -.22, .10, 2, .0018, .0008, {0, 88.90}},
            {"pixel-center",
             .001f,
             .0010204082f,
             1,
             .20,
             .14,
             {89.95, 89.99, 89.999, 89.9999, 89.99999, 90, 90.00001, 90.0001, 90.001, 90.01, 90.05}},
            {"on-plane",
             .001f,
             .0010204082f,
             1,
             .20,
             .14,
             {90.055, 90.057, 90.05725, 90.05728, 90.05729, 90.05730, 90.05731, 90.05732, 90.05735, 90.0574,
              90.058}},
            {"close-grazing",
             .00018,
             .000183674,
             .18,
             .15,
             .11,
             {89.85, 89.95, 90.0, 90.05, 90.055, 90.0568, 90.0572, 90.0573, 90.0574, 90.0578, 90.059}},
            {"large-footprint", .10, .15, .09, .15, .20, {56, 67, 78, 84, 88.5, 89.99}}};
        printf("variant,fixture,poses,sampled_pixel_poses,opaque_pixel_poses,max_rgb_255,mean_rgb_255,above_"
               "2_255,p99_opaque_max_rgb_255,alpha_half_flips,max_alpha_normalized,max_jitter_excess_255,"
               "repeat_max_rgba_normalized,full_max_rgba_normalized,texture_vs_flat_mae_255,ewa_vs_textured_"
               "mae_255,oracle_reference_mean_on_changed_255,oracle_candidate_mean_on_changed_255,oracle_"
               "reference_wins,oracle_candidate_wins\n");
        for (size_t fixture = 0; fixture < scenes.size(); fixture++) {
            auto &scene = scenes[fixture];
            Stats s;
            for (int y = 0; y < 4; y++)
                for (int x = 0; x < 4; x++) {
                    bool cyan = fixture < 5 ? (x + y) % 2 == 0 : (x == 0 || y == 2 || (x == 3 && y == 0));
                    mt[(y * 4 + x) * 3 + 0] = cyan ? -.5f : .5f;
                    mt[(y * 4 + x) * 3 + 1] = cyan ? .5f : -.5f;
                    mt[(y * 4 + x) * 3 + 2] = cyan ? .5f : -.5f;
                }

            for (auto angle : scene.angles) {
                Img previousDiff;
                for (float jitter : {0.f, .125f, .25f, .5f, .75f}) {
                    @autoreleasepool {
                        float a = angle * M_PI / 180.0f;
                        g->posOpacity = {scene.offsetX + jitter * scene.z / cam.intrinsics.x, scene.offsetY,
                                         scene.z, 5.2};
                        g->scaleOwner = {logf(scene.su), logf(scene.sv), logf(.0001f), 0};
                        g->rotation = {cosf(a * .5f), 0, sinf(a * .5f), 0};
                        g->color = {.5, .5, .5, 0};
                        auto t = render(orig, true), v = render(cand, true), f = render(orig, false),
                             cheapImg = render(cheap, true), repeat = render(cand, true);
                        if (std::string(scene.name) == "close-grazing" && angle == 90.0573f &&
                            jitter == 0.0f) {
                            auto save = [&](const std::string &name, const Img &frame) {
                                auto file = fopen((directory + "/" + name + ".rgba32f").c_str(), "wb");
                                if (!file ||
                                    fwrite(frame.data(), sizeof(simd_float4), frame.size(), file) !=
                                        frame.size() ||
                                    fclose(file) != 0)
                                    exit(7);
                            };
                            save(variant, v);
                            save("reference", t);
                        }
                        Img diff(W * H);
                        for (int i = 0; i < W * H; i++) {
                            diff[i] = v[i] - t[i];
                            s.flips += (v[i].w >= .5) != (t[i].w >= .5);
                            auto err = simd_abs(diff[i]);
                            s.maxFullRGBA = std::max(s.maxFullRGBA, simd_reduce_max(err));
                            s.alphaMax = std::max(s.alphaMax, err.w);
                            s.repeatedMax =
                                std::max(s.repeatedMax, simd_reduce_max(simd_abs(repeat[i] - v[i])));
                            if (std::max(v[i].w, t[i].w) < .05)
                                continue;
                            s.sampled++;
                            float max8 = std::max(err.x, std::max(err.y, err.z)) * 255;
                            s.max = std::max(s.max, max8);
                            s.sum += (err.x + err.y + err.z) * 85;
                            s.big += max8 > 2;
                            if (t[i].w >= .6)
                                s.opaqueErrors.push_back(max8);
                            if (max8 > 2) {
                                auto rec = *(DisplaySplat *)ds.contents;
                                auto h0 = rec.h0, h1 = rec.h1, h2 = rec.h2;
                                double x = i % W, y = i / W;
                                double ax = x * h2.x - h0.x, ay = x * h2.y - h0.y, az = x * h2.z - h0.z;
                                double bx = y * h2.x - h1.x, by = y * h2.y - h1.y, bz = y * h2.z - h1.z;
                                double kw = ax * by - ay * bx;
                                double u = 0, vv = 0, z = 0,
                                       rho = 2 * (pow(x - h0.z / (double)h2.z, 2) +
                                                  pow(y - h1.z / (double)h2.z, 2));
                                if (fabs(kw) > 1e-7) {
                                    u = (ay * bz - az * by) / kw;
                                    vv = (az * bx - ax * bz) / kw;
                                    z = h2.x * u + h2.y * vv + h2.z;
                                    if (z > .05 && u * u + vv * vv <= rho)
                                        rho = u * u + vv * vv;
                                    else {
                                        u = 0;
                                        vv = 0;
                                    }
                                }
                                double alpha = std::min(.99, (double)h2.w * exp(-.5 * rho));
                                if (alpha < 1. / 255 || rho > h1.w)
                                    alpha = 0;
                                double tx = std::clamp((u + 1.8) * 3. / 3.6, 0., 3.),
                                       ty = std::clamp((vv + 1.8) * 3. / 3.6, 0., 3.);
                                int sx = std::min(2, (int)tx), sy = std::min(2, (int)ty);
                                double fx = tx - sx, fy = ty - sy, er = 0, ec = 0;
                                for (int c = 0; c < 3; c++) {
                                    auto basis = [&](int xx, int yy) { return mt[3 * (4 * yy + xx) + c]; };
                                    double color = .5 + (1 - fx) * (1 - fy) * basis(sx, sy) +
                                                   fx * (1 - fy) * basis(sx + 1, sy) +
                                                   (1 - fx) * fy * basis(sx, sy + 1) +
                                                   fx * fy * basis(sx + 1, sy + 1);
                                    er += fabs(t[i][c] - color * alpha) * 85;
                                    ec += fabs(v[i][c] - color * alpha) * 85;
                                }
                                s.absReference += er;
                                s.absCandidate += ec;
                                s.referenceWins += er < ec;
                                s.candidateWins += ec < er;
                            }
                            auto texErr = simd_abs(t[i] - f[i]);
                            s.texBenefit += (texErr.x + texErr.y + texErr.z) * 85;
                            auto cheapErr = simd_abs(t[i] - cheapImg[i]);
                            s.ewaRGB += (cheapErr.x + cheapErr.y + cheapErr.z) * 85;
                            if (!previousDiff.empty()) {
                                auto j = simd_abs(diff[i] - previousDiff[i]);
                                s.jitter = std::max(s.jitter, 255 * std::max(j.x, std::max(j.y, j.z)));
                            }
                        }
                        previousDiff = std::move(diff);
                        s.frames++;
                    }
                }
            }
            s.print(variant, scene.name);
            fflush(stdout);
        }
    }
}
