// ShaderTypes.h — structs shared between Swift (via the bridging header) and Metal.
// Every struct is built only from 16-byte vectors, 8-byte uint2 and 4-byte scalars so the
// C layout seen by Swift matches the MSL layout exactly.
#ifndef SHADER_TYPES_H
#define SHADER_TYPES_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
typedef float4 SPFloat4;
typedef uint2  SPUInt2;
typedef uint   SPUInt;
#else
#include <simd/simd.h>
typedef simd_float4 SPFloat4;
typedef simd_uint2  SPUInt2;
typedef unsigned int SPUInt;
#endif

#define SP_TILE          16
#define SP_TILE_PIXELS   256
#define SP_IGRAD_STRIDE  13      // v7.0 2DGS: dH0(3), dH1(3), dH2(3), dOpacity(1), dRGB(3) per tile instance
#define SP_TEX_RES       4       // v7.0 GStex: 4x4 per-surfel local residual RGB texture
#define SP_TEX_PIXELS    16
#define SP_TEX_FLOATS    48      // 16 texels x 3 RGB floats = 192 bytes (16-byte aligned)
#define SP_TEX_RADIUS    1.8f    // local surfel (u, v) in [-1.8, +1.8] maps to texel [0, 3]
#define SP_LP_INV_VAR    2.0f    // 2DGS screen-space low-pass filter: 1 / sigma_lp^2 (sigma_lp = 1/sqrt(2))
#define SP_GROUPS        256     // fixed number of threadgroups used by scan / radix sort
#define SP_THREADS       256     // threads per threadgroup for scan / radix sort
#define SP_RADIX         256

// Count slots in the shared "counts" buffer (uint array)
#define SP_COUNT_INSTANCES     0  // clamped number of tile instances of the last raster
#define SP_COUNT_INSTANCES_RAW 1  // unclamped number (overflow detection)
#define SP_COUNT_APPEND        2  // append cursor used by densification
#define SP_COUNT_KEEP          3  // survivors after pruning
#define SP_COUNT_CARVED        4  // floaters removed by the last carve_floaters pass
#define SP_COUNT_VERIFY_REJECT 5  // seeds rejected by the multi-view check (free space in a recent frame)
#define SP_COUNT_VERIFY_CHECK  6  // seeds the multi-view check looked at
#define SP_COUNT_DETAIL        7  // v5: detail seeds added by the last detail_seeds pass (capped)
#define SP_COUNT_DETAIL_REJECT 8  // v5.1: detail candidates contradicted by other keyframes' HR photos
#define SP_COUNT_DETAIL_NOVIEW 9  // v5.1: detail candidates no other HR keyframe could check (deferred)
#define SP_COUNT_LEARNED       10 // cross-view-confirmed learned edge seeds actually appended
#define SP_COUNT_LIDAR_VALID   11 // v8.1: LiDAR pixels with enough confidence inside the depth range (ingest)
#define SP_COUNT_SLOTS         12

// Loss statistics: one partial record of SP_LOSS_STRIDE floats per 16x16 tile (summed on CPU)
#define SP_LOSS_L1      0
#define SP_LOSS_SQ      1
#define SP_LOSS_DEPTH   2
#define SP_LOSS_DCOUNT  3
#define SP_LOSS_ALPHA   4
#define SP_LOSS_COVSQ   5   // squared colour error over covered pixels (alpha > 0.5)
#define SP_LOSS_COVCNT  6   // number of covered pixels
#define SP_LOSS_COVDEP  7   // |normalised rendered depth - LiDAR| over covered pixels with LiDAR depth
#define SP_LOSS_COVDCNT 8   // number of such pixels
#define SP_LOSS_GEA0    9   // v5 exposure compensation: dL/d(log gain) r, g, b
#define SP_LOSS_GEB0    12  // dL/d(offset) r, g, b
#define SP_LOSS_COUNT   15
#define SP_LOSS_STRIDE  16

// Multi-level voxel hash used by densification: level L has edge voxelMin * 2^L.
// GaussianParams.scaleOwner.w stores (owner keyframe id << SP_LEVEL_BITS) + level.
#define SP_VOXEL_LEVELS 6
#define SP_LEVEL_BITS   3
#define SP_DETAIL_LEVEL 7      // v5 detail seeds: own voxel edge (DetailParams.voxel), not voxelMin * 2^L

// Gaussian parameters. The Adam first/second moment buffers reuse the same layout.
typedef struct {
    SPFloat4 posOpacity;   // xyz: world position [m] (ARKit world, +y up). w: opacity logit
    SPFloat4 scaleOwner;   // xyz: log scale. w: owner keyframe index (float; not optimised)
    SPFloat4 rotation;     // quaternion (w, x, y, z), not necessarily normalised
    SPFloat4 color;        // rgb in [0,1]. w: unused in params; Adam step count in the 2nd-moment buffer
} GaussianParams;

// Display-only uniforms. Float4 lanes avoid the differing padding of C and Metal float3s.
typedef struct {
    SPFloat4 originStart;      // world position (m), trigger time (s)
    SPFloat4 parameters;       // speed (m/s), amplitude (m), shell thickness (m), decay (1/s)
} SpatialWaveGPU;

typedef struct {
    SPUInt mode;
    SPUInt activeWaveCount;
    float currentTime;
    float padding;
    SPFloat4 vortexCenterRadius;
    SPFloat4 vortexAxisStrength;
    SPFloat4 foldOriginStart;
    SPFloat4 foldForwardCurvature;
    SpatialWaveGPU waves[4];
} SpatialFXUniforms;

// Four-byte metadata for a frozen editing snapshot. Texture indices point into the original
// frozen material buffer even after cloning a clone.
typedef struct {
    unsigned short groupId;
    unsigned short flags;
} SplatEditMeta;
#define SP_EDIT_SELECTED 1u
#define SP_EDIT_HIDDEN 2u
#define SP_EDIT_GROUPS 32

typedef struct {
    SPFloat4 column0, column1, column2, column3; // column-major rigid affine model
    SPFloat4 rotationQuat;                       // wxyz
} GroupTransform;

typedef struct {
    GroupTransform groups[SP_EDIT_GROUPS];
    SPUInt lightingMode, lightKind, hiddenGroups, padding;
    SPFloat4 cameraTime;             // eye world xyz, presentation time
    SPFloat4 ambientTintIntensity;   // RGB, gain
    SPFloat4 lightPositionIntensity; // world xyz, gain
    SPFloat4 lightDirectionOuter;    // light travel direction, outer spot cosine
    SPFloat4 lightColorInner;        // RGB, inner spot cosine
} EditAndLightUniforms;

typedef struct {
    SPFloat4 row0, row1, row2, intrinsics; // world -> captured camera; fx,fy,cx,cy in imageSize pixels
    SPFloat4 seedRadius;                   // tapped world point, brush radius in metres
    SPFloat4 imageToMask0, imageToMask1;   // mask UV = dot(row.xyz, (imageU,imageV,1))
    SPUInt2 imageSize;
    SPUInt count, newGroup;
    float depthTolerance;
    SPUInt useMask, pad0, pad1;
} SplatSelectionParams;

typedef struct __attribute__((aligned(16))) { SPUInt count, capacity, newGroup, selectedCount; } SplatCloneParams;
typedef struct __attribute__((aligned(16))) { SPUInt count, group, setFlags, clearFlags; } SplatFlagParams;

// Per-surfel 2DGS homography & appearance data written by the forward preprocess.
// Homography H maps local surfel coordinates (u, v, 1) to homogeneous pixel coordinates (x', y', z'):
//   x' = dot(h0.xyz, (u, v, 1)),  y' = dot(h1.xyz, (u, v, 1)),  z' = dot(h2.xyz, (u, v, 1)).
typedef struct {
    SPFloat4 h0;           // H00, H01, H02, zFront (front-most z for tile occlusion culling)
    SPFloat4 h1;           // H10, H11, H12, k2 (opacity cut-off 2*log(255*opacity))
    SPFloat4 h2;           // H20, H21, H22 (center z), opacity
    SPFloat4 color;        // base rgb, unused
} ProjectedSplat;

// Camera used by the differentiable (training) rasterizer. OpenCV convention.
typedef struct {
    SPFloat4 row0;         // world->camera rotation row 0 (xyz), w: translation x
    SPFloat4 row1;
    SPFloat4 row2;
    SPFloat4 intrinsics;   // fx, fy, cx, cy [px], pixel centres at integer coordinates
    SPUInt2  imageSize;    // W, H
    SPUInt2  tileGrid;     // tilesX, tilesY
    SPUInt   numGaussians;
    SPUInt   depthBits;    // low bits of the sort key used for quantised depth
    SPUInt   maxInstances;
    SPUInt   cullTiles;    // 1: drop (Gaussian, tile) pairs that lie behind the tile's LiDAR surface
    float    nearZ;
    float    farZ;
    float    limX;         // 1.3 * tan(half fov x)  (EWA Jacobian clamp, as in 3DGS)
    float    limY;
    SPUInt   maxTileInstances; // safety cap: blend at most this many (front-most) instances per tile
    float    distWeight;       // v7.0: 2DGS ray-plane depth distortion weight (= lambda_dist * invNumPixels; 0 = off)
    SPUInt   useDistMask;      // v7.0: 1 -> apply tileActive mask to depth distortion in render_backward
    SPUInt   useTex;           // v7.0: 1 -> enable per-surfel 4x4 local residual texture (GStex)
    SPFloat4 background;   // rgb the training render is composited over in the loss (w unused)
    // v9 Phase 2 (converged-Gaussian skip): a Gaussian whose Adam moments look like noise is frozen
    // (adamM.scaleOwner.w = 1). render_backward still blends it but writes no gradient for it, backward_adam skips it.
    // Each iteration a frozen Gaussian is woken (trained normally) when hash(index, freezeIter) & freezeWakeMask == 0.
    SPUInt   useFreeze;
    SPUInt   freezeWakeMask;   // 7 -> woken ~1 iteration in 8
    SPUInt   freezeIter;
    SPUInt   rowSkip;          // v9 Phase 2b: 1 -> skip SIMD-groups outside a surfel's pixel row range (ProjectedSplat.color.w)
    SPUInt   useSH;            // v9 experiment: 1 -> add degree-1 view-dependent colour (SP_SH_FLOATS per Gaussian)
    SPUInt   shPad0;
    SPUInt   shPad1;
    SPUInt   shPad2;
} RasterCamera;


typedef struct {
    SPUInt2 imageSize;
    float   colorWeight;
    float   depthWeight;
    float   invNumPixels;
    SPUInt  tilesX;
    float   noDepthColorWeight;  // colour-loss weight where LiDAR has no depth and the map is empty
    SPUInt  useMask;             // 1: tiles with tileActive == 0 get no gradient and no statistics
    SPFloat4 background;         // loss compares render + T * background with the image (random per
                                 // iteration: transparency can no longer fake dark colours)
    // v5 exposure compensation: the photo is compared with expGain * render + expOffset (+ T * background);
    // gain = exp(a) per channel of the keyframe, a / offset optimised on the CPU from SP_LOSS_GEA0 / GEB0
    SPFloat4 expGain;
    SPFloat4 expOffset;
    // v5 high-resolution crops: this raster is the window at cropOrigin of the keyframe's HR image
    // (targetColor = HR luma, targetChroma = HR chroma at half resolution); the LiDAR depth texture stays at
    // training resolution and is read at (pixel + cropOrigin) * depthScale
    SPUInt2  cropOrigin;
    float    depthScale;
    SPUInt   useCrop;
    SPUInt   useExposure;
    float    colorScale;           // v5 blur gate: per-keyframe colour weight (1 = normal)
    SPUInt   normDepth;            // v7.0: 1 -> coverage-weighted normalised depth loss |D - (1 - T) * D*|
    SPUInt   pad1;
} LossParams;

#define SP_DETAIL_VIEWS 3
// v5 detail seeds (after an HR crop iteration): small Gaussians on the rendered surface where the HR photo
// error stays high on texture. One candidate per block x block crop pixels (largest error); the rendered
// depth must agree with the keyframe's LiDAR (if any) within depthTol + 2 %.
typedef struct {
    SPFloat4 camRow0;          // camera(OpenCV)->world rows of the keyframe (xyz rotation, w translation)
    SPFloat4 camRow1;
    SPFloat4 camRow2;
    SPFloat4 cropIntrinsics;   // fx, fy, cx, cy of the crop raster (HR intrinsics shifted by cropOrigin)
    SPFloat4 expGain;          // the keyframe's exposure (seed colour = (photo - offset) / gain)
    SPFloat4 expOffset;
    SPUInt2  imageSize;        // crop raster size (= training resolution)
    SPUInt2  cropOrigin;
    float    depthScale;       // crop pixel + origin -> training-resolution depth texel
    float    errThreshold;     // mean |photo - render| a seed pixel needs
    float    texThreshold;     // HR photo gradient a seed pixel needs
    float    depthTol;         // m
    float    voxel;            // detail voxel edge [m]
    float    scale;            // sigma = scale * HR pixel footprint
    float    normalFlatten;
    float    opacityLogit;
    SPUInt   block;            // candidate block edge (pixels)
    SPUInt   maxSeeds;         // per pass
    SPUInt   capacity;
    SPUInt   ownerIndex;
    SPUInt   voxelMask;
    float    minDepth;
    SPUInt   pad0;
    SPUInt   pad1;
    // v5.1 multi-view check against "floating grain": the candidate's surface point is projected into up to
    // SP_DETAIL_VIEWS other keyframes with an HR copy; a view supports it when the photo colour lies within
    // [min - tol, max + tol] of that view's 3x3 HR neighbourhood (robust to ~1 px misalignment), contradicts it
    // otherwise; views where the point is outside, occluded or without LiDAR (3 cm + 3 %) say nothing.
    // Added only with >= verifyNeed supporting views and no more contradicting than supporting ones.
    SPFloat4 vRow0[SP_DETAIL_VIEWS];      // world -> camera (OpenCV) rows of the other views
    SPFloat4 vRow1[SP_DETAIL_VIEWS];
    SPFloat4 vRow2[SP_DETAIL_VIEWS];
    SPFloat4 vIntrinsics[SP_DETAIL_VIEWS];// fx, fy, cx, cy at their HR resolution
    SPUInt   numViews;                    // 0 = check off
    SPUInt   verifyNeed;
    float    verifyTol;
    float    viewDepthScale;              // HR pixel -> training-resolution depth texel of the other views
} DetailParams;

// Per-tile occlusion bound for culling (see tile_depth_max)
typedef struct {
    SPUInt2 imageSize;
    SPUInt  tilesX;
    float   minValidFraction;  // cull only tiles where at least this share of pixels has LiDAR depth
    float   relMargin;         // bound = maxDepth * (1 + relMargin) + absMargin
    float   absMargin;
    SPUInt  useCull;           // 0: no occlusion bound (1e30)
    SPUInt  useMask;           // 1: tiles with tileActive == 0 get bound -1 (every instance dropped)
} TileDepthParams;

typedef struct {
    float lrPos;
    float lrScale;
    float lrRot;
    float lrOpacity;
    float lrColor;
    float beta1;
    float beta2;
    float eps;
    float minLogScale;
    float maxLogScale;
    float posePartials;    // v5: > 0 -> write per-threadgroup camera-pose gradients (keyframe pose refinement)
    float detailFlatten;   // v5.1: > 0 -> detail Gaussians (level SP_DETAIL_LEVEL) stay on their surface
    float lrTex;           // v7.0: Adam learning rate for per-surfel 4x4 residual texture (0 = off)
    float texDecay;        // v7.0: gentle L2 decay on residual texture
    float texClamp;        // v7.0: max |residual| per texel channel (e.g. 0.75)
    float maxLogAniso;     // v8.2: > 0 -> |log su - log sv| <= this (surfels cannot grow into needles)
    float freezeSteps;     // v9: > 0 -> a Gaussian with at least this many Adam steps can be frozen ...
    float freezeSNR;       // ... when max |m_hat| / sqrt(v_hat) over position, opacity and colour is below this
    float poseOnly;        // v9 track-before-map: > 0 -> pose partials only, no parameter / moment update
    float poseMinStep;     // v9: only Gaussians with at least this many Adam steps feed the pose partials
    float lrSH;            // v9 experiment: Adam learning rate of the degree-1 colour coefficients (camera.useSH)
    float shPad;
} AdamParams;
#define SP_POSE_STRIDE 8   // floats per threadgroup record: dL/dw (3), dL/dv (3), count, unused

typedef struct {
    SPUInt2 outSize;       // training resolution
    SPUInt2 depthSize;     // LiDAR depth-map resolution (256x192 on current iPhones)
    SPUInt  minConfidence; // ARConfidenceLevel: 0 low, 1 medium, 2 high
    float   minDepth;
    float   maxDepth;
    SPUInt  pad0;
} IngestParams;

typedef struct {
    SPFloat4 camRow0;          // camera(OpenCV)->world rotation row 0 (xyz), w: translation x
    SPFloat4 camRow1;
    SPFloat4 camRow2;
    SPFloat4 depthIntrinsics;  // fx, fy, cx, cy at LiDAR depth-map resolution
    SPFloat4 trainIntrinsics;  // fx, fy, cx, cy at training resolution
    SPUInt2  depthSize;
    SPUInt2  trainSize;
    SPUInt   stride;           // seed every `stride` training pixels
    SPUInt   minConfidence;
    SPUInt   capacity;
    SPUInt   ownerIndex;       // keyframe id (stored as id << SP_LEVEL_BITS | level)
    float    minDepth;
    float    maxDepth;
    float    alphaThreshold;   // add where rendered alpha < threshold (unobserved)
    float    depthErrRel;      // ... or where the map surface lies behind the LiDAR surface
    float    depthErrAbs;
    float    scaleFactor;      // sigma_tangent = scaleFactor * voxel size
    float    normalFlatten;    // sigma_normal / sigma_tangent for surface-aligned init
    float    initOpacityLogit;
    float    voxelMin;         // level-0 voxel edge [m]
    SPUInt   voxelMask;        // hash table size - 1 (power of two)
    float    colorErrThreshold;// also add where |render - image| (mean abs, 0..1) exceeds this
    float    planarThreshold;  // normal-consistency threshold for "planar" (RTG-style large disks)
    float    textureLow;       // colour gradient below this: flat -> coarser voxels
    float    textureHigh;      // colour gradient above this: textured -> finest voxel the footprint allows
    float    footprintFactor;  // natural voxel edge = footprintFactor * training-pixel footprint
    float    farFillDepth;     // > 0: unobserved pixels without any LiDAR depth get a camera-facing disk this far
    SPUInt   useFallback;      // 1: unobserved pixels may use LiDAR samples down to fallbackConfidence
    SPUInt   fallbackConfidence;
    SPUInt   useInfront;       // 1: also seed where the LiDAR surface lies behind the map surface (a floater /
                               //    ghost in front of it), so carving it later exposes a surface, not a hole
    float    fallbackEdge;     // > 0: low-confidence seeds need a 3x3 LiDAR spread <= fallbackEdge * depth
    SPUInt   mixedRadius;      // v5 flying-pixel filter: > 0 -> skip LiDAR samples that lie between the two sides
                               //    of a depth jump in their (2r+1)^2 neighbourhood (mixed pixels at edges)
    SPUInt   pad0;             // v8.4: flatPlanarCoarsen -- extra voxel levels for flat planar seeds (0..2; was 2)
    SPUInt   pad1;             // v8.3: seedFaceCamera -- 1: seeds without a LiDAR normal face the camera (0: identity)
    SPUInt   pad2;             // v8.4.3: colorSeedDepthTolMM -- colour seeds need |map depth - LiDAR| <= this (0: off)
    SPFloat4 learnedCalibration; // slope, intercept, min/max checked inverse metres; zero slope disables
} DensifyParams;

// Multi-view seed check (v4.0): a new seed is projected into the LiDAR frames of the last SP_VERIFY_VIEWS
// keyframes (filtered depth, 0 = invalid). A view "contradicts" it when the seed lies in front of every
// depth in the 3x3 neighbourhood by more than tolAbs + tolRel * z (that view saw through it: free space),
// and "supports" it when it lies within that band; a seed with more contradicting than supporting views
// is not created. Views that saw something in front of the seed (occluded there) say nothing.
#define SP_VERIFY_VIEWS 4
typedef struct {
    SPFloat4 w2c0[SP_VERIFY_VIEWS];   // world -> camera (OpenCV) rows, xyz rotation, w translation
    SPFloat4 w2c1[SP_VERIFY_VIEWS];
    SPFloat4 w2c2[SP_VERIFY_VIEWS];
    SPFloat4 intrinsics[SP_VERIFY_VIEWS];  // fx, fy, cx, cy at LiDAR resolution
    SPUInt2  size;                    // LiDAR resolution of the stored frames
    SPUInt   numViews;                // 0 = check off
    SPUInt   checkFallback;           // 1: low-confidence fallback seeds are checked too
    float    tolAbs;                  // m
    float    tolRel;                  // x depth
    float    minDepth;
    SPUInt   recoveryViews;            // bit per stored view recorded with at least the required confidence
} VerifyParams;

// LiDAR frame -> filtered depth (0 where the confidence is below minConfidence or out of range)
typedef struct {
    SPUInt2  size;
    SPUInt   minConfidence;
    float    minDepth;
    float    maxDepth;
    SPUInt   pad0;
    SPUInt   pad1;
    SPUInt   pad2;
} LidarFilterParams;

// Floater carving: a Gaussian whose centre lies clearly in front of the LiDAR surface (free space) in
// several keyframes, and on it in few, is removed (opacity -> 0, then pruned).
#define SP_CARVE_VIEWS 16
typedef struct {
    SPFloat4 w2c0[SP_CARVE_VIEWS];   // world -> camera (OpenCV) rows, xyz rotation, w translation
    SPFloat4 w2c1[SP_CARVE_VIEWS];
    SPFloat4 w2c2[SP_CARVE_VIEWS];
    SPFloat4 intrinsics[SP_CARVE_VIEWS];  // fx, fy, cx, cy at training resolution
    SPUInt2  size;                   // training resolution
    SPUInt   numViews;
    SPUInt   numGaussians;
    float    marginAbs;              // free space = in front of min(3x3 LiDAR) by max(abs, rel * depth) + 2 sigma
    float    marginRel;
    SPUInt   minViolations;          // free-space observations needed ...
    float    supportRatio;           // ... and more than supportRatio x on-surface observations
    SPUInt   ownerFilter;            // v9.3: 1 = only Gaussians whose owner keyframe id is in [ownerMin, ownerMax]
    SPUInt   ownerMin;               //       (drifted layer after a loop closure)
    SPUInt   ownerMax;
    float    behindBand;             // v9.3 (> 0, owner filter only): also a violation when the centre lies behind the
                                     // surface by more than the margin but less than this (a displaced copy)
} CarveParams;

typedef struct {
    SPUInt numGaussians;
    float  minOpacity;
    float  maxScale;
    SPUInt pad0;
} PruneParams;

typedef struct {
    SPFloat4 row0;         // rigid correction, rotation row 0 (xyz), w: translation x
    SPFloat4 row1;
    SPFloat4 row2;
    SPFloat4 quat;         // same rotation as quaternion (w, x, y, z)
    SPUInt   active;
    SPUInt   pad0;
    SPUInt   pad1;
    SPUInt   pad2;
} KFCorrection;

// Display path (v7.0 hardware-rasterised 2DGS surfels with 4x4 local residual texture)
typedef struct {
    SPFloat4 bbox;         // screen AABB center ndc.x, ndc.y, half-extent ndc.w, ndc.h
    SPFloat4 h0;           // H00, H01, H02, center depth
    SPFloat4 h1;           // H10, H11, H12, k2 cut-off
    SPFloat4 h2;           // H20, H21, H22, opacity
    SPFloat4 color;        // base rgb, w unused
    SPUInt   surfelIndex;  // index into texParams buffer
    SPUInt   pad0;
    SPUInt   pad1;
    SPUInt   pad2;
} DisplaySplat;

typedef struct {
    SPFloat4 row0;         // world->camera (OpenCV)
    SPFloat4 row1;
    SPFloat4 row2;
    SPFloat4 intrinsics;   // fx, fy, cx, cy at render-target resolution
    SPUInt2  targetSize;
    SPUInt   numGaussians;
    SPUInt   outputDepth;  // 0: colour, 1: premultiplied ray-plane depth
    float    nearZ;
    float    farZ;
    float    limX;
    float    limY;
    SPUInt   useTex;       // 1: sample 4x4 per-surfel texture in splat_fragment
    SPUInt   indexMode;    // v8.1 SP_DISPLAY_INDEX_*: how a preprocess thread finds its Gaussian
    float    grazingCos;   // v8.2: > 0 -> surfels seen within acos(this) of edge-on fade out (no needle spikes)
    SPUInt   pad2;
} DisplayCamera;

// v8.1 display index modes (DisplayCamera.indexMode)
//   DIRECT : thread i -> Gaussian i (one thread per Gaussian, as before)
//   CHUNKED: one SP_DISPLAY_CHUNK-wide threadgroup per chunk that survived frustum culling
//   REORDER: thread j re-projects the Gaussian already in splats[j] (the last sorted frame's slot j)
//            in place, so the previous back-to-front order is drawn again without culling or sorting
#define SP_DISPLAY_INDEX_DIRECT  0u
#define SP_DISPLAY_INDEX_CHUNKED 1u
#define SP_DISPLAY_INDEX_REORDER 2u
#define SP_DISPLAY_CHUNK        256     // contiguous Gaussians per cull chunk (= preprocess threadgroup width)
#define SP_DISPLAY_CHUNK_SHIFT  8

// v8.1 chunk frustum culling: world-space planes n.xyz . X + n.w >= 0 inside (near, far, left, right, top, bottom)
typedef struct {
    SPFloat4 plane0;
    SPFloat4 plane1;
    SPFloat4 plane2;
    SPFloat4 plane3;
    SPFloat4 plane4;
    SPFloat4 plane5;
    SPUInt   numChunks;
    SPUInt   pad0;
    SPUInt   pad1;
    SPUInt   pad2;
} DisplayChunkCull;

// v8.1 chunk bounds pass: chunks [firstChunk, firstChunk + dispatched groups) of the first numGaussians
typedef struct {
    SPUInt   numGaussians;
    SPUInt   firstChunk;
    float    padding;      // metres added on every side (absorbs Adam drift between refreshes)
    SPUInt   pad0;
} DisplayChunkBoundsParams;

typedef struct {
    SPUInt outputDepth;
    SPUInt useTex;
    float  nearZ;
    SPUInt pad0;
} DisplayFragParams;

typedef struct {
    SPFloat4 viewToImage0; // imageUV.x = a*x + c*y + tx  -> (a, c, tx, 0)
    SPFloat4 viewToImage1; // imageUV.y = b*x + d*y + ty  -> (b, d, ty, 0)
    SPFloat4 cropRect;     // AR splat target: x0, y0, w, h in normalised image coordinates
    SPFloat4 params;       // blend factor, depth min, depth max, training image aspect (W/H, landscape)
    SPFloat4 viewport;     // width, height, 1/width, 1/height  [drawable pixels]
    SPUInt   mode;         // see CompositeMode in Swift
    SPUInt   hasSplats;
    SPUInt   pad0;
    SPUInt   pad1;
    SPFloat4 portal;       // v8.5 reality <-> Gaussian portal: centre uv x, y; radius (circle) or line y (scan line)
                           // in drawable pixels; style (0 off, 1 circle, 2 scan line)
} CompositeUniforms;

// ---------------------------------------------------------------- TSDF fusion (v4.0, TSDF.metal)
// Voxel hashing: 8^3-voxel blocks, 32-bit block key (10 bits per axis, +-512 blocks = +-82 m at 2 cm voxels),
// open addressing with linear probing; per voxel half2 (tsdf in [-1, 1], observation weight). In v4.0 the
// volume is only used to remove Gaussians that sit in well-observed free space (geometry consensus);
// seeding and the depth targets stay on the raw LiDAR (TSDF seeding cost 0.8-1.2 dB in the ablations).
#define SP_TSDF_EMPTY          0xFFFFFFFFu
#define SP_TSDF_FULL           0xFFFFFFFEu   // key inserted but the block pool was full
#define SP_TSDF_PROBES         64
#define SP_TSDF_COUNT_BLOCKS   0   // counters buffer: allocated blocks (may exceed maxBlocks -> overflow)
#define SP_TSDF_COUNT_TOUCHED  1   // blocks touched by the current frame
#define SP_TSDF_COUNT_CARVED   2   // Gaussians removed by the last tsdf_carve
#define SP_TSDF_COUNT_OVERFLOW 3   // insertions refused (pool full or probe limit)
#define SP_TSDF_COUNT_SNAPPED  4   // v8.2: surfel normals turned onto the fused surface by the last tsdf_carve
#define SP_TSDF_COUNT_FILLED   5   // v9: seeding-depth pixels filled from the TSDF (last keyframe)
#define SP_TSDF_COUNT_FUSED    6   // v9: seeding-depth pixels replaced by the agreeing fused depth (last keyframe)
#define SP_TSDF_COUNT_SLOTS    8

typedef struct {
    SPFloat4 c2w0;             // camera (OpenCV) -> world rows of the depth frame (xyz rotation, w translation)
    SPFloat4 c2w1;
    SPFloat4 c2w2;
    SPFloat4 w2c0;             // world -> camera rows
    SPFloat4 w2c1;
    SPFloat4 w2c2;
    SPFloat4 depthIntrinsics;  // fx, fy, cx, cy at LiDAR resolution
    SPUInt2  depthSize;
    float    voxel;            // voxel edge [m]
    float    trunc;            // truncation distance mu [m]
    float    maxWeight;
    float    minDepth;
    float    maxDepth;
    float    edgeJump;         // depth edge: neighbour jump > edgeJump + 10% of the depth (or a 3 cm + 3% bend)
    float    mediumWeight;     // observation weight of medium-confidence LiDAR (high = 1)
    float    lowWeight;        // ... of low-confidence LiDAR (0 = skipped)
    SPUInt   hashMask;         // hash slots - 1 (power of two)
    SPUInt   maxBlocks;
    SPUInt   frameId;          // per integrated frame, for de-duplicating touched blocks
    SPUInt   maxTouched;
    SPUInt   pad0;
    SPUInt   pad1;
} TSDFParams;

typedef struct {
    float    voxel;
    float    threshold;        // tsdf value (fraction of mu in front of the surface) above which a centre floats
    float    minWeight;        // ... in free space observed at least this often
    SPUInt   hashMask;
    SPUInt   numGaussians;
    float    normalSnapCos;    // v8.2: > 0 -> surfels whose normal is further than acos(this) from the fused surface
                               // normal (TSDF gradient) are turned onto it
    SPUInt   pad1;
    SPUInt   pad2;
} TSDFCarveParams;

// Composite modes (must match CompositeMode in Swift)
#define SP_MODE_CAMERA      0
#define SP_MODE_SPLAT       1
#define SP_MODE_BLEND       2
#define SP_MODE_DEPTH       3
#define SP_MODE_FREE_COLOR  4
#define SP_MODE_FREE_DEPTH  5
#define SP_MODE_TRAIN       6

// v9 track-before-map on the GPU: one tbm_pose_step after every pose-only pass reduces the pose and loss partials,
// keeps the best iterate, takes the Adam step on the camera-side correction C (w2c' = C * w2c) and writes the moved
// camera rows into the next pass's RasterCamera slots (SP_TBM_SLOT_BYTES apart), so all steps run in one command buffer.
#define SP_TBM_SLOT_BYTES 256
// v9 experiment: degree-1 SH colour, 3 basis x 3 channels (index basis * 3 + channel), padded to 12 floats.
// Ignored while the Gaussian's Adam step count (params.color.w) is 0; zeroed at its first step.
#define SP_SH_FLOATS 12
#define SP_SH_C1 0.4886025f
#define SP_TBM_SLOTS_PER_STEP 8
typedef struct {
    SPFloat4 w0, w1, w2, w3;    // start world -> camera matrix, columns
    SPUInt groups;              // pose-partial records (backward_adam threadgroups)
    SPUInt numTiles;            // loss-partial records
    SPUInt slotFirst;           // camera slots to patch with the moved pose
    SPUInt slotCount;
    SPUInt first;               // 1: initialise the state from this pass
    SPUInt doStep;              // 1: take the Adam step (0: only record the loss)
    SPUInt resetBest;           // 1: forget the best iterate (new pyramid level), start from the best one
    SPUInt yawOnly;             // v9.2: 1 = 4-DoF, the rotation only about gravity (world +y), ARKit keeps the tilt
    float lrT;                  // m per step
    float lrR;                  // rad per step
    float invNumPixels;
    float depthWeight;
} TBMStepParams;

typedef struct {
    SPFloat4 c0, c1, c2, c3;    // current correction C, columns
    SPFloat4 b0, b1, b2, b3;    // best correction so far
    float pm[6];
    float pv[6];
    float step;
    float bestLoss;
    float loss0;                // loss of the first pass (start pose)
    float coverage0;            // mean rendered alpha of the first pass
    float mature0;              // Gaussians that fed the first pose gradient
    float lastLoss;
    float levelLoss0;           // loss of the first pass of the current level
    float ratio;                // product of best / first loss over the finished levels
} TBMState;

#endif /* SHADER_TYPES_H */
