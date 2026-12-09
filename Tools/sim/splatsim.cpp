// splatsim — CPU twin of SplatSLAM's mapping back-end, for testing on RGB-D datasets without a phone.
//
// It replays a recorded sequence (ICL-NUIM / Redwood / ScanNet-style RGB-D, or a capture exported by
// the app) through the same steps the app runs on the GPU:
//   keyframe selection (8 cm / 8°) -> ingest (4x4 supersampled colour, nearest LiDAR depth at
//   training resolution) -> render the map from the keyframe -> densify (v2 or v3 rules, multi-level
//   voxel hash) -> continuous training (keyframe sampling as in MapTrainer, tile rasterizer forward /
//   loss / backward / fused sparse Adam) -> pruning,
// and reports what the app cannot show you: PSNR on training *and* held-out views (also at the
// camera resolution), coverage, depth error, Gaussian / tile-instance counts, the per-tile list
// length distribution and a GPU work model (pixel-Gaussian evaluations, SIMD-group reductions).
//
// The per-Gaussian math is SplatSLAM/Shaders/SplatMath.h (the file the Metal kernels include);
// the per-pixel loops, loss, Adam, densification and pruning mirror Rasterize.metal, Optimize.metal,
// Preprocess.metal and MapOps.metal line by line, in float precision like the GPU.
//
// Build:  c++ -O3 -march=native -fopenmp -std=c++17 splatsim.cpp -o splatsim
// Data:   python3 prepare_dataset.py icl <root> <out> ...   (see prepare_dataset.py)
// Run:    ./splatsim <dataset dir> [options]   (./splatsim --help)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include "ssim.h"
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <random>
#ifdef _OPENMP
#include <omp.h>
#endif

using std::exp;
using std::fabs;
using std::floor;
using std::log;
using std::pow;
using std::sqrt;
static inline float min(float a, float b) { return a < b ? a : b; }
static inline float max(float a, float b) { return a > b ? a : b; }
#include "../../SplatSLAM/Shaders/SplatMath.h"

static inline float clampf(float x, float a, float b) { return x < a ? a : (x > b ? b : x); }
static inline int clampi(int x, int a, int b) { return x < a ? a : (x > b ? b : x); }
static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------- settings (= SLAMSettings)

struct Settings {
    int trainW = 384, trainH = 288;
    int capacity = 1000000;
    int maxInstances = 2000000;
    int maxKeyframes = 400;
    float kfMinTranslation = 0.08f, kfMinRotation = 8.0f * 3.14159265f / 180.0f;
    unsigned minConfidence = 1;
    float minDepth = 0.15f, maxDepth = 4.5f;
    // densification
    int densifyMode = 3;                  // 2: v2 (LiDAR-grid seeds, >= 8 mm voxels), 3: v3
    int densifyStride = 1;
    float densifyAlpha = 0.5f, densifyDepthRel = 0.08f, densifyDepthAbs = 0.05f, densifyColorErr = 0.12f;
    float scaleFactor = 0.6f, normalFlatten = 0.25f, initOpacity = 0.7f;
    float voxelMin = 0.0025f, footprintFactor = 1.5f, textureLow = 0.03f, textureHigh = 0.08f;
    float planarThreshold = 0.985f;
    bool largePlanar = true;
    // culling
    bool cull = true;
    float cullMinValid = 0.9f, cullRelMargin = 0.1f, cullAbsMargin = 0.05f;
    // optimisation
    float colorWeight = 1.0f, depthWeight = 0.3f, noDepthColorWeight = 0.0f;
    float ssimWeight = 0.0f;              // lambda of the D-SSIM term: colour loss = (1-l) L1 + l (1 - SSIM)
    // frame-to-model ICP at keyframe ingest (= icp_accumulate + MapTrainer.alignKeyframe)
    bool icp = false;
    int icpIterations = 8;
    int icpMinInliers = 2000;
    float icpMaxTrans = 0.08f;            // m, larger corrections are rejected
    float icpMaxRot = 4.0f;               // degrees
    float lrPos = 1.5e-4f, lrScale = 2e-3f, lrRot = 1e-3f, lrOpacity = 3e-2f, lrColor = 3e-3f;
    int pruneInterval = 200;
    float pruneMinOpacity = 0.01f, pruneMaxScale = 0.6f;
    // schedule
    float itersPerKeyframe = 10.0f;       // training iterations done between two keyframes
    float newestShare = 0.6f;             // keyframe sampling (MapTrainer.sampleKeyframe)
    int newestIters = 40;
    float recentShare = 0.5f;
    int refineIters = 0;                  // after the sequence ("暂停后精修"), uniform sampling
    // sparsification (RTG-style), off by default here; the app's defaults are set from experiments
    bool freeze = false;                  // stable Gaussians stop being optimised
    int freezeAfter = 40;                 // updates without large error -> stable
    float freezeErr = 0.06f;              // tile mean L1 above this keeps / makes Gaussians unstable
    int fallbackConf = -1;                // >= 0: unobserved seeds may use LiDAR depth down to this confidence
    float edgeFilter = 0.0f;              // > 0: skip seeds whose 3x3 LiDAR neighbourhood spreads more than this (relative)
    int mixedFilter = 0;                  // > 0: skip "flying pixels": at a depth jump inside the (2r+1)^2 LiDAR
                                          // neighbourhood, a depth between the near and the far side (any confidence)
    bool exposure = false;                // per-keyframe exposure compensation (PGSR / MonoGS affine brightness)
    float exposureLrA = 0.005f, exposureLrB = 0.0005f;
    float farFill = 0.0f;                 // > 0: unobserved pixels without any LiDAR depth get a camera-facing disk at this depth
    bool randomBg = false;                // composite the training render over a random colour (anti-transparency)
    bool tileMask = false;                // train only tiles whose error is still high
    float tileMaskErr = 0.04f;            // tile mean L1 threshold for "active"
    float tileExplore = 0.1f;             // share of other tiles trained anyway
    int fullEvery = 8;                    // every n-th iteration trains the whole image (app: sparseFullEvery)
    int maxTileInstances = 8192;          // forward safety cap per tile (app: RasterCamera.maxTileInstances)
    float fallbackEdge = 0.0f;            // > 0: low-confidence fallback seeds also need a flat 3x3 LiDAR neighbourhood
    // floaters: a Gaussian is "in free space" in a keyframe when its centre lies in front of the LiDAR surface
    // (3x3 neighbourhood minimum) by more than max(carveAbs, carveRel * depth) + 2 sigma
    int carveViews = 0;                   // > 0: at every prune, remove floaters judged on this many keyframes
    int carveMinViolations = 2;           // free-space observations needed ...
    float carveSupportRatio = 2.0f;       // ... and more than this many times the on-surface observations
    float carveAbs = 0.03f, carveRel = 0.03f;
    int holdoutEvery = 0;                 // > 0: frames with f % N == N/2 are never keyframes (held-out views)
    // keyframe pose refinement (prototype): photometric + depth gradient w.r.t. a camera-side se(3) update
    bool poseRefine = false;
    float poseLrT = 1e-4f, poseLrR = 1e-4f;   // m, rad per Adam step
    int poseWarmup = 10;                  // keyframe iterations before its pose may move (kf 0 never moves)
    int evalAlign = 0;                    // > 0: align each held-out pose with this many pose-only steps before scoring
    bool infront = false;                 // also seed where the LiDAR surface lies clearly BEHIND the map surface
                                          // (something floats in front of it): the true surface then exists when
                                          // the floater is carved / faded, instead of leaving a hole
    // TSDF fusion (= tsdf_* kernels, v4): LiDAR fused into a voxel-hashed TSDF; new Gaussians only on the fused
    // surface where enough observations agree; the fused depth (raycast) replaces the raw LiDAR as training target
    bool tsdf = false;
    float tsdfVoxel = 0.02f;              // m
    float tsdfTrunc = 0.06f;              // m (mu)
    float tsdfMaxWeight = 64.0f;
    float tsdfMediumWeight = 0.5f;        // observation weight of medium-confidence LiDAR (high = 1, low = tsdfLowWeight)
    float tsdfLowWeight = 0.25f;
    float tsdfEdge = 0.05f;               // m: 3x3 depth range above this marks a depth edge (not integrated) ...
    int tsdfEdgeDilate = 1;               // ... dilated by this many LiDAR pixels
    float tsdfSeedWeight = 2.0f;          // fused weight a surface needs before Gaussians are seeded on it
    bool tsdfDepthTarget = true;          // train depth against the fused surface (raycast) instead of raw LiDAR
    bool tsdfDepthConf = false;           // ablation 2: keep the raw LiDAR as depth target but weight each pixel by
                                          // TSDF confidence = min(1, fused weight / tsdfConfFull) x agreement of the
                                          // raw depth with the fused surface (1 below tsdfConfAgree, 0 above tsdfConfReject)
    float tsdfConfFull = 3.0f;
    float tsdfConfAgree = 0.01f, tsdfConfReject = 0.03f;
    int tsdfRefreshPerKF = 2;             // older keyframes whose fused depth is re-raycast per new keyframe
    float tsdfCarve = 0.0f;               // > 0: remove Gaussians whose centre is in fused free space (tsdf > this ...
    float tsdfCarveWeight = 3.0f;         // ... with at least this weight)
    int tsdfLookahead = 0;                // simulator only: also integrate the next N (non-held-out) frames before a
                                          // keyframe is seeded -- stands in for the app's per-frame integration,
                                          // which exported datasets (keyframes only) cannot replay
    bool tsdfSeed = true;                 // false: the TSDF only removes Gaussians (carving); seeding stays on raw LiDAR
    bool tsdfGateOnly = false;            // the TSDF only decides WHERE to seed (consensus gate); position and
                                          // normal still come from the keyframe's own LiDAR (as GSFusion does)
    bool tsdfProvisional = false;         // where the TSDF has no consensus yet, seed from raw LiDAR anyway (v3.2
                                          // behaviour); the TSDF carve removes them later if they float
    // surfel seeding (experiments C/D/E, surfel.h): LiDAR points aggregated per cell (voxel hash, also keyed by
    // the dominant normal axis so the top and the side of a table never merge); a verified cell spawns ONE
    // oriented Gaussian
    bool surfel = false;
    float surfelCell = 0.02f;             // m
    int surfelMinViews = 1;               // C: 1 (single-frame aggregation), D: 2+ (independent views)
    int surfelMinPoints = 4;
    float surfelBaseline = 0.03f;         // m: an observation is a new independent view if the camera moved this far
    float surfelPlanar = 0.85f;           // |mean point normal| must reach this (normals agree: one surface)
    float surfelMaxResidual = 0.012f;     // m: sqrt(lambda3) above this: not a surface (yet)
    // D' (multi-view verification gate): the usual seeding (positions from the current LiDAR frame), but a
    // LiDAR seed is only accepted once its surfel cell has surfelMinViews independent views and the seed lies on
    // the cell's plane (within max(3 sigma_n, surfelGateTol)); otherwise it is deferred to a later keyframe
    bool surfelGate = false;
    float surfelGateTol = 0.01f;
    // D2 (multi-view verification by reprojection, no cells): a LiDAR seed is projected into the last
    // verifyFrames LiDAR frames; one that lies in front of what another frame measured there (free space in
    // that view) is rejected; with verifyDefer, a seed that no other frame confirms is deferred
    int verifyFrames = 0;
    float verifyTol = 0.015f, verifyRel = 0.01f, verifyBaseline = 0.01f;
    bool verifyDefer = false;
    bool verifyFallback = false;          // also check low-confidence fallback seeds (free-space test only)
    float verifyMaxReject = 0.0f;         // > 0: a keyframe losing more than this share of its checked seeds is a
                                          // pose jump, not floaters -> the ring is flushed (= App seedVerifyMaxReject)
    // per-keyframe LiDAR depth offset to the map (1 DoF: median of rendered - measured over well-covered pixels
    // within a +-5 cm band), applied to the keyframe's depth before seeding / training / carving
    unsigned seed = 12345;                // random generator (keyframe sampling, tile exploration, backgrounds)
    bool depthAlign = false;
    float depthAlignMax = 0.03f;
    // adaptive densification (experiment E): 3DGS-style split / clone from the mean screen-space gradient
    bool adc = false;
    int adcInterval = 100;
    float adcGrad = 0.0002f;              // NDC units as in 3DGS (x 2 / W in pixels)
    int adcMinCount = 5;                  // renders a Gaussian needs before it may be split / cloned
    float adcSplitSize = 0.008f;          // m: sigma_max above this -> split, else clone
    float adcMaxGrowth = 0.05f;           // new Gaussians per step, share of the map
    bool adcAbs = false;                  // AbsGS-style: accumulate |per-tile partial gradient| (no cancellation)
    // high-resolution crop training (v5 detail): keyframes keep a hrW x hrH copy; a share of the iterations
    // trains a trainW x trainH window of it (same cost per iteration as a full low-res frame)
    int hrW = 0, hrH = 0;
    float hrShare = 0.5f;                 // probability that an iteration on an HR keyframe is a crop
    int hrKeep = 0;                       // keep HR images only for the newest n keyframes (0 = all)
    int hrPlace = 1;                      // 1: crop centre sampled from the HR error grid, 0: uniform
    int hrAfter = 0;                      // a keyframe needs this many low-res iterations before crops start
    float hrDepthWeight = -1.0f;          // depth-loss weight on crop iterations (< 0: depthWeight). The LiDAR is
                                          // 256x192: at HR it is a blocky nearest upsample, so crops weight it less
    // detail seeds (v5): after an HR crop iteration, add small Gaussians on the rendered surface where the HR
    // photo error stays high on texture (error-driven constructive densification at display resolution)
    int detailMax = 0;                    // seeds per crop iteration (0 = off)
    int detailEvery = 4;                  // every n-th crop of a keyframe may seed
    float detailErr = 0.08f;              // per-pixel mean |photo - render| to qualify
    float detailTex = 0.03f;              // HR photo gradient a seed pixel needs (texture, not exposure)
    float detailVoxel = 0.0015f;          // m: one detail seed per voxel (level 7)
    float detailScale = 0.8f;             // sigma = this * HR pixel footprint
    float detailOpacity = 0.5f;
    float detailDepthTol = 0.02f;         // rendered vs LiDAR depth must agree within tol + 2% (else no seed)
    int detailBlock = 4;                  // at most one seed per block x block crop pixels (largest error)
    // v5.1 against "floating grain": a detail seed must be confirmed by other keyframes' HR photos, and detail
    // Gaussians stay on their surface (position moves only in their tangent plane, normal axis kept thin)
    int detailVerify = 0;                 // other HR keyframes to check a detail seed in (0 = off)
    float detailVerifyTol = 0.04f;        // photo colour must lie within [min, max] of that view's 3x3 +- tol
    int detailVerifyNeed = 1;             // supporting views needed (and more support than contradiction)
    bool detailPlanar = false;            // tangent-plane position updates + thin normal axis for detail Gaussians
    // blur gate (v5): a keyframe much less sharp than its neighbours (+-3 keyframes) trains colour with a low
    // weight (geometry / depth unchanged); sharpness = variance of the Laplacian of the grey training image
    float blurGate = 0.0f;                // ratio to the window's sharpest keyframe below which the gate applies
    float blurWeight = 0.2f;
    bool poseCrop = false;                // pose refinement also from HR crops
    // relative tile mask (v5): a tile is trained when its error is above max(floor, the q-quantile of this
    // keyframe's tile errors) -- refinement never stops at a fixed absolute error, cost stays bounded
    float maskQuantile = 0.0f;            // 0 = absolute threshold tileMaskErr (v4)
    float maskFloor = 0.01f;
    // per-Gaussian learning-rate decay (v5): position / scale lr x floor^(min(step, T) / T), step = Adam count
    int lrDecaySteps = 0;
    float lrDecayFloor = 0.1f;
    // evaluation
    int evalEvery = 10;                   // held-out frame stride
    int maxFrames = 1 << 30;
    int firstFrame = 0;                   // skip frames before this one (e.g. a keyframe with a stale pose)
    int statsEvery = 10;                  // keyframes between progress lines
    std::string dumpDir;                  // write PPM images of a few views here
};

// ---------------------------------------------------------------- small linear algebra

struct Mat4 { double m[16]; };            // row major

static Mat4 mul(const Mat4& a, const Mat4& b) {
    Mat4 r;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            double s = 0;
            for (int k = 0; k < 4; ++k) s += a.m[i * 4 + k] * b.m[k * 4 + j];
            r.m[i * 4 + j] = s;
        }
    return r;
}

static Mat4 rigidInverse(const Mat4& a) {
    Mat4 r{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) r.m[i * 4 + j] = a.m[j * 4 + i];
    for (int i = 0; i < 3; ++i)
        r.m[i * 4 + 3] = -(r.m[i * 4 + 0] * a.m[3] + r.m[i * 4 + 1] * a.m[7] + r.m[i * 4 + 2] * a.m[11]);
    r.m[15] = 1;
    return r;
}

static double rotationAngle(const Mat4& a, const Mat4& b) {        // angle of a^-1 b
    double tr = 0;
    for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 3; ++k) tr += a.m[k * 4 + i] * b.m[k * 4 + i];
    double c = std::max(-1.0, std::min(1.0, (tr - 1) / 2));
    return std::acos(c);
}

struct Intr {
    float fx, fy, cx, cy;
    int w, h;
    Intr scaled(int nw, int nh) const {
        float sx = float(nw) / float(w), sy = float(nh) / float(h);
        return {fx * sx, fy * sy, (cx + 0.5f) * sx - 0.5f, (cy + 0.5f) * sy - 0.5f, nw, nh};
    }
    float limX() const { return 1.3f * max(cx + 0.5f, float(w) - 0.5f - cx) / fx; }
    float limY() const { return 1.3f * max(cy + 0.5f, float(h) - 0.5f - cy) / fy; }
};

// ---------------------------------------------------------------- Gaussians (= GaussianParams)

struct Gauss {
    float px, py, pz, op;      // posOpacity (opacity logit)
    float lsx, lsy, lsz, own;  // scaleOwner (log scales, owner<<3 | level)
    float qw, qx, qy, qz;      // rotation (w first)
    float r, g, b, cw;         // colour (Adam V: cw = step count)
};
static_assert(sizeof(Gauss) == 64, "layout");

// ---------------------------------------------------------------- dataset

struct Dataset {
    int cw = 0, ch = 0, dw = 0, dh = 0, n = 0;
    Intr K{};
    std::vector<int> index;
    std::vector<double> ts;
    std::vector<Mat4> pose;   // camera -> world, OpenCV axes
    std::vector<Intr> Kf;     // per-frame intrinsics (intrinsics.txt), else K for every frame
    bool perFrameK = false;
    const Intr& Kof(int f) const { return perFrameK && f >= 0 && f < int(Kf.size()) ? Kf[f] : K; }
    FILE* fc = nullptr;
    FILE* fd = nullptr;
    FILE* ff = nullptr;

    bool open(const std::string& dir) {
        FILE* m = fopen((dir + "/meta.txt").c_str(), "r");
        if (!m) return false;
        char magic[32];
        int ver = 0;
        if (fscanf(m, "%31s %d", magic, &ver) != 2 || strcmp(magic, "SPLATSIM") != 0) return false;
        if (fscanf(m, "%d %d %d %d %f %f %f %f %d", &cw, &ch, &dw, &dh, &K.fx, &K.fy, &K.cx, &K.cy, &n) != 9) return false;
        K.w = cw;
        K.h = ch;
        index.resize(n);
        ts.resize(n);
        pose.resize(n);
        for (int i = 0; i < n; ++i) {
            if (fscanf(m, "%d %lf", &index[i], &ts[i]) != 2) return false;
            for (int k = 0; k < 16; ++k)
                if (fscanf(m, "%lf", &pose[i].m[k]) != 1) return false;
        }
        fclose(m);
        // optional per-frame intrinsics (ARKit reports them per frame; autofocus changes fx by up to ~1.5 %)
        if (FILE* fk = fopen((dir + "/intrinsics.txt").c_str(), "r")) {
            Kf.resize(n, K);
            for (int i = 0; i < n; ++i) {
                Intr k = K;
                if (fscanf(fk, "%f %f %f %f", &k.fx, &k.fy, &k.cx, &k.cy) != 4) break;
                Kf[i] = k;
            }
            fclose(fk);
            if (!getenv("SINGLE_K")) perFrameK = true;
        }
        fc = fopen((dir + "/color.bin").c_str(), "rb");
        fd = fopen((dir + "/depth.bin").c_str(), "rb");
        ff = fopen((dir + "/conf.bin").c_str(), "rb");
        return fc && fd && ff;
    }
    void read(int i, std::vector<uint8_t>& color, std::vector<float>& depth, std::vector<uint8_t>& conf) const {
        color.resize(size_t(cw) * ch * 3);
        depth.resize(size_t(dw) * dh);
        conf.resize(size_t(dw) * dh);
        fseeko(fc, off_t(i) * cw * ch * 3, SEEK_SET);
        fseeko(fd, off_t(i) * dw * dh * 4, SEEK_SET);
        fseeko(ff, off_t(i) * dw * dh, SEEK_SET);
        if (fread(color.data(), 1, color.size(), fc) != color.size() ||
            fread(depth.data(), 4, depth.size(), fd) != depth.size() ||
            fread(conf.data(), 1, conf.size(), ff) != conf.size()) {
            fprintf(stderr, "read error frame %d\n", i);
            exit(1);
        }
    }
};

// bilinear sample of an 8-bit RGB image at normalised coordinates (Metal: filter::linear,
// address::clamp_to_edge, pixel centres at (i + 0.5) / w)
static inline void sampleRGB(const uint8_t* img, int w, int h, float u, float v, float out[3]) {
    float x = u * w - 0.5f, y = v * h - 0.5f;
    int x0 = int(floor(x)), y0 = int(floor(y));
    float ax = x - x0, ay = y - y0;
    int xa = clampi(x0, 0, w - 1), xb = clampi(x0 + 1, 0, w - 1);
    int ya = clampi(y0, 0, h - 1), yb = clampi(y0 + 1, 0, h - 1);
    for (int c = 0; c < 3; ++c) {
        float p00 = img[(ya * w + xa) * 3 + c], p10 = img[(ya * w + xb) * 3 + c];
        float p01 = img[(yb * w + xa) * 3 + c], p11 = img[(yb * w + xb) * 3 + c];
        out[c] = ((p00 * (1 - ax) + p10 * ax) * (1 - ay) + (p01 * (1 - ax) + p11 * ax) * ay) * (1.0f / 255.0f);
    }
}

// ---------------------------------------------------------------- keyframes

struct Keyframe {
    int id = 0;
    int frame = 0;
    Mat4 c2w{}, w2c{};
    Intr K{};                         // training resolution
    std::vector<float> color;         // W*H*3 (8-bit quantised like the rgba8 texture)
    std::vector<float> depth;         // W*H, 0 = invalid (r16Float in the app); fused TSDF depth in TSDF mode
    std::vector<float> rawDepth;      // TSDF mode: the keyframe's own LiDAR at W*H (raycast start, refresh)
    std::vector<float> depthConf;     // ablation 2: per-pixel depth-loss weight (empty = 1)
    int iterations = 0;
    std::vector<float> tileErr;       // last measured mean L1 per tile (-1 unknown)
    double pm[6] = {0, 0, 0, 0, 0, 0}, pv[6] = {0, 0, 0, 0, 0, 0};   // pose Adam moments (w, v)
    // exposure compensation (--exposure): photo ~ exp(ea) * render + eb per channel; keyframe 0 is the reference
    float ea[3] = {0, 0, 0}, eb[3] = {0, 0, 0};
    double em[6] = {0, 0, 0, 0, 0, 0}, ev[6] = {0, 0, 0, 0, 0, 0};
    int estep = 0;
    int pstep = 0;
    // HR copy for crop training (--hr): colour / depth at K_hr, error per 32x32 HR cell (-1 unknown)
    Intr hrK{};
    std::vector<float> hrColor, hrDepth, hrErr;
    int hrCrops = 0;
    float sharp = 0, colorW = 1;      // blur gate
};

static inline float q8(float x) { return std::round(clampf(x, 0, 1) * 255.0f) / 255.0f; }
static inline float half(float x) {   // r16Float rounding (enough for depth in metres)
    if (x == 0) return 0;
    int e;
    float m = frexpf(x, &e);
    m = std::round(m * 2048.0f) / 2048.0f;
    return ldexpf(m, e);
}

// ingest_keyframe: 4x4 supersampled colour, nearest LiDAR depth (confidence / range gated)
static void ingestAt(const Settings& cfg, const Dataset& ds, const std::vector<uint8_t>& color,
                     const std::vector<float>& ldepth, const std::vector<uint8_t>& conf, int W, int H,
                     std::vector<float>& outC, std::vector<float>& outD) {
    outC.assign(size_t(W) * H * 3, 0.0f);
    outD.assign(size_t(W) * H, 0.0f);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            float acc[3] = {0, 0, 0};
            for (int sy = 0; sy < 4; ++sy)
                for (int sx = 0; sx < 4; ++sx) {
                    float c[3];
                    sampleRGB(color.data(), ds.cw, ds.ch, (x + (sx + 0.5f) * 0.25f) / W, (y + (sy + 0.5f) * 0.25f) / H, c);
                    acc[0] += c[0]; acc[1] += c[1]; acc[2] += c[2];
                }
            for (int c = 0; c < 3; ++c) outC[(y * W + x) * 3 + c] = q8(acc[c] / 16.0f);
            int dx = std::min(int((x + 0.5f) / W * ds.dw), ds.dw - 1);
            int dy = std::min(int((y + 0.5f) / H * ds.dh), ds.dh - 1);
            float d = ldepth[dy * ds.dw + dx];
            unsigned c = conf[dy * ds.dw + dx];
            bool valid = c >= cfg.minConfidence && d > cfg.minDepth && d < cfg.maxDepth;
            outD[y * W + x] = valid ? half(d) : 0.0f;
        }
}
static void ingest(const Settings& cfg, const Dataset& ds, const std::vector<uint8_t>& color,
                   const std::vector<float>& ldepth, const std::vector<uint8_t>& conf, Keyframe& kf) {
    ingestAt(cfg, ds, color, ldepth, conf, cfg.trainW, cfg.trainH, kf.color, kf.depth);
    if (cfg.hrW > 0 && cfg.hrH > 0) {
        ingestAt(cfg, ds, color, ldepth, conf, cfg.hrW, cfg.hrH, kf.hrColor, kf.hrDepth);
        kf.hrK = ds.Kof(kf.frame).scaled(cfg.hrW, cfg.hrH);
        kf.hrErr.assign(size_t((cfg.hrW + 31) / 32) * ((cfg.hrH + 31) / 32), -1.0f);
    }
    {   // sharpness: variance of the Laplacian of the grey image (HR copy if present)
        const std::vector<float>& c = kf.hrColor.empty() ? kf.color : kf.hrColor;
        int W = kf.hrColor.empty() ? cfg.trainW : cfg.hrW, H = kf.hrColor.empty() ? cfg.trainH : cfg.hrH;
        auto gr = [&](int x, int y) { size_t p = (size_t(y) * W + x) * 3; return (c[p] + c[p + 1] + c[p + 2]) / 3.0f; };
        double s1 = 0, s2 = 0, n = 0;
        for (int y = 1; y < H - 1; y += 2)
            for (int x = 1; x < W - 1; x += 2) {
                double l = 4 * gr(x, y) - gr(x - 1, y) - gr(x + 1, y) - gr(x, y - 1) - gr(x, y + 1);
                s1 += l; s2 += l * l; n += 1;
            }
        kf.sharp = float(s2 / n - (s1 / n) * (s1 / n));
    }
}

// ---------------------------------------------------------------- spherical harmonics (v5 experiment, --sh N)
// View-dependent colour: c = DC + sum_k Y_k(d) f_k per channel, d = unit vector camera -> Gaussian (3DGS basis,
// degree 1: 3 coefficients, degree 2: 8). DC stays the Gauss colour (no C0 / +0.5 offset); the rest lives here,
// indexed like the Gaussians (appends get zeros lazily, prune compacts it in lockstep).
struct ShState {
    int deg = 0;
    float lr = 1.5e-4f;
    std::vector<float> c, m, v;           // K * 3 per Gaussian
    int K() const { return deg == 1 ? 3 : deg == 2 ? 8 : 0; }
    void fit(size_t n) {
        size_t want = n * size_t(K()) * 3;
        if (c.size() < want) { c.resize(want, 0.0f); m.resize(want, 0.0f); v.resize(want, 0.0f); }
    }
};
static ShState gSh;

static inline void shBasis(int deg, const float d[3], float Y[8]) {
    const float C1 = 0.4886025119029199f;
    float x = d[0], y = d[1], z = d[2];
    Y[0] = -C1 * y; Y[1] = C1 * z; Y[2] = -C1 * x;
    if (deg >= 2) {
        Y[3] = 1.0925484305920792f * x * y;
        Y[4] = -1.0925484305920792f * y * z;
        Y[5] = 0.31539156525252005f * (2.0f * z * z - x * x - y * y);
        Y[6] = -1.0925484305920792f * x * z;
        Y[7] = 0.5462742152960396f * (x * x - y * y);
    }
}
// camera centre in world coordinates from world->camera rotation W (rows) and translation t: c = -W^T t
static inline void camCentre(const SMMat3& W, const float t[3], float c[3]) {
    c[0] = -(W.m00 * t[0] + W.m10 * t[1] + W.m20 * t[2]);
    c[1] = -(W.m01 * t[0] + W.m11 * t[1] + W.m21 * t[2]);
    c[2] = -(W.m02 * t[0] + W.m12 * t[1] + W.m22 * t[2]);
}
// raw (unclamped) view colour of Gaussian i
static inline void shColour(const Gauss& g, size_t i, const float cc[3], float out[3]) {
    out[0] = g.r; out[1] = g.g; out[2] = g.b;
    int K = gSh.K();
    if (K == 0 || gSh.c.size() < (i + 1) * size_t(K) * 3) return;
    float d[3] = {g.px - cc[0], g.py - cc[1], g.pz - cc[2]};
    float l = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    if (!(l > 1e-9f)) return;
    for (int k = 0; k < 3; ++k) d[k] /= l;
    float Y[8];
    shBasis(gSh.deg, d, Y);
    const float* f = &gSh.c[i * size_t(K) * 3];
    for (int k = 0; k < K; ++k) {
        out[0] += Y[k] * f[k * 3 + 0]; out[1] += Y[k] * f[k * 3 + 1]; out[2] += Y[k] * f[k * 3 + 2];
    }
}

// ---------------------------------------------------------------- tile rasterizer (= TrainingRasterizer)

struct Cam {
    SMMat3 W;
    float tw[3];
    float fx, fy, cx, cy, limX, limY;
    float nearZ = 0.05f, farZ = 100.0f;
    int w, h;
};

static Cam makeCam(const Mat4& w2c, const Intr& K) {
    Cam c;
    c.W = {float(w2c.m[0]), float(w2c.m[1]), float(w2c.m[2]),
           float(w2c.m[4]), float(w2c.m[5]), float(w2c.m[6]),
           float(w2c.m[8]), float(w2c.m[9]), float(w2c.m[10])};
    c.tw[0] = float(w2c.m[3]);
    c.tw[1] = float(w2c.m[7]);
    c.tw[2] = float(w2c.m[11]);
    c.fx = K.fx; c.fy = K.fy; c.cx = K.cx; c.cy = K.cy;
    c.limX = K.limX(); c.limY = K.limY();
    c.w = K.w; c.h = K.h;
    return c;
}

struct Work {                     // GPU work model counters for one forward(+backward)
    double instances = 0, visible = 0;
    double fwdSlots = 0;          // instances loaded x 256 lanes (forward batches actually run)
    double bwdSlots = 0;          // instances iterated x 8 SIMD-groups in the backward
    double bwdActive = 0;         // (instance, SIMD-group) pairs with a contributing lane (10 simd_sums)
    std::vector<int> perTile;
    void add(const Work& o) {
        instances += o.instances; visible += o.visible; fwdSlots += o.fwdSlots;
        bwdSlots += o.bwdSlots; bwdActive += o.bwdActive;
    }
};

struct Raster {
    int W, H, tilesX, tilesY, numTiles;
    uint32_t depthBits;
    // per Gaussian
    std::vector<SMSplat2D> s2;
    std::vector<float> zFront;
    std::vector<int> rect;        // x0 y0 x1 y1
    std::vector<uint32_t> touched, offset;
    std::vector<uint8_t> frozenFlag;
    // instances
    std::vector<uint64_t> keyval;  // key << 32 | instance id (sorted)
    std::vector<uint32_t> instG;   // instance id -> Gaussian
    std::vector<uint32_t> sortedInst;
    std::vector<uint32_t> rangeB, rangeE;
    uint32_t numInst = 0;
    // outputs
    std::vector<float> outC, outD, finalT;
    std::vector<uint32_t> last;
    std::vector<float> dLdP;
    std::vector<float> instGrad;
    std::vector<float> tileMax;    // culling bound per tile
    std::vector<uint8_t> tileOn;   // tile mask (1 = active)
    Work work;

    Raster(int w, int h) : W(w), H(h) {
        tilesX = (w + 15) / 16;
        tilesY = (h + 15) / 16;
        numTiles = tilesX * tilesY;
        int tileBits = 1;
        while ((1 << tileBits) < numTiles) ++tileBits;
        depthBits = uint32_t(std::max(8, 24 - tileBits));
        size_t np = size_t(w) * h;
        outC.resize(np * 4); outD.resize(np); finalT.resize(np); last.resize(np); dLdP.resize(np * 4);
        rangeB.resize(numTiles); rangeE.resize(numTiles);
        tileMax.assign(numTiles, 1e30f);
        tileOn.assign(numTiles, 1);
    }

    static uint32_t quantDepth(float z, float nearZ, float farZ, uint32_t bits) {
        float u = (log(z) - log(nearZ)) / (log(farZ) - log(nearZ));
        uint32_t maxq = (1u << bits) - 1u;
        uint32_t q = uint32_t(clampf(u, 0.0f, 1.0f) * float(maxq));
        return std::min(q, maxq);
    }

    // tile_depth_max
    void tileDepth(const std::vector<float>& depth, const Settings& cfg) {
        for (int ty = 0; ty < tilesY; ++ty)
            for (int tx = 0; tx < tilesX; ++tx) {
                float mx = 0;
                int v = 0, n = 0;
                for (int y = ty * 16; y < std::min(H, ty * 16 + 16); ++y)
                    for (int x = tx * 16; x < std::min(W, tx * 16 + 16); ++x) {
                        float d = depth[y * W + x];
                        ++n;
                        if (d > 0) { ++v; mx = max(mx, d); }
                    }
                bool ok = n > 0 && float(v) >= cfg.cullMinValid * float(n);
                tileMax[ty * tilesX + tx] = ok ? (mx * (1 + cfg.cullRelMargin) + cfg.cullAbsMargin) : 1e30f;
            }
    }

    // preprocess_forward + scan + duplicate_keys + sort + identify_ranges + render_forward
    int maxTileInst = 8192;
    std::vector<float> colV;             // view colour per Gaussian (3 floats; = DC without --sh)
    void forward(const std::vector<Gauss>& G, const Cam& cam, bool cull, bool useMask, const std::vector<uint8_t>* frozen,
                 int maxInstances) {
        size_t n = G.size();
        s2.resize(n); zFront.resize(n); rect.resize(n * 4); touched.assign(n, 0); offset.resize(n);
        frozenFlag.assign(n, 0);
        work = Work();
        colV.resize(n * 3);
        {
            float cc[3];
            camCentre(cam.W, cam.tw, cc);
            if (gSh.deg > 0) gSh.fit(n);
#pragma omp parallel for schedule(static)
            for (long i = 0; i < long(n); ++i) {
                float c3[3];
                shColour(G[i], size_t(i), cc, c3);
                for (int k = 0; k < 3; ++k) colV[size_t(i) * 3 + k] = clampf(c3[k], 0.0f, 1.0f);
            }
        }
#pragma omp parallel for schedule(static)
        for (long i = 0; i < long(n); ++i) {
            const Gauss& g = G[i];
            SMSplat2D s = sm_preprocess(g.px, g.py, g.pz, g.lsx, g.lsy, g.lsz, g.qw, g.qx, g.qy, g.qz, g.op,
                                        cam.W, cam.tw[0], cam.tw[1], cam.tw[2], cam.fx, cam.fy, cam.cx, cam.cy,
                                        cam.limX, cam.limY, cam.nearZ, cam.farZ);
            s2[i] = s;
            if (s.valid == 0.0f || !(s.opacity >= (1.0f / 255.0f))) continue;
            if (!(fabs(s.mx) < 1.0e6f) || !(fabs(s.my) < 1.0e6f)) continue;
            float k2 = 2.0f * log(255.0f * s.opacity);
            float ex = sqrt(k2 * s.a), ey = sqrt(k2 * s.c);
            if (!(ex < 1.0e6f) || !(ey < 1.0e6f)) continue;
            int x0 = clampi(int(floor((s.mx - ex) / 16.0f)), 0, tilesX);
            int x1 = clampi(int(floor((s.mx + ex) / 16.0f)) + 1, 0, tilesX);
            int y0 = clampi(int(floor((s.my - ey) / 16.0f)), 0, tilesY);
            int y1 = clampi(int(floor((s.my + ey) / 16.0f)) + 1, 0, tilesY);
            if (x0 >= x1 || y0 >= y1) continue;
            float zf = s.depth - 3.0f * exp(max(g.lsx, max(g.lsy, g.lsz)));
            uint32_t t = 0;
            for (int ty = y0; ty < y1; ++ty)
                for (int tx = x0; tx < x1; ++tx) {
                    int tile = ty * tilesX + tx;
                    if (cull && zf > tileMax[tile]) continue;
                    if (useMask && !tileOn[tile]) continue;
                    ++t;
                }
            if (t == 0) continue;
            zFront[i] = zf;
            rect[i * 4 + 0] = x0; rect[i * 4 + 1] = y0; rect[i * 4 + 2] = x1; rect[i * 4 + 3] = y1;
            touched[i] = t;
            if (frozen) frozenFlag[i] = (*frozen)[i];
        }
        uint64_t total = 0;
        for (size_t i = 0; i < n; ++i) { offset[i] = uint32_t(total); total += touched[i]; if (touched[i]) work.visible += 1; }
        numInst = uint32_t(std::min<uint64_t>(total, uint64_t(maxInstances)));
        keyval.resize(numInst);
        instG.resize(numInst);
#pragma omp parallel for schedule(static)
        for (long i = 0; i < long(n); ++i) {
            if (!touched[i]) continue;
            uint32_t off = offset[i];
            if (off >= numInst) continue;
            uint32_t dq = quantDepth(s2[i].depth, cam.nearZ, cam.farZ, depthBits);
            for (int ty = rect[i * 4 + 1]; ty < rect[i * 4 + 3]; ++ty)
                for (int tx = rect[i * 4 + 0]; tx < rect[i * 4 + 2]; ++tx) {
                    uint32_t tile = uint32_t(ty * tilesX + tx);
                    if (cull && zFront[i] > tileMax[tile]) continue;
                    if (useMask && !tileOn[tile]) continue;
                    if (off >= numInst) goto next;
                    keyval[off] = (uint64_t((tile << depthBits) | dq) << 32) | off;
                    instG[off] = uint32_t(i);
                    ++off;
                }
        next:;
        }
        std::sort(keyval.begin(), keyval.end());           // = stable radix sort on (key, instance id)
        sortedInst.resize(numInst);
        std::fill(rangeB.begin(), rangeB.end(), 0u);
        std::fill(rangeE.begin(), rangeE.end(), 0u);
        for (uint32_t i = 0; i < numInst; ++i) {
            sortedInst[i] = uint32_t(keyval[i] & 0xffffffffu);
            uint32_t tile = uint32_t(keyval[i] >> 32) >> depthBits;
            if (i == 0 || (uint32_t(keyval[i - 1] >> 32) >> depthBits) != tile) rangeB[tile] = i;
            rangeE[tile] = i + 1;
        }
        work.instances = numInst;
        work.perTile.assign(numTiles, 0);
        for (int t = 0; t < numTiles; ++t) work.perTile[t] = int(rangeE[t] - rangeB[t]);

        double fwdSlots = 0;
#pragma omp parallel for schedule(dynamic, 4) reduction(+ : fwdSlots)
        for (int tile = 0; tile < numTiles; ++tile) {
            int tx = tile % tilesX, ty = tile / tilesX;
            uint32_t b0 = rangeB[tile], b1 = std::min(rangeE[tile], rangeB[tile] + uint32_t(std::max(maxTileInst, 256)));
            uint32_t maxDone = 0;
            bool allDone = true;
            for (int ly = 0; ly < 16; ++ly)
                for (int lx = 0; lx < 16; ++lx) {
                    int px = tx * 16 + lx, py = ty * 16 + ly;
                    if (px >= W || py >= H) continue;
                    float T = 1.0f, cr = 0, cg = 0, cb = 0, dep = 0;
                    uint32_t lst = 0;
                    bool done = false;
                    uint32_t doneAt = b1;
                    for (uint32_t k = b0; k < b1; ++k) {
                        const SMSplat2D& s = s2[instG[sortedInst[k]]];
                        float dx = s.mx - float(px), dy = s.my - float(py);
                        float power = -0.5f * (s.A * dx * dx + s.C * dy * dy) - s.B * dx * dy;
                        if (power > 0.0f) continue;
                        float alpha = min(0.99f, s.opacity * exp(power));
                        if (alpha < (1.0f / 255.0f)) continue;
                        float testT = T * (1.0f - alpha);
                        if (testT < 0.0001f) { done = true; doneAt = k; break; }
                        float w = alpha * T;
                        const float* gc = &colV[size_t(instG[sortedInst[k]]) * 3];
                        cr += gc[0] * w; cg += gc[1] * w; cb += gc[2] * w;
                        dep += s.depth * w;
                        T = testT;
                        lst = k + 1;
                    }
                    if (!done) allDone = false;
                    else maxDone = std::max(maxDone, doneAt - b0);
                    size_t pix = size_t(py) * W + px;
                    outC[pix * 4 + 0] = cr; outC[pix * 4 + 1] = cg; outC[pix * 4 + 2] = cb; outC[pix * 4 + 3] = 1.0f - T;
                    outD[pix] = dep;
                    finalT[pix] = T;
                    last[pix] = lst;
                }
            uint32_t tot = b1 - b0;
            uint32_t processed = tot;
            if (allDone && tot > 0) processed = std::min(tot, (maxDone / 256 + 1) * 256);
            fwdSlots += double(processed) * 256.0;
        }
        work.fwdSlots = fwdSlots;
    }

    // compute_loss (training resolution). Returns per-tile mean L1 in tileErrOut (if given).
    struct Loss { double l1 = 0, sq = 0, dl1 = 0, dcnt = 0, alpha = 0, covSq = 0, covCnt = 0, covDep = 0, covDCnt = 0, pix = 0, ssim = 0;
                  double gea[3] = {0, 0, 0}, geb[3] = {0, 0, 0}; };
    float bg[3] = {0, 0, 0};             // background colour of the training render (0 = black)
    Loss loss(const Keyframe& kf, const Settings& cfg, bool useMask, std::vector<float>* tileErrOut) {
        Loss L;
        float inv = 1.0f / float(W * H);
        std::vector<double> te(numTiles, 0.0), tc(numTiles, 0.0);
        // exposure compensation: the photo is compared with exp(ea) * render + eb (render composited over bg)
        float eg[3] = {1, 1, 1}, eo[3] = {0, 0, 0};
        if (cfg.exposure) for (int k = 0; k < 3; ++k) { eg[k] = expf(kf.ea[k]); eo[k] = kf.eb[k]; }
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                size_t pix = size_t(y) * W + x;
                int tile = (y / 16) * tilesX + (x / 16);
                if (useMask && !tileOn[tile]) {
                    dLdP[pix * 4 + 0] = dLdP[pix * 4 + 1] = dLdP[pix * 4 + 2] = dLdP[pix * 4 + 3] = 0;
                    continue;
                }
                const float* c = &outC[pix * 4];
                const float* t = &kf.color[pix * 3];
                float td = kf.depth[pix];
                float Tf = 1.0f - c[3];
                // gradient against render + T * background, statistics against the black background
                float bx = eg[0] * c[0] + eo[0] + Tf * bg[0] - t[0], by = eg[1] * c[1] + eo[1] + Tf * bg[1] - t[1],
                      bz = eg[2] * c[2] + eo[2] + Tf * bg[2] - t[2];
                float ex = eg[0] * c[0] + eo[0] - t[0], ey = eg[1] * c[1] + eo[1] - t[1], ez = eg[2] * c[2] + eo[2] - t[2];
                float w = (!(td > 0.0f) && c[3] < 0.3f) ? cfg.noDepthColorWeight : 1.0f;
                float s = cfg.colorWeight * kf.colorW * w * inv * (1.0f / 3.0f) * (1.0f - cfg.ssimWeight);
                auto sgn = [](float v) { return v > 0 ? 1.0f : (v < 0 ? -1.0f : 0.0f); };
                // chain rule through the gain (backward() then uses bg / gain for the background term)
                dLdP[pix * 4 + 0] = s * sgn(bx) * eg[0];
                dLdP[pix * 4 + 1] = s * sgn(by) * eg[1];
                dLdP[pix * 4 + 2] = s * sgn(bz) * eg[2];
                dLdP[pix * 4 + 3] = 0;
                if (cfg.exposure) {
                    float sg[3] = {sgn(bx), sgn(by), sgn(bz)};
                    for (int k = 0; k < 3; ++k) { L.gea[k] += s * sg[k] * eg[k] * c[k]; L.geb[k] += s * sg[k]; }
                }
                float l1 = fabs(ex) + fabs(ey) + fabs(ez);
                float sq = ex * ex + ey * ey + ez * ez;
                L.l1 += l1; L.sq += sq; L.alpha += c[3]; L.pix += 1;
                te[tile] += l1 / 3.0; tc[tile] += 1;
                if (c[3] > 0.5f) { L.covSq += sq; L.covCnt += 1; }
                if (td > 0.0f) {
                    float e = outD[pix] - td;
                    float dc = kf.depthConf.empty() ? 1.0f : kf.depthConf[pix];
                    dLdP[pix * 4 + 3] = cfg.depthWeight * dc * inv * sgn(e);
                    L.dl1 += fabs(e); L.dcnt += 1;
                    if (c[3] > 0.5f) { L.covDep += fabs(outD[pix] / c[3] - td); L.covDCnt += 1; }
                }
            }
        if (tileErrOut) {
            tileErrOut->resize(numTiles);
            for (int t = 0; t < numTiles; ++t)
                if (tc[t] > 0) (*tileErrOut)[t] = float(te[t] / tc[t]);
        }
        if (cfg.ssimWeight > 0) {
            // D-SSIM (= ssim_forward / ssim_backward): X = render composited over the training background,
            // or the target itself where the tile is masked out (not rendered this iteration)
            size_t n = size_t(W) * H;
            std::vector<float> X(n), Y(n), g(n);
            double ssimSum = 0;
            for (int ch = 0; ch < 3; ++ch) {
                for (size_t pix = 0; pix < n; ++pix) {
                    int x = int(pix % W), y = int(pix / W);
                    int tile = (y / 16) * tilesX + (x / 16);
                    float t = kf.color[pix * 3 + ch];
                    Y[pix] = t;
                    X[pix] = (useMask && !tileOn[tile]) ? t : outC[pix * 4 + ch] + (1.0f - outC[pix * 4 + 3]) * bg[ch];
                }
                ssimSum += ssim::forwardBackward(X.data(), Y.data(), W, H, g.data());
                for (size_t pix = 0; pix < n; ++pix) {
                    int x = int(pix % W), y = int(pix / W);
                    int tile = (y / 16) * tilesX + (x / 16);
                    if (useMask && !tileOn[tile]) continue;
                    float td = kf.depth[pix];
                    float w = (!(td > 0.0f) && outC[pix * 4 + 3] < 0.3f) ? cfg.noDepthColorWeight : 1.0f;
                    dLdP[pix * 4 + ch] += -cfg.ssimWeight * cfg.colorWeight * kf.colorW * w * (1.0f / 3.0f) * g[pix];
                }
            }
            L.ssim = ssimSum / 3.0;
        }
        return L;
    }

    // render_backward: one gradient record (10 floats) per tile instance
    void backward(const std::vector<Gauss>& G) {
        instGrad.assign(size_t(numInst) * 10, 0.0f);
        double bwdSlots = 0, bwdActive = 0;
#pragma omp parallel for schedule(dynamic, 4) reduction(+ : bwdSlots, bwdActive)
        for (int tile = 0; tile < numTiles; ++tile) {
            int tx = tile % tilesX, ty = tile / tilesX;
            uint32_t b0 = rangeB[tile];
            uint32_t maxLast = 0;
            for (int ly = 0; ly < 16; ++ly)
                for (int lx = 0; lx < 16; ++lx) {
                    int px = tx * 16 + lx, py = ty * 16 + ly;
                    if (px < W && py < H) maxLast = std::max(maxLast, last[size_t(py) * W + px]);
                }
            if (maxLast <= b0) continue;
            uint32_t total = maxLast - b0;
            bwdSlots += double(total) * 8.0;
            // per SIMD-group activity: 8 groups of 32 pixels (rows 2k, 2k+1 of the tile)
            std::vector<uint8_t> act(size_t(total) * 8, 0);
            for (int ly = 0; ly < 16; ++ly)
                for (int lx = 0; lx < 16; ++lx) {
                    int px = tx * 16 + lx, py = ty * 16 + ly;
                    if (px >= W || py >= H) continue;
                    size_t pix = size_t(py) * W + px;
                    uint32_t lst = last[pix];
                    if (lst <= b0) continue;
                    int sg = (ly * 16 + lx) / 32;
                    float T = finalT[pix];
                    const float* dP = &dLdP[pix * 4];
                    float bgDot = (bg[0] * dP[0] + bg[1] * dP[1] + bg[2] * dP[2]) * finalT[pix];
                    float accR = 0, accG = 0, accB = 0, accD = 0;
                    float lastAlpha = 0, lastR = 0, lastG = 0, lastB = 0, lastDepth = 0;
                    for (uint32_t k = lst; k-- > b0;) {
                        uint32_t u = sortedInst[k];
                        uint32_t gi = instG[u];
                        const SMSplat2D& s = s2[gi];
                        float dx = s.mx - float(px), dy = s.my - float(py);
                        float power = -0.5f * (s.A * dx * dx + s.C * dy * dy) - s.B * dx * dy;
                        if (power > 0.0f) continue;
                        float Gv = exp(power);
                        float alpha = min(0.99f, s.opacity * Gv);
                        if (alpha < (1.0f / 255.0f)) continue;
                        const float* gc = &colV[size_t(gi) * 3];
                        T = T / (1.0f - alpha);
                        float w = alpha * T;
                        accR = lastAlpha * lastR + (1.0f - lastAlpha) * accR;
                        accG = lastAlpha * lastG + (1.0f - lastAlpha) * accG;
                        accB = lastAlpha * lastB + (1.0f - lastAlpha) * accB;
                        accD = lastAlpha * lastDepth + (1.0f - lastAlpha) * accD;
                        lastAlpha = alpha;
                        lastR = gc[0]; lastG = gc[1]; lastB = gc[2]; lastDepth = s.depth;
                        act[size_t(k - b0) * 8 + sg] = 1;
                        if (frozenFlag[gi]) continue;     // gradient not needed (T chain above still updated)
                        float dLdAlpha = ((gc[0] - accR) * dP[0] + (gc[1] - accG) * dP[1] + (gc[2] - accB) * dP[2] +
                                          (s.depth - accD) * dP[3]) * T - bgDot / (1.0f - alpha);
                        float dLdG = s.opacity * dLdAlpha;
                        float gdx = Gv * dx, gdy = Gv * dy;
                        float* r = &instGrad[size_t(u) * 10];
                        r[0] += dLdG * (-gdx * s.A - gdy * s.B);
                        r[1] += dLdG * (-gdy * s.C - gdx * s.B);
                        r[2] += -0.5f * gdx * dx * dLdG;
                        r[3] += -gdx * dy * dLdG;
                        r[4] += -0.5f * gdy * dy * dLdG;
                        r[5] += Gv * dLdAlpha;
                        r[6] += w * dP[0];
                        r[7] += w * dP[1];
                        r[8] += w * dP[2];
                        r[9] += w * dP[3];
                    }
                }
            double a = 0;
            for (size_t k = 0; k < act.size(); ++k) {
                uint32_t gi = instG[sortedInst[b0 + k / 8]];
                if (act[k] && !frozenFlag[gi]) a += 1;
            }
            bwdActive += a;
        }
        work.bwdSlots = bwdSlots;
        work.bwdActive = bwdActive;
    }
};

// ---------------------------------------------------------------- Adam (= backward_adam)

struct AdamP { float lr[14]; float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-15f, minLS = log(0.0005f), maxLS = log(1.0f); };

static AdamP adamParams(const Settings& c) {
    AdamP a;
    float l[14] = {c.lrPos, c.lrPos, c.lrPos, c.lrScale, c.lrScale, c.lrScale, c.lrRot, c.lrRot, c.lrRot, c.lrRot,
                   c.lrOpacity, c.lrColor, c.lrColor, c.lrColor};
    memcpy(a.lr, l, sizeof(l));
    return a;
}

static inline bool finite(float x) { return std::isfinite(x); }

// returns number of updated Gaussians
// dL/d(camera-side update) for p_c' = p_c + w x p_c + v: dL/dv = sum dL/dp_c, dL/dw = sum p_c x dL/dp_c,
// with dL/dp_c = W dL/dmu (the rotation's effect on the projected covariance is ignored).
static void poseGradient(const std::vector<Gauss>& G, const Raster& r, const Cam& cam, double out[6]) {
    double gw0 = 0, gw1 = 0, gw2 = 0, gv0 = 0, gv1 = 0, gv2 = 0;
#pragma omp parallel for schedule(static) reduction(+ : gw0, gw1, gw2, gv0, gv1, gv2)
    for (long i = 0; i < long(G.size()); ++i) {
        uint32_t cnt = r.touched[i];
        if (!cnt) continue;
        uint32_t b = r.offset[i];
        uint32_t e = std::min<uint32_t>(b + cnt, r.numInst);
        if (b >= e) continue;
        float g2[10] = {0};
        for (uint32_t u = b; u < e; ++u)
            for (int k = 0; k < 10; ++k) g2[k] += r.instGrad[size_t(u) * 10 + k];
        const Gauss& p = G[i];
        SMGaussGrad g = sm_gaussian_backward(p.px, p.py, p.pz, p.lsx, p.lsy, p.lsz, p.qw, p.qx, p.qy, p.qz, p.op,
                                             cam.W, cam.tw[0], cam.tw[1], cam.tw[2], cam.fx, cam.fy, cam.limX, cam.limY,
                                             g2[0], g2[1], g2[2], g2[3], g2[4], g2[5], g2[6], g2[7], g2[8], g2[9]);
        if (!finite(g.dpx + g.dpy + g.dpz)) continue;
        const SMMat3& W = cam.W;
        double pc0 = W.m00 * p.px + W.m01 * p.py + W.m02 * p.pz + cam.tw[0];
        double pc1 = W.m10 * p.px + W.m11 * p.py + W.m12 * p.pz + cam.tw[1];
        double pc2 = W.m20 * p.px + W.m21 * p.py + W.m22 * p.pz + cam.tw[2];
        double gc0 = W.m00 * g.dpx + W.m01 * g.dpy + W.m02 * g.dpz;
        double gc1 = W.m10 * g.dpx + W.m11 * g.dpy + W.m12 * g.dpz;
        double gc2 = W.m20 * g.dpx + W.m21 * g.dpy + W.m22 * g.dpz;
        gv0 += gc0; gv1 += gc1; gv2 += gc2;
        gw0 += pc1 * gc2 - pc2 * gc1; gw1 += pc2 * gc0 - pc0 * gc2; gw2 += pc0 * gc1 - pc1 * gc0;
    }
    out[0] = gw0; out[1] = gw1; out[2] = gw2; out[3] = gv0; out[4] = gv1; out[5] = gv2;
}

// One Adam step on the camera-side update; w2c <- [R(w) | v] * w2c
static void poseStep(Mat4& w2c, double pm[6], double pv[6], int& pstep, const double g[6], float lrT, float lrR) {
    pstep++;
    const double b1 = 0.9, b2 = 0.999;
    double d[6];
    for (int k = 0; k < 6; ++k) {
        pm[k] = b1 * pm[k] + (1 - b1) * g[k];
        pv[k] = b2 * pv[k] + (1 - b2) * g[k] * g[k];
        double mh = pm[k] / (1 - pow(b1, pstep)), vh = pv[k] / (1 - pow(b2, pstep));
        d[k] = -(k < 3 ? lrR : lrT) * mh / (sqrt(vh) + 1e-12);
    }
    double th = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    if (th > 1e-15) {
        double kx = d[0] / th, ky = d[1] / th, kz = d[2] / th, c = cos(th), sn = sin(th), t = 1 - c;
        R[0] = c + kx * kx * t;      R[1] = kx * ky * t - kz * sn; R[2] = kx * kz * t + ky * sn;
        R[3] = ky * kx * t + kz * sn; R[4] = c + ky * ky * t;      R[5] = ky * kz * t - kx * sn;
        R[6] = kz * kx * t - ky * sn; R[7] = kz * ky * t + kx * sn; R[8] = c + kz * kz * t;
    }
    Mat4 out = w2c;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 4; ++j)
            out.m[i * 4 + j] = R[i * 3 + 0] * w2c.m[0 * 4 + j] + R[i * 3 + 1] * w2c.m[1 * 4 + j] + R[i * 3 + 2] * w2c.m[2 * 4 + j];
        out.m[i * 4 + 3] += d[3 + i];
    }
    w2c = out;
}

static const std::vector<uint8_t>* gTag = nullptr;      // --detail-planar: which Gaussians are detail seeds
static int adamStep(std::vector<Gauss>& G, std::vector<Gauss>& M, std::vector<Gauss>& V, const Raster& r, const Cam& cam,
                    const AdamP& ap, std::vector<uint16_t>* stab, const std::vector<float>* tileErr, const Settings& cfg,
                    std::vector<float>* gradAcc = nullptr, std::vector<uint16_t>* gradCnt = nullptr) {
    int updated = 0;
#pragma omp parallel for schedule(static) reduction(+ : updated)
    for (long i = 0; i < long(G.size()); ++i) {
        uint32_t cnt = r.touched[i];
        if (!cnt) continue;
        uint32_t b = r.offset[i];
        uint32_t e = std::min<uint32_t>(b + cnt, r.numInst);
        if (b >= e) continue;
        if (stab && tileErr) {
            // RTG-style stability: count updates without large error around the Gaussian's centre
            const SMSplat2D& s = r.s2[i];
            int tx = clampi(int(s.mx / 16.0f), 0, r.tilesX - 1), ty = clampi(int(s.my / 16.0f), 0, r.tilesY - 1);
            float err = (*tileErr)[ty * r.tilesX + tx];
            uint16_t& st = (*stab)[i];
            if (err > cfg.freezeErr) st = 0;
            else if (st < 65535) st++;
            if (r.frozenFlag[i] && st > 0) continue;        // frozen and still fine: no update
        }
        float g2[10] = {0};
        for (uint32_t u = b; u < e; ++u)
            for (int k = 0; k < 10; ++k) g2[k] += r.instGrad[size_t(u) * 10 + k];
        if (gradAcc && size_t(i) < gradAcc->size()) {
            if (cfg.adcAbs) {        // AbsGS at tile granularity: per-tile partial gradients cannot cancel
                float a = 0;
                for (uint32_t u = b; u < e; ++u) {
                    float gx = r.instGrad[size_t(u) * 10 + 0], gy = r.instGrad[size_t(u) * 10 + 1];
                    a += sqrt(gx * gx + gy * gy);
                }
                (*gradAcc)[i] += a;
            } else
            (*gradAcc)[i] += sqrt(g2[0] * g2[0] + g2[1] * g2[1]);
            if ((*gradCnt)[i] < 65535) (*gradCnt)[i]++;
        }
        Gauss& p = G[i];
        SMGaussGrad g = sm_gaussian_backward(p.px, p.py, p.pz, p.lsx, p.lsy, p.lsz, p.qw, p.qx, p.qy, p.qz, p.op,
                                             cam.W, cam.tw[0], cam.tw[1], cam.tw[2], cam.fx, cam.fy, cam.limX, cam.limY,
                                             g2[0], g2[1], g2[2], g2[3], g2[4], g2[5], g2[6], g2[7], g2[8], g2[9]);
        float pv[14] = {p.px, p.py, p.pz, p.lsx, p.lsy, p.lsz, p.qw, p.qx, p.qy, p.qz, p.op, p.r, p.g, p.b};
        float gv[14] = {g.dpx, g.dpy, g.dpz, g.dlsx, g.dlsy, g.dlsz, g.dqw, g.dqx, g.dqy, g.dqz, g.dOpacityLogit, g.dr, g.dg, g.db};
        float cs = 0;
        for (int k = 0; k < 14; ++k) cs += gv[k];
        if (!finite(cs)) continue;
        bool planar = cfg.detailPlanar && gTag && size_t(i) < gTag->size() && ((*gTag)[i] & (1 << 6));   // TAG_DETAIL
        float nrm[3] = {0, 0, 1};
        if (planar) {   // surface normal = the Gaussian's local z axis; drop the normal component of the position gradient
            float qw = p.qw, qx = p.qx, qy = p.qy, qz = p.qz;
            float qn = sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
            if (qn > 1e-9f) { qw /= qn; qx /= qn; qy /= qn; qz /= qn; }
            nrm[0] = 2 * (qx * qz + qw * qy); nrm[1] = 2 * (qy * qz - qw * qx); nrm[2] = 1 - 2 * (qx * qx + qy * qy);
            float d = gv[0] * nrm[0] + gv[1] * nrm[1] + gv[2] * nrm[2];
            for (int k = 0; k < 3; ++k) gv[k] -= d * nrm[k];
        }
        Gauss& m = M[i];
        Gauss& v = V[i];
        if (gSh.deg > 0 && gSh.c.size() >= (size_t(i) + 1) * size_t(gSh.K()) * 3) {
            // view colour = DC + sum Y_k f_k (clamped to [0, 1] in forward): no gradient through a clamped channel;
            // dL/df_k = dL/dc * Y_k; Adam on the coefficients with the Gaussian's step count
            float cc[3], c3[3];
            camCentre(cam.W, cam.tw, cc);
            shColour(p, size_t(i), cc, c3);
            for (int k = 0; k < 3; ++k) if (c3[k] < 0.0f || c3[k] > 1.0f) gv[11 + k] = 0.0f;
            float d[3] = {p.px - cc[0], p.py - cc[1], p.pz - cc[2]};
            float l = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            if (l > 1e-9f) {
                for (int k = 0; k < 3; ++k) d[k] /= l;
                float Y[8];
                shBasis(gSh.deg, d, Y);
                int K = gSh.K();
                float st = v.cw + 1.0f;
                float b1c = 1.0f - pow(ap.beta1, st), b2c = 1.0f - pow(ap.beta2, st);
                float* f = &gSh.c[size_t(i) * K * 3];
                float* fm = &gSh.m[size_t(i) * K * 3];
                float* fv = &gSh.v[size_t(i) * K * 3];
                for (int k = 0; k < K; ++k)
                    for (int ch = 0; ch < 3; ++ch) {
                        float gr = gv[11 + ch] * Y[k];
                        int q = k * 3 + ch;
                        fm[q] = ap.beta1 * fm[q] + (1.0f - ap.beta1) * gr;
                        fv[q] = ap.beta2 * fv[q] + (1.0f - ap.beta2) * gr * gr;
                        f[q] = clampf(f[q] - gSh.lr * (fm[q] / b1c) / (sqrt(fv[q] / b2c) + ap.eps), -1.0f, 1.0f);
                    }
            }
        }
        float mv[14] = {m.px, m.py, m.pz, m.lsx, m.lsy, m.lsz, m.qw, m.qx, m.qy, m.qz, m.op, m.r, m.g, m.b};
        float vv[14] = {v.px, v.py, v.pz, v.lsx, v.lsy, v.lsz, v.qw, v.qx, v.qy, v.qz, v.op, v.r, v.g, v.b};
        float step = v.cw + 1.0f;
        float bc1 = 1.0f - pow(ap.beta1, step), bc2 = 1.0f - pow(ap.beta2, step);
        float dec = 1.0f;
        if (cfg.lrDecaySteps > 0) dec = powf(cfg.lrDecayFloor, min(step, float(cfg.lrDecaySteps)) / float(cfg.lrDecaySteps));
        for (int k = 0; k < 14; ++k) {
            mv[k] = ap.beta1 * mv[k] + (1.0f - ap.beta1) * gv[k];
            vv[k] = ap.beta2 * vv[k] + (1.0f - ap.beta2) * gv[k] * gv[k];
            pv[k] -= (k < 6 ? dec : 1.0f) * ap.lr[k] * (mv[k] / bc1) / (sqrt(vv[k] / bc2) + ap.eps);
        }
        for (int k = 3; k < 6; ++k) pv[k] = clampf(pv[k], ap.minLS, ap.maxLS);
        if (planar) pv[5] = min(pv[5], min(pv[3], pv[4]) + log(cfg.normalFlatten));      // stays a thin disk
        pv[10] = clampf(pv[10], -12.0f, 12.0f);
        for (int k = 11; k < 14; ++k) pv[k] = clampf(pv[k], 0.0f, 1.0f);
        float qn = sqrt(pv[6] * pv[6] + pv[7] * pv[7] + pv[8] * pv[8] + pv[9] * pv[9]);
        if (qn < 0.5f || qn > 2.0f) {
            float inv = qn > 1e-6f ? 1.0f / qn : 0.0f;
            if (inv == 0.0f) { pv[6] = 1; pv[7] = pv[8] = pv[9] = 0; }
            else for (int k = 6; k < 10; ++k) pv[k] *= inv;
        }
        p.px = pv[0]; p.py = pv[1]; p.pz = pv[2]; p.lsx = pv[3]; p.lsy = pv[4]; p.lsz = pv[5];
        p.qw = pv[6]; p.qx = pv[7]; p.qy = pv[8]; p.qz = pv[9]; p.op = pv[10]; p.r = pv[11]; p.g = pv[12]; p.b = pv[13];
        m.px = mv[0]; m.py = mv[1]; m.pz = mv[2]; m.lsx = mv[3]; m.lsy = mv[4]; m.lsz = mv[5];
        m.qw = mv[6]; m.qx = mv[7]; m.qy = mv[8]; m.qz = mv[9]; m.op = mv[10]; m.r = mv[11]; m.g = mv[12]; m.b = mv[13];
        v.px = vv[0]; v.py = vv[1]; v.pz = vv[2]; v.lsx = vv[3]; v.lsy = vv[4]; v.lsz = vv[5];
        v.qw = vv[6]; v.qx = vv[7]; v.qy = vv[8]; v.qz = vv[9]; v.op = vv[10]; v.r = vv[11]; v.g = vv[12]; v.b = vv[13];
        v.cw = step;
        updated += 1;
    }
    return updated;
}

// ---------------------------------------------------------------- frame-to-model ICP (= icp_accumulate)

// Point-to-plane ICP with projective association: LiDAR points of the new keyframe (training resolution)
// against the current map rendered at the ARKit pose (alpha-normalised depth, normals from its gradient).
// Returns the camera-frame correction T (p_map = R p_lidar + t); corrected camToWorld = camToWorld_arkit * T.
struct IcpResult { bool applied = false; int sources = 0, inliers0 = 0, inliers1 = 0, rank = 0; double rms0 = 0, rms1 = 0, transMm = 0, rotDeg = 0; };

struct V3 { double x, y, z; };
static inline V3 v3sub(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline double v3dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V3 v3cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }

// Symmetric 6x6 eigen decomposition (cyclic Jacobi). A is destroyed; eigenvalues in w, eigenvectors in columns of V.
static void jacobi6(double A[36], double w[6], double V[36]) {
    for (int i = 0; i < 36; ++i) V[i] = (i % 7 == 0) ? 1.0 : 0.0;
    for (int sweep = 0; sweep < 30; ++sweep) {
        double off = 0;
        for (int p = 0; p < 6; ++p) for (int q = p + 1; q < 6; ++q) off += A[p * 6 + q] * A[p * 6 + q];
        if (off < 1e-24) break;
        for (int p = 0; p < 6; ++p)
            for (int q = p + 1; q < 6; ++q) {
                double apq = A[p * 6 + q];
                if (fabs(apq) < 1e-300) continue;
                double theta = (A[q * 6 + q] - A[p * 6 + p]) / (2 * apq);
                double t = (theta >= 0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1));
                double c = 1 / sqrt(t * t + 1), s = t * c;
                for (int k = 0; k < 6; ++k) {
                    double akp = A[k * 6 + p], akq = A[k * 6 + q];
                    A[k * 6 + p] = c * akp - s * akq;
                    A[k * 6 + q] = s * akp + c * akq;
                }
                for (int k = 0; k < 6; ++k) {
                    double apk = A[p * 6 + k], aqk = A[q * 6 + k];
                    A[p * 6 + k] = c * apk - s * aqk;
                    A[q * 6 + k] = s * apk + c * aqk;
                }
                for (int k = 0; k < 6; ++k) {
                    double vkp = V[k * 6 + p], vkq = V[k * 6 + q];
                    V[k * 6 + p] = c * vkp - s * vkq;
                    V[k * 6 + q] = s * vkp + c * vkq;
                }
            }
    }
    for (int i = 0; i < 6; ++i) w[i] = A[i * 6 + i];
}

// Gauss-Newton step restricted to well-constrained directions ("solution remapping"): rotation is scaled
// by the scene depth so both blocks are in metres; directions whose curvature is below `rel` x the largest
// (sliding along a wall or floor) are left untouched instead of drifting.
static void constrainedStep(const double H[36], const double b[6], double depth, double rel, double d[6], int* rank) {
    double Hs[36], bs[6], w[6], V[36];
    double s[6] = {1 / depth, 1 / depth, 1 / depth, 1, 1, 1};     // x = diag(s) x', rotation x' in metres at `depth`
    for (int i = 0; i < 6; ++i) {
        bs[i] = b[i] * s[i];
        for (int j = 0; j < 6; ++j) Hs[i * 6 + j] = H[i * 6 + j] * s[i] * s[j];
    }
    jacobi6(Hs, w, V);
    double wmax = 0;
    for (double x : w) wmax = std::max(wmax, x);
    double xs[6] = {0, 0, 0, 0, 0, 0};
    int r = 0;
    for (int e = 0; e < 6; ++e) {
        if (!(w[e] > rel * wmax) || w[e] <= 0) continue;
        r++;
        double proj = 0;
        for (int k = 0; k < 6; ++k) proj += V[k * 6 + e] * bs[k];
        for (int k = 0; k < 6; ++k) xs[k] += V[k * 6 + e] * proj / w[e];
    }
    for (int i = 0; i < 6; ++i) d[i] = xs[i] * s[i];
    if (rank) *rank = r;
}

static IcpResult icpAlign(const Settings& cfg, const std::vector<float>& outC, const std::vector<float>& outD,
                          const Keyframe& kf, double Rout[9], double tout[3]) {
    IcpResult res;
    int W = cfg.trainW, H = cfg.trainH;
    double fx = kf.K.fx, fy = kf.K.fy, cx = kf.K.cx, cy = kf.K.cy;
    auto surf = [&](int x, int y) -> double {
        size_t p = size_t(y) * W + x;
        float a = outC[p * 4 + 3];
        return a > 0.7f ? double(outD[p]) / a : 0.0;
    };
    auto unp = [&](double u, double v, double d) { return V3{(u - cx) / fx * d, (v - cy) / fy * d, d}; };
    std::vector<V3> Q(size_t(W) * H), N(size_t(W) * H);
    std::vector<uint8_t> ok(size_t(W) * H, 0);
    for (int y = 1; y < H - 1; ++y)
        for (int x = 1; x < W - 1; ++x) {
            double s0 = surf(x, y), sr = surf(x + 1, y), sl = surf(x - 1, y), sd = surf(x, y + 1), su = surf(x, y - 1);
            if (!(s0 > 0 && sr > 0 && sl > 0 && sd > 0 && su > 0)) continue;
            if (fabs(sr - sl) > 0.06 * s0 || fabs(sd - su) > 0.06 * s0) continue;     // depth edge
            V3 dx = v3sub(unp(x + 1, y, sr), unp(x - 1, y, sl)), dy = v3sub(unp(x, y + 1, sd), unp(x, y - 1, su));
            V3 n = v3cross(dx, dy);
            double ln = sqrt(v3dot(n, n));
            if (ln < 1e-12) continue;
            n = {n.x / ln, n.y / ln, n.z / ln};
            size_t i = size_t(y) * W + x;
            Q[i] = unp(x, y, s0); N[i] = n; ok[i] = 1;
        }
    int step = std::max(1, int(std::sqrt(double(W) * H / 20000.0)));
    std::vector<V3> S;
    for (int y = 0; y < H; y += step)
        for (int x = 0; x < W; x += step) {
            float d = kf.depth[size_t(y) * W + x];
            if (d > 0) S.push_back(unp(x, y, d));
        }
    res.sources = int(S.size());
    double R[9], t[3];
    std::copy(Rout, Rout + 9, R);           // initial guess (identity or the previous keyframe's correction)
    std::copy(tout, tout + 3, t);
    std::vector<double> zs;
    for (const V3& p : S) zs.push_back(p.z);
    double depth = 0.8;
    if (!zs.empty()) { std::nth_element(zs.begin(), zs.begin() + zs.size() / 2, zs.end()); depth = std::max(0.3, zs[zs.size() / 2]); }
    auto evaluate = [&](double tau, double Hm[36], double b[6], double* rms, int* inl) {
        double rsum = 0;
        int n = 0;
        if (Hm) { std::fill(Hm, Hm + 36, 0.0); std::fill(b, b + 6, 0.0); }
        for (const V3& p : S) {
            V3 q2 = {R[0] * p.x + R[1] * p.y + R[2] * p.z + t[0], R[3] * p.x + R[4] * p.y + R[5] * p.z + t[1],
                     R[6] * p.x + R[7] * p.y + R[8] * p.z + t[2]};
            if (q2.z < 0.05) continue;
            int u = int(std::floor(fx * q2.x / q2.z + cx + 0.5)), v = int(std::floor(fy * q2.y / q2.z + cy + 0.5));
            if (u < 1 || v < 1 || u >= W - 1 || v >= H - 1) continue;
            size_t i = size_t(v) * W + u;
            if (!ok[i]) continue;
            double r = v3dot(v3sub(q2, Q[i]), N[i]);
            if (fabs(r) > tau || fabs(q2.z - Q[i].z) > 0.1 * Q[i].z) continue;
            rsum += r * r;
            n++;
            if (Hm) {
                double w = fabs(r) < 0.01 ? 1.0 : 0.01 / fabs(r);         // Huber, 1 cm
                V3 a = v3cross(q2, N[i]);
                double J[6] = {a.x, a.y, a.z, N[i].x, N[i].y, N[i].z};
                for (int k = 0; k < 6; ++k) {
                    b[k] -= w * J[k] * r;
                    for (int l = 0; l < 6; ++l) Hm[k * 6 + l] += w * J[k] * J[l];
                }
            }
        }
        *rms = n > 0 ? sqrt(rsum / n) : 0;
        *inl = n;
    };
    double Hm[36], b[6];
    evaluate(0.02, nullptr, nullptr, &res.rms0, &res.inliers0);
    for (int it = 0; it < cfg.icpIterations; ++it) {
        double tau = it < 2 ? 0.05 : (it < 5 ? 0.03 : 0.02);
        double rms;
        int n;
        evaluate(tau, Hm, b, &rms, &n);
        if (n < cfg.icpMinInliers) return res;
        double d[6];
        int rank = 0;
        constrainedStep(Hm, b, depth, 0.02, d, &rank);
        res.rank = rank;
        double th = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        double Rd[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        if (th > 1e-15) {
            double kx = d[0] / th, ky = d[1] / th, kz = d[2] / th, c = cos(th), sn = sin(th), cc = 1 - c;
            Rd[0] = c + kx * kx * cc;      Rd[1] = kx * ky * cc - kz * sn; Rd[2] = kx * kz * cc + ky * sn;
            Rd[3] = ky * kx * cc + kz * sn; Rd[4] = c + ky * ky * cc;      Rd[5] = ky * kz * cc - kx * sn;
            Rd[6] = kz * kx * cc - ky * sn; Rd[7] = kz * ky * cc + kx * sn; Rd[8] = c + kz * kz * cc;
        }
        double R2[9], t2[3];
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) R2[i * 3 + j] = Rd[i * 3] * R[j] + Rd[i * 3 + 1] * R[3 + j] + Rd[i * 3 + 2] * R[6 + j];
            t2[i] = Rd[i * 3] * t[0] + Rd[i * 3 + 1] * t[1] + Rd[i * 3 + 2] * t[2] + d[3 + i];
        }
        std::copy(R2, R2 + 9, R);
        std::copy(t2, t2 + 3, t);
    }
    evaluate(0.02, nullptr, nullptr, &res.rms1, &res.inliers1);
    res.transMm = sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]) * 1000.0;
    res.rotDeg = acos(std::max(-1.0, std::min(1.0, (R[0] + R[4] + R[8] - 1) / 2))) * 180.0 / M_PI;
    // accept only a clear improvement within plausible bounds
    bool better = res.inliers1 > 1.01 * res.inliers0 || res.rms1 < 0.97 * res.rms0;
    res.applied = res.inliers1 >= cfg.icpMinInliers && res.inliers1 >= res.inliers0 && better &&
                  res.transMm < cfg.icpMaxTrans * 1000.0 && res.rotDeg < cfg.icpMaxRot;
    std::copy(R, R + 9, Rout);
    std::copy(t, t + 3, tout);
    return res;
}

// Mean colour L1 of the map render against the keyframe image over well-covered pixels (alpha > 0.7):
// the photometric check that decides between the ARKit pose and an ICP-corrected pose.
static double coveredL1(const std::vector<float>& outC, const Keyframe& kf, int W, int H, int* count) {
    double s = 0;
    int n = 0;
    for (size_t p = 0; p < size_t(W) * H; ++p) {
        if (outC[p * 4 + 3] < 0.7f) continue;
        s += fabs(outC[p * 4] - kf.color[p * 3]) + fabs(outC[p * 4 + 1] - kf.color[p * 3 + 1]) + fabs(outC[p * 4 + 2] - kf.color[p * 3 + 2]);
        n++;
    }
    if (count) *count = n;
    return n > 0 ? s / (3.0 * n) : 1e9;
}

// ---------------------------------------------------------------- TSDF fusion (= tsdf_alloc / tsdf_integrate / tsdf_raycast / tsdf_carve)
// Voxel hashing (Niessner et al. 2013): 8^3-voxel blocks allocated around observed surfaces, projective TSDF
// with weighted running average (KinectFusion). The app keeps the same layout on the GPU: a 32-bit block key
// (10 bits per axis), an open-addressing hash, and (tsdf, weight) per voxel.
struct TSDF {
    float voxel = 0.02f, trunc = 0.06f, maxW = 64.0f;
    struct Block { float t[512]; float w[512]; };
    std::unordered_map<uint32_t, int> index;
    std::vector<Block> blocks;
    std::vector<int> bx, by, bz;
    static uint32_t key(int x, int y, int z) {
        return uint32_t(x + 512) | (uint32_t(y + 512) << 10) | (uint32_t(z + 512) << 20);
    }
    static bool inRange(int x, int y, int z) { return x >= -512 && x < 512 && y >= -512 && y < 512 && z >= -512 && z < 512; }
    int find(int x, int y, int z) const {
        if (!inRange(x, y, z)) return -1;
        auto it = index.find(key(x, y, z));
        return it == index.end() ? -1 : it->second;
    }
    int allocate(int x, int y, int z) {
        if (!inRange(x, y, z)) return -1;
        auto it = index.find(key(x, y, z));
        if (it != index.end()) return it->second;
        int id = int(blocks.size());
        index.emplace(key(x, y, z), id);
        blocks.emplace_back();
        Block& b = blocks.back();
        for (int i = 0; i < 512; ++i) { b.t[i] = 1.0f; b.w[i] = 0.0f; }
        bx.push_back(x); by.push_back(y); bz.push_back(z);
        return id;
    }
    // voxel (integer coordinates, centre at (i + 0.5) * voxel)
    bool voxelAt(int ix, int iy, int iz, float& t, float& w) const {
        int bxi = ix >> 3, byi = iy >> 3, bzi = iz >> 3;     // arithmetic shift = floor division for negatives
        int b = find(bxi, byi, bzi);
        if (b < 0) return false;
        int lx = ix & 7, ly = iy & 7, lz = iz & 7;
        int li = (lz * 8 + ly) * 8 + lx;
        t = blocks[b].t[li];
        w = blocks[b].w[li];
        return w > 0;
    }
    // trilinear sample at a world point over the observed voxels among the 8 (renormalised); false when they
    // carry less than half of the interpolation weight. w = interpolated observation weight.
    bool sample(const float p[3], float& t, float& w) const {
        float fx = p[0] / voxel - 0.5f, fy = p[1] / voxel - 0.5f, fz = p[2] / voxel - 0.5f;
        int x0 = int(floor(fx)), y0 = int(floor(fy)), z0 = int(floor(fz));
        float ax = fx - x0, ay = fy - y0, az = fz - z0;
        float tt = 0, ww = 0, cs = 0;
        for (int k = 0; k < 8; ++k) {
            int dx = k & 1, dy = (k >> 1) & 1, dz = k >> 2;
            float vt, vw;
            if (!voxelAt(x0 + dx, y0 + dy, z0 + dz, vt, vw)) continue;
            float c = (dx ? ax : 1 - ax) * (dy ? ay : 1 - ay) * (dz ? az : 1 - az);
            tt += c * vt;
            ww += c * vw;
            cs += c;
        }
        if (cs < 0.5f) return false;
        t = tt / cs;
        w = ww / cs;
        return true;
    }
    bool normal(const float p[3], float n[3]) const {
        float h = 0.5f * voxel, g[3];
        for (int a = 0; a < 3; ++a) {
            float q1[3] = {p[0], p[1], p[2]}, q0[3] = {p[0], p[1], p[2]};
            q1[a] += h; q0[a] -= h;
            float t1, t0, w1, w0;
            if (!sample(q1, t1, w1) || !sample(q0, t0, w0)) return false;
            g[a] = t1 - t0;
        }
        float l = sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
        if (!(l > 1e-6f)) return false;
        for (int a = 0; a < 3; ++a) n[a] = g[a] / l;     // points away from the surface (towards free space)
        return true;
    }
};

// LiDAR prefilter shared by integration (= tsdf_prefilter): confidence weight, range, and depth edges
// (3x3 range > tsdfEdge), dilated by tsdfEdgeDilate pixels. Returns per-pixel observation weight (0 = skip).
static std::vector<float> tsdfPrefilter(const Settings& cfg, const std::vector<float>& D, const std::vector<uint8_t>& C,
                                        int dw, int dh) {
    std::vector<float> wgt(size_t(dw) * dh, 0.0f);
    std::vector<uint8_t> edge(size_t(dw) * dh, 0);
    // depth edges (and the flying pixels on them), not slanted surfaces: along x and y, a discontinuity is a
    // jump between the two neighbours that a plane cannot explain (> tsdfEdge + 10% of the depth) or a bend
    // (second difference > 3 cm + 3%); a missing neighbour next to a big step counts too
    for (int y = 0; y < dh; ++y)
        for (int x = 0; x < dw; ++x) {
            float d = D[y * dw + x];
            if (!(d > cfg.minDepth && d < cfg.maxDepth)) continue;
            bool e = false;
            for (int axis = 0; axis < 2 && !e; ++axis) {
                int ax = axis == 0 ? 1 : 0, ay = axis == 0 ? 0 : 1;
                int x0 = x - ax, y0 = y - ay, x1 = x + ax, y1 = y + ay;
                if (x0 < 0 || y0 < 0 || x1 >= dw || y1 >= dh) continue;
                float a = D[y0 * dw + x0], b = D[y1 * dw + x1];
                if (!(a > 0) || !(b > 0)) continue;
                if (fabs(b - a) > cfg.tsdfEdge + 0.1f * d) e = true;
                else if (fabs(a + b - 2.0f * d) > 0.03f + 0.03f * d) e = true;
            }
            if (e) edge[y * dw + x] = 1;
        }
    int r = cfg.tsdfEdgeDilate;
    for (int y = 0; y < dh; ++y)
        for (int x = 0; x < dw; ++x) {
            float d = D[y * dw + x];
            if (!(d > cfg.minDepth && d < cfg.maxDepth)) continue;
            bool nearEdge = false;
            for (int oy = -r; oy <= r && !nearEdge; ++oy)
                for (int ox = -r; ox <= r; ++ox) {
                    int xx = x + ox, yy = y + oy;
                    if (xx < 0 || yy < 0 || xx >= dw || yy >= dh) continue;
                    if (edge[yy * dw + xx]) { nearEdge = true; break; }
                }
            if (nearEdge) continue;
            unsigned c = C[y * dw + x];
            wgt[y * dw + x] = c >= 2 ? 1.0f : (c == 1 ? cfg.tsdfMediumWeight : cfg.tsdfLowWeight);
        }
    return wgt;
}

// tsdf_alloc + tsdf_integrate for one LiDAR frame (depth resolution intrinsics Kd, camera -> world c2w)
static int tsdfIntegrate(const Settings& cfg, TSDF& V, const std::vector<float>& D, const std::vector<uint8_t>& C,
                         int dw, int dh, const Intr& Kd, const Mat4& c2w) {
    std::vector<float> wgt = tsdfPrefilter(cfg, D, C, dw, dh);
    Mat4 w2c = rigidInverse(c2w);
    const float bs = 8.0f * V.voxel;
    std::vector<int> touched;
    std::unordered_set<int> seen;
    for (int y = 0; y < dh; ++y)
        for (int x = 0; x < dw; ++x) {
            if (!(wgt[y * dw + x] > 0)) continue;
            float d = D[y * dw + x];
            for (int s = -1; s <= 1; ++s) {
                float dd = d + float(s) * V.trunc;
                float pc[3] = {(float(x) - Kd.cx) / Kd.fx * dd, (float(y) - Kd.cy) / Kd.fy * dd, dd}, pw[3];
                for (int k = 0; k < 3; ++k)
                    pw[k] = float(c2w.m[k * 4] * pc[0] + c2w.m[k * 4 + 1] * pc[1] + c2w.m[k * 4 + 2] * pc[2] + c2w.m[k * 4 + 3]);
                int b = V.allocate(int(floor(pw[0] / bs)), int(floor(pw[1] / bs)), int(floor(pw[2] / bs)));
                if (b >= 0 && seen.insert(b).second) touched.push_back(b);
            }
        }
#pragma omp parallel for schedule(dynamic, 16)
    for (int ti = 0; ti < int(touched.size()); ++ti) {
        int b = touched[ti];
        TSDF::Block& B = V.blocks[b];
        for (int li = 0; li < 512; ++li) {
            int lx = li & 7, ly = (li >> 3) & 7, lz = li >> 6;
            float pw[3] = {(float(V.bx[b] * 8 + lx) + 0.5f) * V.voxel, (float(V.by[b] * 8 + ly) + 0.5f) * V.voxel,
                           (float(V.bz[b] * 8 + lz) + 0.5f) * V.voxel};
            float pc[3];
            for (int k = 0; k < 3; ++k)
                pc[k] = float(w2c.m[k * 4] * pw[0] + w2c.m[k * 4 + 1] * pw[1] + w2c.m[k * 4 + 2] * pw[2] + w2c.m[k * 4 + 3]);
            if (pc[2] < 0.05f) continue;
            int u = int(floor(Kd.fx * pc[0] / pc[2] + Kd.cx + 0.5f)), v = int(floor(Kd.fy * pc[1] / pc[2] + Kd.cy + 0.5f));
            if (u < 0 || v < 0 || u >= dw || v >= dh) continue;
            float wo = wgt[v * dw + u];
            if (!(wo > 0)) continue;
            float sdf = D[v * dw + u] - pc[2];
            if (sdf < -V.trunc) continue;                 // behind the observed surface: unknown
            float tobs = min(1.0f, sdf / V.trunc);
            float W = B.w[li];
            B.t[li] = (B.t[li] * W + tobs * wo) / (W + wo);
            B.w[li] = min(W + wo, V.maxW);
        }
    }
    return int(touched.size());
}

// tsdf_raycast at training resolution: fused depth (0 = no consensus surface), its weight and world normal.
// The search starts around the keyframe's own LiDAR depth when it has one, else marches the depth range.
struct Fused { std::vector<float> depth, weight, normal; };
static Fused tsdfRaycast(const Settings& cfg, const TSDF& V, const Keyframe& kf, const std::vector<float>& rawDepth) {
    int W = cfg.trainW, H = cfg.trainH;
    Fused F;
    F.depth.assign(size_t(W) * H, 0.0f);
    F.weight.assign(size_t(W) * H, 0.0f);
    F.normal.assign(size_t(W) * H * 3, 0.0f);
    const Mat4& T = kf.c2w;
    const float step = 0.5f * V.voxel;
#pragma omp parallel for schedule(dynamic, 4)
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            size_t pix = size_t(y) * W + x;
            float rc[3] = {(float(x) - kf.K.cx) / kf.K.fx, (float(y) - kf.K.cy) / kf.K.fy, 1.0f};
            float d0 = rawDepth[pix];
            float t0, t1;
            if (d0 > 0) { t0 = max(cfg.minDepth, d0 - 2.0f * V.trunc); t1 = d0 + 2.0f * V.trunc; }
            else { t0 = cfg.minDepth; t1 = cfg.maxDepth; }
            float prevT = 0, prevV = 0;
            bool havePrev = false;
            for (float t = t0; t <= t1; t += step) {
                float pw[3];
                for (int k = 0; k < 3; ++k)
                    pw[k] = float(T.m[k * 4] * rc[0] * t + T.m[k * 4 + 1] * rc[1] * t + T.m[k * 4 + 2] * t + T.m[k * 4 + 3]);
                float tv, wv;
                if (!V.sample(pw, tv, wv)) { havePrev = false; continue; }
                if (havePrev && prevV > 0 && tv <= 0) {
                    float tz = prevT + (t - prevT) * prevV / (prevV - tv);
                    float pz[3];
                    for (int k = 0; k < 3; ++k)
                        pz[k] = float(T.m[k * 4] * rc[0] * tz + T.m[k * 4 + 1] * rc[1] * tz + T.m[k * 4 + 2] * tz + T.m[k * 4 + 3]);
                    float tz2, wz;
                    if (V.sample(pz, tz2, wz)) {
                        F.depth[pix] = tz;
                        F.weight[pix] = wz;
                        float n[3];
                        if (V.normal(pz, n)) for (int k = 0; k < 3; ++k) F.normal[pix * 3 + k] = n[k];
                    }
                    break;
                }
                if (tv < 0 && havePrev && prevV < 0 && d0 > 0) break;   // already behind a surface
                prevT = t; prevV = tv; havePrev = true;
            }
        }
    return F;
}

// ---------------------------------------------------------------- densification (= densify_from_depth)

struct VoxelSet {
    std::unordered_set<uint64_t> s;
    static uint64_t key(int x, int y, int z, int level) {
        return (uint64_t(uint32_t(x) & 0xFFFFF) << 40) | (uint64_t(uint32_t(y) & 0xFFFFF) << 20) |
               uint64_t(uint32_t(z) & 0xFFFFF) | (uint64_t(level) << 60);
    }
    bool claim(int x, int y, int z, int level) { return s.insert(key(x, y, z, level)).second; }
    void clear() { s.clear(); }
};

static inline void unproject(float u, float v, float d, const float K[4], float out[3]) {
    out[0] = (u - K[2]) / K[0] * d;
    out[1] = (v - K[3]) / K[1] * d;
    out[2] = d;
}

static bool depthNormal(const std::vector<float>& D, int dw, int dh, int ux, int uy, int r, float d, const float K[4], float n[3]) {
    if (ux < r || uy < r || ux + r >= dw || uy + r >= dh) return false;
    float dR = D[uy * dw + ux + r], dL = D[uy * dw + ux - r], dD = D[(uy + r) * dw + ux], dU = D[(uy - r) * dw + ux];
    if (!(dR > 0 && dL > 0 && dD > 0 && dU > 0)) return false;
    float jump = (0.04f * d + 0.01f) * float(r);
    if (fabs(dR - d) > jump || fabs(dL - d) > jump || fabs(dD - d) > jump || fabs(dU - d) > jump) return false;
    float pR[3], pL[3], pD[3], pU[3], pc[3];
    unproject(float(ux + r), float(uy), dR, K, pR);
    unproject(float(ux - r), float(uy), dL, K, pL);
    unproject(float(ux), float(uy + r), dD, K, pD);
    unproject(float(ux), float(uy - r), dU, K, pU);
    float a[3] = {pR[0] - pL[0], pR[1] - pL[1], pR[2] - pL[2]};
    float b[3] = {pD[0] - pU[0], pD[1] - pU[1], pD[2] - pU[2]};
    float nn[3] = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
    float len = sqrt(nn[0] * nn[0] + nn[1] * nn[1] + nn[2] * nn[2]);
    if (!(len > 1e-12f)) return false;
    for (int k = 0; k < 3; ++k) nn[k] /= len;
    unproject(float(ux), float(uy), d, K, pc);
    if (nn[0] * pc[0] + nn[1] * pc[1] + nn[2] * pc[2] > 0) for (int k = 0; k < 3; ++k) nn[k] = -nn[k];
    memcpy(n, nn, sizeof(nn));
    return true;
}

static inline bool lidarValid(float d, uint8_t c, const Settings& cfg) {
    return c >= cfg.minConfidence && d > cfg.minDepth && d < cfg.maxDepth;
}

// sp_lidar_depth: bilinear when the 4 neighbours are valid and agree, else nearest
static float lidarDepth(const std::vector<float>& D, const std::vector<uint8_t>& C, int w, int h, float fu, float fv,
                        const Settings& cfg) {
    int x0 = clampi(int(floor(fu)), 0, w - 1), y0 = clampi(int(floor(fv)), 0, h - 1);
    int x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
    float ax = clampf(fu - float(x0), 0, 1), ay = clampf(fv - float(y0), 0, 1);
    float d00 = D[y0 * w + x0], d10 = D[y0 * w + x1], d01 = D[y1 * w + x0], d11 = D[y1 * w + x1];
    bool v00 = lidarValid(d00, C[y0 * w + x0], cfg), v10 = lidarValid(d10, C[y0 * w + x1], cfg);
    bool v01 = lidarValid(d01, C[y1 * w + x0], cfg), v11 = lidarValid(d11, C[y1 * w + x1], cfg);
    if (v00 && v10 && v01 && v11) {
        float lo = min(min(d00, d10), min(d01, d11)), hi = max(max(d00, d10), max(d01, d11));
        if (hi - lo < 0.03f * lo + 0.01f)
            return (d00 * (1 - ax) + d10 * ax) * (1 - ay) + (d01 * (1 - ax) + d11 * ax) * ay;
    }
    bool right = ax >= 0.5f, down = ay >= 0.5f;
    if (down) return right ? (v11 ? d11 : 0) : (v01 ? d01 : 0);
    return right ? (v10 ? d10 : 0) : (v00 ? d00 : 0);
}

static void quatFromZ(const float n[3], float q[4]) {    // sp_quat_from_z (w,x,y,z)
    if (n[2] < -0.9999f) { q[0] = 0; q[1] = 1; q[2] = 0; q[3] = 0; return; }
    float a[4] = {1.0f + n[2], -n[1], n[0], 0.0f};
    float len = sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3]);
    for (int k = 0; k < 4; ++k) q[k] = a[k] / len;
}

// provenance tag per Gaussian (simulator only, for attributing floaters)
enum : uint8_t { TAG_UNOBS = 1, TAG_BEHIND = 2, TAG_COLOUR = 3, TAG_SRC_FALLBACK = 1 << 2, TAG_SRC_FAR = 2 << 2,
                 TAG_REFINED = 1 << 4, TAG_LOADED = 1 << 5, TAG_DETAIL = 1 << 6 };

struct DensifyStats { int added = 0, seeds = 0, unobserved = 0, behind = 0, badColor = 0, refined = 0, infront = 0;
                      int gatedViews = 0, gatedPlane = 0, mixed = 0; int levels[8] = {0}; };
// seed gate: world point, world normal (unit) -> 0 accept, 1 deferred (too few views), 2 rejected (off the plane)
using SeedGate = std::function<int(const float pw[3], const float nw[3])>;

static DensifyStats densify(const Settings& cfg, const Dataset& ds, const std::vector<uint8_t>& camColor,
                            const std::vector<float>& D, const std::vector<uint8_t>& C, const Keyframe& kf,
                            const Raster& r, std::vector<Gauss>& G, std::vector<Gauss>& M, std::vector<Gauss>& V,
                            VoxelSet& vox, std::vector<uint16_t>& stab, std::vector<uint8_t>& tag,
                            const Fused* fz = nullptr, const SeedGate* gate = nullptr) {
    DensifyStats st;
    int tw = cfg.trainW, th = cfg.trainH, dw = ds.dw, dh = ds.dh;
    Intr Kd = ds.Kof(kf.frame).scaled(dw, dh);
    float Kdv[4] = {Kd.fx, Kd.fy, Kd.cx, Kd.cy};
    float Kt[4] = {kf.K.fx, kf.K.fy, kf.K.cx, kf.K.cy};
    const Mat4& T = kf.c2w;
    const int LEVELS = 6;
    float o = clampf(cfg.initOpacity, 0.02f, 0.98f);
    float opLogit = log(o / (1 - o));
    bool v2 = cfg.densifyMode == 2;
    int gw = v2 ? dw : tw, gh = v2 ? dh : th;      // seed grid
    int stride = std::max(1, cfg.densifyStride);
    for (int gy = 0; gy < (gh + stride - 1) / stride; ++gy)
        for (int gx = 0; gx < (gw + stride - 1) / stride; ++gx) {
            if (int(G.size()) >= cfg.capacity) return st;
            int sx = gx * stride + stride / 2, sy = gy * stride + stride / 2;
            if (sx >= gw || sy >= gh) continue;
            float d, nx, ny, fu, fv;
            int tx, ty, ux, uy;
            bool farSeedFlag = false;
            bool fallbackFlag = false;
            if (v2) {
                ux = sx; uy = sy;
                d = D[uy * dw + ux];
                if (!lidarValid(d, C[uy * dw + ux], cfg)) continue;
                nx = (ux + 0.5f) / dw; ny = (uy + 0.5f) / dh;
                tx = std::min(int(nx * tw), tw - 1); ty = std::min(int(ny * th), th - 1);
                fu = float(ux); fv = float(uy);
            } else {
                tx = sx; ty = sy;
                nx = (tx + 0.5f) / tw; ny = (ty + 0.5f) / th;
                fu = nx * dw - 0.5f; fv = ny * dh - 0.5f;
                ux = clampi(int(fu + 0.5f), 0, dw - 1); uy = clampi(int(fv + 0.5f), 0, dh - 1);
                if (fz) {
                    // TSDF mode: seeds only on the fused surface where enough observations agree
                    size_t tp0 = size_t(ty) * tw + tx;
                    bool agreed = fz->depth[tp0] > 0 && fz->weight[tp0] >= cfg.tsdfSeedWeight;
                    if (cfg.tsdfGateOnly) {
                        float dl = agreed ? lidarDepth(D, C, dw, dh, fu, fv, cfg) : 0.0f;
                        // the frame's own depth must also lie on the fused surface (else it is an outlier)
                        d = (dl > 0 && fabs(dl - fz->depth[tp0]) < cfg.tsdfTrunc) ? dl : 0.0f;
                    } else {
                        d = agreed ? fz->depth[tp0] : 0.0f;
                    }
                    if (!(d > 0) && cfg.tsdfProvisional) d = lidarDepth(D, C, dw, dh, fu, fv, cfg);
                } else {
                    d = lidarDepth(D, C, dw, dh, fu, fv, cfg);
                }
                bool lowConf = false;
                if (!fz && !(d > 0) && cfg.fallbackConf >= 0) {
                    // only where the map shows nothing: accept a lower-confidence LiDAR sample
                    float a0 = r.outC[(size_t(ty) * tw + tx) * 4 + 3];
                    float dl = D[uy * dw + ux];
                    if (a0 < cfg.densifyAlpha && int(C[uy * dw + ux]) >= cfg.fallbackConf && dl > cfg.minDepth && dl < cfg.maxDepth) {
                        bool flat = true;
                        if (cfg.fallbackEdge > 0) {      // low confidence is mostly at depth edges: demand a flat neighbourhood
                            float lo = 1e9f, hi = 0;
                            for (int oy = -1; oy <= 1; ++oy)
                                for (int ox = -1; ox <= 1; ++ox) {
                                    float v = D[clampi(uy + oy, 0, dh - 1) * dw + clampi(ux + ox, 0, dw - 1)];
                                    if (v > 0) { lo = min(lo, v); hi = max(hi, v); }
                                }
                            flat = hi > 0 && (hi - lo) <= cfg.fallbackEdge * dl;
                        }
                        if (flat) { d = dl; lowConf = true; fallbackFlag = true; }
                    }
                }
                float dRaw = D[uy * dw + ux];
                bool beyond = !(dRaw > 0) || dRaw >= cfg.maxDepth;   // never fill too-close pixels
                if (!(d > 0) && beyond && cfg.farFill > 0 && (tx % 2 == 0) && (ty % 2 == 0)) {
                    float a0 = r.outC[(size_t(ty) * tw + tx) * 4 + 3];
                    if (a0 < cfg.densifyAlpha) { d = cfg.farFill; lowConf = true; farSeedFlag = true; }
                }
                if (!(d > 0)) continue;
                if (cfg.mixedFilter > 0 && !farSeedFlag && !fz) {
                    // flying pixel: the neighbourhood spans a depth jump and this sample lies between both sides
                    // (LiDAR / ARKit depth interpolates across edges, e.g. a table edge against the floor)
                    float lo = 1e9f, hi = 0;
                    int R = cfg.mixedFilter;
                    for (int oy = -R; oy <= R; ++oy)
                        for (int ox = -R; ox <= R; ++ox) {
                            float v = D[clampi(uy + oy, 0, dh - 1) * dw + clampi(ux + ox, 0, dw - 1)];
                            if (v > cfg.minDepth) { lo = min(lo, v); hi = max(hi, v); }
                        }
                    float m = 0.03f + 0.01f * lo;
                    if (hi - lo > 0.10f + 0.05f * lo && d - lo > m && hi - d > m) { st.mixed++; continue; }
                }
                if (cfg.surfel && !farSeedFlag) continue;        // surfel mode: LiDAR seeds come from verified cells
                if (cfg.edgeFilter > 0 && !lowConf && !fz) {
                    float lo = 1e9f, hi = 0;
                    for (int oy = -1; oy <= 1; ++oy)
                        for (int ox = -1; ox <= 1; ++ox) {
                            float v = D[clampi(uy + oy, 0, dh - 1) * dw + clampi(ux + ox, 0, dw - 1)];
                            if (v > 0) { lo = min(lo, v); hi = max(hi, v); }
                        }
                    if (hi - lo > cfg.edgeFilter * d) continue;
                }
            }
            st.seeds++;
            size_t tp = size_t(ty) * tw + tx;
            const float* rc = &r.outC[tp * 4];
            float alpha = rc[3];
            float surf = r.outD[tp] / max(alpha, 1e-4f);
            const float* tc = &kf.color[tp * 3];
            float cerr = (fabs(rc[0] - tc[0]) + fabs(rc[1] - tc[1]) + fabs(rc[2] - tc[2])) / 3.0f;
            bool unobserved = alpha < cfg.densifyAlpha;
            bool behind = !unobserved && (surf - d) > max(cfg.densifyDepthAbs, cfg.densifyDepthRel * d);
            bool badColor = !unobserved && cerr > cfg.densifyColorErr;
            bool infront = cfg.infront && !unobserved && !behind && (d - surf) > max(cfg.densifyDepthAbs, cfg.densifyDepthRel * d);
            if (!(unobserved || behind || badColor || infront)) continue;
            // normals (LiDAR map, or the fused TSDF normal); far-fill seeds have none
            float dn = v2 ? d : (farSeedFlag ? 0.0f : D[uy * dw + ux]);
            float n2[3] = {0, 0, -1}, n4[3] = {0, 0, -1};
            bool hasNormal, planar, worldNormal = false;
            if (fz && !farSeedFlag && !cfg.tsdfGateOnly) {
                const float* nc = &fz->normal[tp * 3];
                hasNormal = (nc[0] * nc[0] + nc[1] * nc[1] + nc[2] * nc[2]) > 0.5f;
                if (hasNormal) { n2[0] = nc[0]; n2[1] = nc[1]; n2[2] = nc[2]; worldNormal = true; }
                planar = hasNormal;
                const int off[4][2] = {{4, 0}, {-4, 0}, {0, 4}, {0, -4}};
                for (int k = 0; k < 4 && planar; ++k) {
                    int xx = tx + off[k][0], yy = ty + off[k][1];
                    if (xx < 0 || yy < 0 || xx >= tw || yy >= th) { planar = false; break; }
                    const float* nn = &fz->normal[(size_t(yy) * tw + xx) * 3];
                    float dd = fz->depth[size_t(yy) * tw + xx];
                    planar = dd > 0 && fabs(dd - d) < 0.04f * d + 0.01f &&
                             (nc[0] * nn[0] + nc[1] * nn[1] + nc[2] * nn[2]) > (cfg.largePlanar ? cfg.planarThreshold : 2.0f);
                }
            } else {
                hasNormal = dn > 0 && depthNormal(D, dw, dh, ux, uy, 2, dn, Kdv, n2);
                planar = hasNormal && depthNormal(D, dw, dh, ux, uy, 4, dn, Kdv, n4) &&
                         (n2[0] * n4[0] + n2[1] * n4[1] + n2[2] * n4[2]) > (cfg.largePlanar ? cfg.planarThreshold : 2.0f);
            }
            auto col = [&](int x, int y, int c) { return kf.color[(size_t(clampi(y, 0, th - 1)) * tw + clampi(x, 0, tw - 1)) * 3 + c]; };
            float grad = 0;
            for (int c = 0; c < 3; ++c)
                grad += fabs(col(tx + 1, ty, c) - col(tx - 1, ty, c)) + fabs(col(tx, ty + 1, c) - col(tx, ty - 1, c));
            grad /= 6.0f;
            int lvl, natural;
            float vs;
            float pc[3], pw[3];
            if (v2) {
                float foot = d / Kdv[0];
                float target = max(0.008f, 1.5f * foot * float(stride));
                natural = clampi(int(floor(log2(target / 0.008f))), 0, 3);
                lvl = natural + ((planar && grad < 0.04f) ? 1 : 0);
                lvl = clampi(lvl, 0, 3);
                unproject(float(ux), float(uy), d, Kdv, pc);
            } else {
                float foot = d / Kt[0];
                float target = cfg.footprintFactor * foot * float(stride);
                natural = clampi(int(floor(log2(max(target / cfg.voxelMin, 1.0f)))), 0, LEVELS - 1);
                lvl = natural;
                if (farSeedFlag) lvl += 1;
                else if (grad < cfg.textureLow) lvl += planar ? 2 : 1;
                else if (grad < cfg.textureHigh) lvl += 1;
                lvl = clampi(lvl, 0, LEVELS - 1);
                pc[0] = (float(tx) - Kt[2]) / Kt[0] * d; pc[1] = (float(ty) - Kt[3]) / Kt[1] * d; pc[2] = d;
            }
            for (int k = 0; k < 3; ++k)
                pw[k] = float(T.m[k * 4 + 0] * pc[0] + T.m[k * 4 + 1] * pc[1] + T.m[k * 4 + 2] * pc[2] + T.m[k * 4 + 3]);
            if (gate && *gate && !farSeedFlag && (!fallbackFlag || cfg.verifyFallback)) {
                float gn[3], gl;
                if (hasNormal) {
                    for (int k = 0; k < 3; ++k)
                        gn[k] = worldNormal ? n2[k] : float(T.m[k * 4 + 0] * n2[0] + T.m[k * 4 + 1] * n2[1] + T.m[k * 4 + 2] * n2[2]);
                } else {
                    for (int k = 0; k < 3; ++k) gn[k] = -float(T.m[k * 4 + 0] * pc[0] + T.m[k * 4 + 1] * pc[1] + T.m[k * 4 + 2] * pc[2]);
                }
                gl = sqrt(gn[0] * gn[0] + gn[1] * gn[1] + gn[2] * gn[2]);
                for (int k = 0; k < 3; ++k) gn[k] /= max(gl, 1e-9f);
                int verdict = (*gate)(pw, gn);
                if (fallbackFlag && verdict == 1) verdict = 0;       // fallback seeds are never deferred
                if (verdict == 1) { st.gatedViews++; continue; }
                if (verdict == 2) { st.gatedPlane++; continue; }
            }
            float vmin = v2 ? 0.008f : cfg.voxelMin;
            vs = vmin * float(1 << lvl);
            bool got = vox.claim(int(floor(pw[0] / vs)), int(floor(pw[1] / vs)), int(floor(pw[2] / vs)), lvl);
            bool refinedSeed = false;
            if (!v2 && !got && !unobserved && !infront && lvl > natural) {
                lvl -= 1;
                vs = vmin * float(1 << lvl);
                got = vox.claim(int(floor(pw[0] / vs)), int(floor(pw[1] / vs)), int(floor(pw[2] / vs)), lvl);
                if (got) { st.refined++; refinedSeed = true; }
            }
            if (!got) continue;
            if (unobserved) st.unobserved++; else if (behind) st.behind++; else if (infront) st.infront++; else st.badColor++;
            st.levels[lvl]++;
            float sigma = cfg.scaleFactor * vs;
            float ls = log(sigma), lsz = ls;
            float q[4] = {1, 0, 0, 0};
            if (farSeedFlag) {
                // camera-facing disk: normal = -ray direction
                float ray[3] = {pc[0] / d, pc[1] / d, pc[2] / d};
                float rl = sqrt(ray[0] * ray[0] + ray[1] * ray[1] + ray[2] * ray[2]);
                float nc[3] = {-ray[0] / rl, -ray[1] / rl, -ray[2] / rl};
                float nw[3];
                for (int k = 0; k < 3; ++k) nw[k] = float(T.m[k * 4 + 0] * nc[0] + T.m[k * 4 + 1] * nc[1] + T.m[k * 4 + 2] * nc[2]);
                quatFromZ(nw, q);
                lsz = log(max(sigma * cfg.normalFlatten, 1e-4f));
            } else if (hasNormal) {
                float nw[3];
                for (int k = 0; k < 3; ++k)
                    nw[k] = worldNormal ? n2[k] : float(T.m[k * 4 + 0] * n2[0] + T.m[k * 4 + 1] * n2[1] + T.m[k * 4 + 2] * n2[2]);
                float l = sqrt(nw[0] * nw[0] + nw[1] * nw[1] + nw[2] * nw[2]);
                for (int k = 0; k < 3; ++k) nw[k] /= l;
                quatFromZ(nw, q);
                lsz = log(max(sigma * cfg.normalFlatten, 1e-4f));
            }
            float offX, offY;
            if (v2) { offX = 0.33f / dw; offY = 0.33f / dh; }
            else {
                offX = max(sigma * Kt[0] / (d * float(tw)), 0.33f / float(tw));
                offY = max(sigma * Kt[1] / (d * float(th)), 0.33f / float(th));
            }
            float cacc[3] = {0, 0, 0};
            for (int oy = -1; oy <= 1; ++oy)
                for (int ox = -1; ox <= 1; ++ox) {
                    float c3[3];
                    sampleRGB(camColor.data(), ds.cw, ds.ch, nx + ox * offX, ny + oy * offY, c3);
                    cacc[0] += c3[0]; cacc[1] += c3[1]; cacc[2] += c3[2];
                }
            Gauss g{};
            g.px = pw[0]; g.py = pw[1]; g.pz = pw[2]; g.op = opLogit;
            g.lsx = ls; g.lsy = ls; g.lsz = lsz; g.own = float((kf.id << 3) + lvl);
            g.qw = q[0]; g.qx = q[1]; g.qy = q[2]; g.qz = q[3];
            g.r = clampf(cacc[0] / 9, 0, 1); g.g = clampf(cacc[1] / 9, 0, 1); g.b = clampf(cacc[2] / 9, 0, 1);
            G.push_back(g);
            M.push_back(Gauss{});
            V.push_back(Gauss{});
            stab.push_back(0);
            tag.push_back(uint8_t((unobserved ? TAG_UNOBS : behind ? TAG_BEHIND : infront ? 0 : TAG_COLOUR) |
                                  (farSeedFlag ? TAG_SRC_FAR : fallbackFlag ? TAG_SRC_FALLBACK : 0) |
                                  (refinedSeed ? TAG_REFINED : 0)));
            st.added++;
        }
    return st;
}

// detail seeds (v5, --detail): after an HR crop iteration, put small Gaussians on the rendered surface where the
// photo error is still high on texture. Candidates: covered (alpha > 0.9), mean |photo - render| > detailErr,
// HR photo gradient > detailTex, rendered depth consistent with the LiDAR of this pixel; one per block (largest
// error first). sigma = detailScale x HR pixel footprint, flattened along the rendered normal, colour = photo.
static long gDetailRejected = 0, gDetailNoView = 0;
static int detailSeeds(const Settings& cfg, const Keyframe& ck, const Keyframe& kf, const Raster& r,
                       std::vector<Gauss>& G, std::vector<Gauss>& M, std::vector<Gauss>& V,
                       std::vector<uint16_t>& stab, std::vector<uint8_t>& tag, VoxelSet& vox,
                       const std::vector<Keyframe>* kfs = nullptr) {
    // views for the multi-view check: the nearest (by keyframe order) other keyframes holding an HR copy
    std::vector<const Keyframe*> vv;
    if (cfg.detailVerify > 0 && kfs) {
        std::vector<std::pair<int, const Keyframe*>> c;
        for (const Keyframe& o : *kfs)
            if (o.id != kf.id && !o.hrColor.empty()) c.push_back({abs(o.id - kf.id), &o});
        std::sort(c.begin(), c.end(), [](const std::pair<int, const Keyframe*>& a, const std::pair<int, const Keyframe*>& b) {
            return a.first < b.first; });
        for (size_t i = 0; i < c.size() && int(vv.size()) < cfg.detailVerify; ++i) vv.push_back(c[i].second);
    }
    // +1 support, -1 contradiction, 0 no information (outside, occluded, no LiDAR) for one other view
    auto verifyIn = [&](const Keyframe& o, const float pw[3], const float t[3]) -> int {
        const double* m = o.w2c.m;
        float x = float(m[0] * pw[0] + m[1] * pw[1] + m[2] * pw[2] + m[3]);
        float y = float(m[4] * pw[0] + m[5] * pw[1] + m[6] * pw[2] + m[7]);
        float z = float(m[8] * pw[0] + m[9] * pw[1] + m[10] * pw[2] + m[11]);
        if (!(z > cfg.minDepth)) return 0;
        float u = o.hrK.fx * x / z + o.hrK.cx, v = o.hrK.fy * y / z + o.hrK.cy;
        int ui = int(floor(u + 0.5f)), vi = int(floor(v + 0.5f));
        if (ui < 1 || vi < 1 || ui >= cfg.hrW - 1 || vi >= cfg.hrH - 1) return 0;
        float ld = o.hrDepth[size_t(vi) * cfg.hrW + ui];
        if (!(ld > 0) || fabs(ld - z) > 0.03f + 0.03f * z) return 0;          // occluded or unknown there
        bool ok = true;
        for (int ch = 0; ch < 3 && ok; ++ch) {
            float lo = 1e9f, hi = -1e9f;
            for (int oy = -1; oy <= 1; ++oy)
                for (int ox = -1; ox <= 1; ++ox) {
                    float c = o.hrColor[(size_t(vi + oy) * cfg.hrW + (ui + ox)) * 3 + ch];
                    lo = min(lo, c); hi = max(hi, c);
                }
            ok = t[ch] >= lo - cfg.detailVerifyTol && t[ch] <= hi + cfg.detailVerifyTol;
        }
        return ok ? 1 : -1;
    };
    int W = r.W, H = r.H, B = std::max(1, cfg.detailBlock);
    float eg[3] = {1, 1, 1}, eo[3] = {0, 0, 0};
    if (cfg.exposure) for (int k = 0; k < 3; ++k) { eg[k] = expf(ck.ea[k]); eo[k] = ck.eb[k]; }
    struct Cand { float e; int x, y; };
    std::vector<Cand> cand;
    for (int by = 0; by < H / B; ++by)
        for (int bx = 0; bx < W / B; ++bx) {
            Cand best{0, -1, -1};
            for (int yy = 0; yy < B; ++yy)
                for (int xx = 0; xx < B; ++xx) {
                    int x = bx * B + xx, y = by * B + yy;
                    if (x < 1 || y < 1 || x >= W - 1 || y >= H - 1) continue;
                    size_t p = size_t(y) * W + x;
                    const float* c = &r.outC[p * 4];
                    if (c[3] < 0.9f) continue;
                    const float* t = &ck.color[p * 3];
                    float e = (fabs(eg[0] * c[0] + eo[0] - t[0]) + fabs(eg[1] * c[1] + eo[1] - t[1]) + fabs(eg[2] * c[2] + eo[2] - t[2])) / 3.0f;
                    if (e < cfg.detailErr || e <= best.e) continue;
                    float g = 0;
                    for (int k = 0; k < 3; ++k)
                        g += fabs(ck.color[(p + 1) * 3 + k] - ck.color[(p - 1) * 3 + k]) + fabs(ck.color[(p + W) * 3 + k] - ck.color[(p - W) * 3 + k]);
                    if (g / 6.0f < cfg.detailTex) continue;
                    best = {e, x, y};
                }
            if (best.x >= 0) cand.push_back(best);
        }
    std::sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) { return a.e > b.e; });
    float o = clampf(cfg.detailOpacity, 0.02f, 0.98f), opLogit = log(o / (1 - o));
    const Mat4& T = kf.c2w;
    int added = 0;
    for (const Cand& c : cand) {
        if (added >= cfg.detailMax || int(G.size()) >= cfg.capacity) break;
        size_t p = size_t(c.y) * W + c.x;
        float a = r.outC[p * 4 + 3];
        float d = r.outD[p] / max(a, 1e-4f);
        float ld = ck.depth[p];
        if (!(d > cfg.minDepth)) continue;
        if (ld > 0 && fabs(ld - d) > cfg.detailDepthTol + 0.02f * ld) continue;     // the surface is not where LiDAR says
        float pc[3] = {(float(c.x) - ck.K.cx) / ck.K.fx * d, (float(c.y) - ck.K.cy) / ck.K.fy * d, d};
        float pw[3];
        for (int k = 0; k < 3; ++k)
            pw[k] = float(T.m[k * 4 + 0] * pc[0] + T.m[k * 4 + 1] * pc[1] + T.m[k * 4 + 2] * pc[2] + T.m[k * 4 + 3]);
        if (!vv.empty()) {
            const float* tc = &ck.color[p * 3];
            int sup = 0, con = 0;
            for (const Keyframe* o : vv) { int r2 = verifyIn(*o, pw, tc); if (r2 > 0) sup++; else if (r2 < 0) con++; }
            if (sup + con == 0) { gDetailNoView++; continue; }                 // nobody else sees it: wait
            if (sup < cfg.detailVerifyNeed || con > sup) { gDetailRejected++; continue; }
        }
        float vs = cfg.detailVoxel;
        if (!vox.claim(int(floor(pw[0] / vs)), int(floor(pw[1] / vs)), int(floor(pw[2] / vs)), 7)) continue;
        // rendered normal from the neighbours' surface points (camera space)
        auto P = [&](int x, int y, float out[3]) {
            size_t q = size_t(y) * W + x;
            float aa = r.outC[q * 4 + 3];
            float dd = aa > 0.5f ? r.outD[q] / aa : d;
            out[0] = (float(x) - ck.K.cx) / ck.K.fx * dd; out[1] = (float(y) - ck.K.cy) / ck.K.fy * dd; out[2] = dd;
        };
        float px0[3], px1[3], py0[3], py1[3];
        P(c.x - 1, c.y, px0); P(c.x + 1, c.y, px1); P(c.x, c.y - 1, py0); P(c.x, c.y + 1, py1);
        float u[3] = {px1[0] - px0[0], px1[1] - px0[1], px1[2] - px0[2]}, v[3] = {py1[0] - py0[0], py1[1] - py0[1], py1[2] - py0[2]};
        float n[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
        float nl = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        float sigma = cfg.detailScale * d / ck.K.fx;
        float q[4] = {1, 0, 0, 0};
        float lsz = log(sigma);
        if (nl > 1e-12f) {
            float nw[3];
            for (int k = 0; k < 3; ++k) nw[k] = float(T.m[k * 4 + 0] * n[0] + T.m[k * 4 + 1] * n[1] + T.m[k * 4 + 2] * n[2]) / nl;
            quatFromZ(nw, q);
            lsz = log(max(sigma * cfg.normalFlatten, 1e-4f));
        }
        Gauss g{};
        g.px = pw[0]; g.py = pw[1]; g.pz = pw[2]; g.op = opLogit;
        g.lsx = log(sigma); g.lsy = log(sigma); g.lsz = lsz; g.own = float((kf.id << 3) + 7);
        g.qw = q[0]; g.qx = q[1]; g.qy = q[2]; g.qz = q[3];
        // colour: what the photo needs here, undoing this keyframe's exposure (render space)
        const float* t = &ck.color[p * 3];
        g.r = clampf((t[0] - eo[0]) / eg[0], 0, 1); g.g = clampf((t[1] - eo[1]) / eg[1], 0, 1); g.b = clampf((t[2] - eo[2]) / eg[2], 0, 1);
        G.push_back(g); M.push_back(Gauss{}); V.push_back(Gauss{}); stab.push_back(0); tag.push_back(TAG_COLOUR | TAG_DETAIL);
        added++;
    }
    return added;
}

#include "surfel.h"

// ---------------------------------------------------------------- pruning (= prune_flags + compaction)

static int prune(const Settings& cfg, std::vector<Gauss>& G, std::vector<Gauss>& M, std::vector<Gauss>& V,
                 std::vector<uint16_t>& stab, std::vector<uint8_t>& tag, VoxelSet& vox) {
    size_t k = 0;
    int K3 = gSh.K() * 3;
    if (K3 > 0) gSh.fit(G.size());
    for (size_t i = 0; i < G.size(); ++i) {
        const Gauss& g = G[i];
        float o = sm_sigmoid(g.op);
        float maxLog = max(g.lsx, max(g.lsy, g.lsz));
        float s = g.px + g.py + g.pz + g.lsx + g.lsy + g.lsz + g.qw + g.qx + g.qy + g.qz + g.r;
        bool ok = std::isfinite(s) && o >= cfg.pruneMinOpacity && exp(maxLog) <= cfg.pruneMaxScale;
        if (ok) {
            if (K3 > 0 && k != i)
                for (int q = 0; q < K3; ++q) {
                    gSh.c[k * K3 + q] = gSh.c[i * K3 + q]; gSh.m[k * K3 + q] = gSh.m[i * K3 + q]; gSh.v[k * K3 + q] = gSh.v[i * K3 + q];
                }
            G[k] = G[i]; M[k] = M[i]; V[k] = V[i]; stab[k] = stab[i]; tag[k] = tag[i]; ++k;
        }
    }
    if (K3 > 0) { gSh.c.resize(k * K3); gSh.m.resize(k * K3); gSh.v.resize(k * K3); }
    int removed = int(G.size() - k);
    G.resize(k); M.resize(k); V.resize(k); stab.resize(k); tag.resize(k);
    vox.clear();
    float vmin = cfg.densifyMode == 2 ? 0.008f : cfg.voxelMin;
    for (const Gauss& g : G) {
        int level = int(uint32_t(g.own + 0.5f) & 7u);
        float vs = level == 7 ? cfg.detailVoxel : vmin * float(1 << level);
        vox.claim(int(floor(g.px / vs)), int(floor(g.py / vs)), int(floor(g.pz / vs)), level);
    }
    return removed;
}

// ---------------------------------------------------------------- floaters (LiDAR free-space test)

// For every Gaussian: in how many of the given keyframes does its centre lie clearly IN FRONT of the
// LiDAR surface (free space), and in how many ON it? Uses the keyframe's training-resolution depth
// (already confidence / range gated) and the minimum over a 3x3 neighbourhood, so silhouettes and
// thin foreground structures count as surface, not as free space.
struct FloaterReport {
    int tested = 0, floaters = 0;
    double opacitySum = 0;
    int src[3] = {0, 0, 0}, reason[4] = {0, 0, 0, 0}, refined = 0, loaded = 0;
    int srcAll[3] = {0, 0, 0};
};

static std::vector<uint8_t> findFloaters(const Settings& cfg, const std::vector<Gauss>& G, const std::vector<uint8_t>& tag,
                                         const std::vector<const Keyframe*>& views, FloaterReport* rep,
                                         bool useRaw = false) {
    std::vector<uint8_t> flag(G.size(), 0);
    int nG = int(G.size());
    std::vector<int> vio(nG, 0), sup(nG, 0);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < nG; ++i) {
        const Gauss& g = G[i];
        if (sm_sigmoid(g.op) < 0.05f) continue;
        float sigma = exp(max(g.lsx, max(g.lsy, g.lsz)));
        for (const Keyframe* kf : views) {
            const double* w = kf->w2c.m;
            double x = w[0] * g.px + w[1] * g.py + w[2] * g.pz + w[3];
            double y = w[4] * g.px + w[5] * g.py + w[6] * g.pz + w[7];
            double z = w[8] * g.px + w[9] * g.py + w[10] * g.pz + w[11];
            if (z < 0.05) continue;
            int W = cfg.trainW, H = cfg.trainH;
            int u = int(std::floor(kf->K.fx * x / z + kf->K.cx + 0.5));
            int v = int(std::floor(kf->K.fy * y / z + kf->K.cy + 0.5));
            if (u < 1 || v < 1 || u >= W - 1 || v >= H - 1) continue;
            float lo = 1e9f, hi = 0;
            bool all = true;
            for (int oy = -1; oy <= 1 && all; ++oy)
                for (int ox = -1; ox <= 1; ++ox) {
                    float d = (useRaw && !kf->rawDepth.empty() ? kf->rawDepth : kf->depth)[size_t(v + oy) * W + (u + ox)];
                    if (!(d > 0)) { all = false; break; }
                    lo = min(lo, d); hi = max(hi, d);
                }
            if (!all) continue;
            float margin = max(cfg.carveAbs, cfg.carveRel * lo) + 2.0f * sigma;
            if (float(z) < lo - margin) vio[i]++;
            else if (float(z) <= hi + margin) sup[i]++;
        }
    }
    FloaterReport R;
    for (int i = 0; i < nG; ++i) {
        if (sm_sigmoid(G[i].op) < 0.05f) continue;
        R.tested++;
        int srcI = (tag[i] >> 2) & 3;
        R.srcAll[std::min(srcI, 2)]++;
        if (vio[i] >= cfg.carveMinViolations && float(vio[i]) > cfg.carveSupportRatio * float(sup[i])) {
            flag[i] = 1;
            R.floaters++;
            R.opacitySum += sm_sigmoid(G[i].op);
            R.src[std::min(srcI, 2)]++;
            R.reason[tag[i] & 3]++;
            if (tag[i] & TAG_REFINED) R.refined++;
            if (tag[i] & TAG_LOADED) R.loaded++;
        }
    }
    if (rep) *rep = R;
    return flag;
}

// ---------------------------------------------------------------- evaluation helpers

static void writePPM(const std::string& path, const std::vector<float>& rgb, int w, int h, int strideC) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) {
        fprintf(stderr, "warning: cannot write %s (does the --dump directory exist?)\n", path.c_str());
        return;
    }
    fprintf(f, "P6\n%d %d\n255\n", w, h);
    std::vector<uint8_t> b(size_t(w) * h * 3);
    for (size_t i = 0; i < size_t(w) * h; ++i)
        for (int c = 0; c < 3; ++c) b[i * 3 + c] = uint8_t(std::round(clampf(rgb[i * strideC + c], 0, 1) * 255));
    fwrite(b.data(), 1, b.size(), f);
    fclose(f);
}

struct EvalResult { double psnr = 0, psnrCov = 0, coverage = 0, depthErr = 0, covDepthErr = 0, ssim = 0, sharp = 0;
                   double fgFloat = 0, flatErr = 0, hfKeep = 0, grain = 0, psnrAligned = 0; int views = 0; };

// SSIM on luminance (11x11 Gaussian window, sigma 1.5) and a detail ratio: Laplacian energy of the render
// over that of the ground truth, on covered pixels (1.0 = as much fine detail as the photo; < 1: blurrier).
// Detail vs grain at half resolution (2x2 box, robust to sub-pixel misregistration): the render's Laplacian is
// split into the part explained by the photo's Laplacian and the rest, L_R = keep * L_G + residual.
// keep = 1: all of the photo's fine detail; grain = residual energy / photo energy: high-frequency structure the
// photo does not have (speckle of many tiny Gaussians, floater edges). Covered pixels only.
static void detailGrain(const std::vector<float>& X, const std::vector<float>& Y, const std::vector<float>& A,
                        int w, int h, double* keepOut, double* grainOut) {
    int w2 = w / 2, h2 = h / 2;
    std::vector<float> X2(size_t(w2) * h2), Y2(size_t(w2) * h2), A2(size_t(w2) * h2);
    for (int y = 0; y < h2; ++y)
        for (int x = 0; x < w2; ++x) {
            size_t a = size_t(2 * y) * w + 2 * x, b = a + 1, c = a + w, d = c + 1, o = size_t(y) * w2 + x;
            X2[o] = 0.25f * (X[a] + X[b] + X[c] + X[d]);
            Y2[o] = 0.25f * (Y[a] + Y[b] + Y[c] + Y[d]);
            A2[o] = std::min(std::min(A[a], A[b]), std::min(A[c], A[d]));
        }
    double srg = 0, sgg = 0, srr = 0;
    for (int y = 1; y < h2 - 1; ++y)
        for (int x = 1; x < w2 - 1; ++x) {
            size_t i = size_t(y) * w2 + x;
            if (A2[i] < 0.5f || A2[i - 1] < 0.5f || A2[i + 1] < 0.5f || A2[i - w2] < 0.5f || A2[i + w2] < 0.5f) continue;
            double lr = 4 * X2[i] - X2[i - 1] - X2[i + 1] - X2[i - w2] - X2[i + w2];
            double lg = 4 * Y2[i] - Y2[i - 1] - Y2[i + 1] - Y2[i - w2] - Y2[i + w2];
            srg += lr * lg; sgg += lg * lg; srr += lr * lr;
        }
    *keepOut = sgg > 0 ? srg / sgg : 0;
    *grainOut = sgg > 0 ? std::max(0.0, srr - srg * srg / sgg) / sgg : 0;
}

static void imageQuality(const std::vector<float>& outC, const std::vector<float>& gt, int w, int h,
                         double* ssimOut, double* sharpOut, double* keepOut = nullptr, double* grainOut = nullptr) {
    size_t n = size_t(w) * h;
    std::vector<float> X(n), Y(n), A(n);
    for (size_t i = 0; i < n; ++i) {
        X[i] = 0.299f * clampf(outC[i * 4], 0, 1) + 0.587f * clampf(outC[i * 4 + 1], 0, 1) + 0.114f * clampf(outC[i * 4 + 2], 0, 1);
        Y[i] = 0.299f * gt[i * 3] + 0.587f * gt[i * 3 + 1] + 0.114f * gt[i * 3 + 2];
        A[i] = outC[i * 4 + 3];
    }
    float k[11]; float ks = 0;
    for (int i = 0; i < 11; ++i) { k[i] = exp(-0.5f * float((i - 5) * (i - 5)) / (1.5f * 1.5f)); ks += k[i]; }
    for (float& v : k) v /= ks;
    auto blur = [&](const std::vector<float>& src) {
        std::vector<float> tmp(n), dst(n);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                float acc = 0;
                for (int t = -5; t <= 5; ++t) acc += k[t + 5] * src[size_t(y) * w + clampi(x + t, 0, w - 1)];
                tmp[size_t(y) * w + x] = acc;
            }
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                float acc = 0;
                for (int t = -5; t <= 5; ++t) acc += k[t + 5] * tmp[size_t(clampi(y + t, 0, h - 1)) * w + x];
                dst[size_t(y) * w + x] = acc;
            }
        return dst;
    };
    std::vector<float> XX(n), YY(n), XY(n);
    for (size_t i = 0; i < n; ++i) { XX[i] = X[i] * X[i]; YY[i] = Y[i] * Y[i]; XY[i] = X[i] * Y[i]; }
    std::vector<float> mx = blur(X), my = blur(Y), sxx = blur(XX), syy = blur(YY), sxy = blur(XY);
    const double C1 = 0.01 * 0.01, C2 = 0.03 * 0.03;
    double ss = 0;
    for (size_t i = 0; i < n; ++i) {
        double ux = mx[i], uy = my[i];
        double vx = sxx[i] - ux * ux, vy = syy[i] - uy * uy, cxy = sxy[i] - ux * uy;
        ss += ((2 * ux * uy + C1) * (2 * cxy + C2)) / ((ux * ux + uy * uy + C1) * (vx + vy + C2));
    }
    *ssimOut = ss / double(n);
    double er = 0, eg = 0;
    for (int y = 1; y < h - 1; ++y)
        for (int x = 1; x < w - 1; ++x) {
            size_t i = size_t(y) * w + x;
            if (A[i] < 0.5f) continue;
            double lr = 4 * X[i] - X[i - 1] - X[i + 1] - X[i - w] - X[i + w];
            double lg = 4 * Y[i] - Y[i - 1] - Y[i + 1] - Y[i - w] - Y[i + w];
            er += lr * lr; eg += lg * lg;
        }
    *sharpOut = eg > 0 ? er / eg : 0;
    if (keepOut && grainOut) detailGrain(X, Y, A, w, h, keepOut, grainOut);
}

// renders the map (no culling, no masks) from a dataset frame at w x h and compares with the image
static EvalResult evalView(const Settings& cfg, const Dataset& ds, int frame, const std::vector<Gauss>& G, Raster& r,
                           const std::vector<uint8_t>& color, const std::vector<float>& D, const std::vector<uint8_t>& C,
                           const std::string& dumpName, const Mat4* w2cOverride = nullptr) {
    int w = r.W, h = r.H;
    Intr K = ds.Kof(frame).scaled(w, h);
    Cam cam = makeCam(w2cOverride ? *w2cOverride : rigidInverse(ds.pose[frame]), K);
    r.forward(G, cam, false, false, nullptr, 1 << 30);
    EvalResult e;
    double sq = 0, covSq = 0, cov = 0, alpha = 0, de = 0, dn = 0, cde = 0, cdn = 0;
    std::vector<float> gt(size_t(w) * h * 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float c[3] = {0, 0, 0};
            // box-filtered ground truth at w x h (4x4 supersampling like ingest)
            for (int sy = 0; sy < 4; ++sy)
                for (int sx = 0; sx < 4; ++sx) {
                    float s[3];
                    sampleRGB(color.data(), ds.cw, ds.ch, (x + (sx + 0.5f) * 0.25f) / w, (y + (sy + 0.5f) * 0.25f) / h, s);
                    c[0] += s[0]; c[1] += s[1]; c[2] += s[2];
                }
            size_t pix = size_t(y) * w + x;
            for (int k = 0; k < 3; ++k) gt[pix * 3 + k] = c[k] / 16.0f;
            float s2 = 0;
            for (int k = 0; k < 3; ++k) {
                float d = clampf(r.outC[pix * 4 + k], 0, 1) - gt[pix * 3 + k];
                s2 += d * d;
            }
            sq += s2;
            float a = r.outC[pix * 4 + 3];
            alpha += a;
            if (a > 0.5f) { covSq += s2; cov += 1; }
            int dx = std::min(int((x + 0.5f) / w * ds.dw), ds.dw - 1), dy = std::min(int((y + 0.5f) / h * ds.dh), ds.dh - 1);
            float td = D[dy * ds.dw + dx];
            if (lidarValid(td, C[dy * ds.dw + dx], cfg)) {
                de += fabs(r.outD[pix] - td); dn += 1;
                if (a > 0.5f) { cde += fabs(r.outD[pix] / a - td); cdn += 1; }
            }
        }
    // floater / surface metrics against high-confidence, non-edge LiDAR (the plan's "foreground floating
    // pixels": rendered surface more than 5 cm in front of the measured one; "flat-region depth error":
    // |rendered - LiDAR| where the photo is textureless, e.g. white walls)
    {
        double fgN = 0, fgBad = 0, flN = 0, flSum = 0;
        for (int y = 1; y < h - 1; ++y)
            for (int x = 1; x < w - 1; ++x) {
                size_t pix = size_t(y) * w + x;
                float a = r.outC[pix * 4 + 3];
                if (a < 0.5f) continue;
                int dx = std::min(int((x + 0.5f) / w * ds.dw), ds.dw - 1), dy = std::min(int((y + 0.5f) / h * ds.dh), ds.dh - 1);
                float td = D[dy * ds.dw + dx];
                if (C[dy * ds.dw + dx] < 2 || !(td > cfg.minDepth && td < cfg.maxDepth)) continue;
                float lo = td, hi = td;
                for (int oy = -1; oy <= 1; ++oy)
                    for (int ox = -1; ox <= 1; ++ox) {
                        int xx = clampi(dx + ox, 0, ds.dw - 1), yy = clampi(dy + oy, 0, ds.dh - 1);
                        float v = D[yy * ds.dw + xx];
                        if (v > 0) { lo = min(lo, v); hi = max(hi, v); }
                    }
                if (hi - lo > 0.05f) continue;
                float rd = r.outD[pix] / a;
                fgN += 1;
                if (rd < td - 0.05f) fgBad += 1;
                float g = 0;
                for (int k = 0; k < 3; ++k)
                    g += fabs(gt[(pix + 1) * 3 + k] - gt[(pix - 1) * 3 + k]) + fabs(gt[(pix + w) * 3 + k] - gt[(pix - w) * 3 + k]);
                if (g / 6.0f < 0.01f) { flSum += fabs(rd - td); flN += 1; }
            }
        e.fgFloat = fgN > 0 ? fgBad / fgN : 0;
        e.flatErr = flN > 0 ? flSum / flN : 0;
    }
    double np = double(w) * h;
    e.psnr = -10 * log10(std::max(sq / (3 * np), 1e-10));
    {   // exposure-aligned PSNR: per-channel gain + offset fitted on the covered pixels (least squares) first, so a
        // map is not penalised for this view's camera exposure / white balance (standard for appearance-varying data)
        double sqA = 0;
        for (int k = 0; k < 3; ++k) {
            double sr = 0, st = 0, srr = 0, srt = 0, n = 0;
            for (size_t pix = 0; pix < size_t(w) * h; ++pix) {
                if (r.outC[pix * 4 + 3] < 0.5f) continue;
                double rv = clampf(r.outC[pix * 4 + k], 0, 1), tv = gt[pix * 3 + k];
                sr += rv; st += tv; srr += rv * rv; srt += rv * tv; n += 1;
            }
            double g = 1, o = 0;
            if (n > 100) {
                double den = n * srr - sr * sr;
                if (fabs(den) > 1e-9) { g = (n * srt - sr * st) / den; o = (st - g * sr) / n; }
            }
            for (size_t pix = 0; pix < size_t(w) * h; ++pix) {
                double v = std::min(1.0, std::max(0.0, g * clampf(r.outC[pix * 4 + k], 0, 1) + o)) - gt[pix * 3 + k];
                sqA += v * v;
            }
        }
        e.psnrAligned = -10 * log10(std::max(sqA / (3 * np), 1e-10));
    }
    e.psnrCov = cov > 0 ? -10 * log10(std::max(covSq / (3 * cov), 1e-10)) : 0;
    e.coverage = alpha / np;
    e.depthErr = dn > 0 ? de / dn : 0;
    e.covDepthErr = cdn > 0 ? cde / cdn : 0;
    e.views = 1;
    imageQuality(r.outC, gt, w, h, &e.ssim, &e.sharp, &e.hfKeep, &e.grain);
    if (!dumpName.empty() && !cfg.dumpDir.empty()) {
        std::vector<float> both(size_t(w) * h * 2 * 3);
        for (size_t i = 0; i < size_t(w) * h; ++i)
            for (int k = 0; k < 3; ++k) {
                both[i * 3 + k] = r.outC[i * 4 + k];
                both[(size_t(w) * h + i) * 3 + k] = gt[i * 3 + k];
            }
        writePPM(cfg.dumpDir + "/" + dumpName + ".ppm", both, w, h * 2, 3);
    }
    return e;
}

// "floating grain" (EVAL_SHIMMER): render the view, and again with the camera moved 1 cm sideways; warp the second
// render back through the first one's depth. Detail that sits on its surface moves with it and cancels; grains at
// a wrong depth (or flickering sub-pixel splats) do not. Returns sum |Lap(A) - Lap(warp B)| / sum |Lap(photo)| over
// pixels covered in both (alpha > 0.9), grey, at the evaluation resolution.
static double shimmerMetric(const std::vector<Gauss>& G, Raster& r, const Intr& K, const Mat4& w2c,
                            const std::vector<float>& photo) {
    int w = r.W, h = r.H;
    size_t n = size_t(w) * h;
    Cam ca = makeCam(w2c, K);
    r.forward(G, ca, false, false, nullptr, 1 << 30);
    std::vector<float> A(n), dA(n), aA(n);
    for (size_t i = 0; i < n; ++i) {
        aA[i] = r.outC[i * 4 + 3];
        A[i] = (r.outC[i * 4] + r.outC[i * 4 + 1] + r.outC[i * 4 + 2]) / 3.0f;
        dA[i] = aA[i] > 0.5f ? r.outD[i] / aA[i] : 0.0f;
    }
    const float tx = 0.01f;
    Mat4 w2b = w2c;
    w2b.m[3] += tx;                                       // camera-side: p_c' = p_c + (tx, 0, 0)
    Cam cb = makeCam(w2b, K);
    r.forward(G, cb, false, false, nullptr, 1 << 30);
    std::vector<float> Bw(n, -1.0f);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            size_t i = size_t(y) * w + x;
            if (aA[i] < 0.9f || !(dA[i] > 0)) continue;
            float d = dA[i];
            float X = (x - K.cx) / K.fx * d + tx, Y = (y - K.cy) / K.fy * d, Z = d;
            float u = K.fx * X / Z + K.cx, v = K.fy * Y / Z + K.cy;
            int u0 = int(floor(u)), v0 = int(floor(v));
            if (u0 < 0 || v0 < 0 || u0 + 1 >= w || v0 + 1 >= h) continue;
            float au = u - u0, av = v - v0, acc = 0, aa = 1;
            for (int k = 0; k < 4; ++k) {
                int xx = u0 + (k & 1), yy = v0 + (k >> 1);
                size_t j = size_t(yy) * w + xx;
                float wt = ((k & 1) ? au : 1 - au) * ((k >> 1) ? av : 1 - av);
                acc += wt * (r.outC[j * 4] + r.outC[j * 4 + 1] + r.outC[j * 4 + 2]) / 3.0f;
                aa = min(aa, r.outC[j * 4 + 3]);
            }
            if (aa > 0.9f) Bw[i] = acc;
        }
    // at half resolution (2x2 means) like the kept / grain split, so the bilinear warp's own smoothing of the finest
    // band does not count as instability
    int w2 = w / 2, h2 = h / 2;
    std::vector<float> A2(size_t(w2) * h2), B2(size_t(w2) * h2, -1.0f), P2(size_t(w2) * h2);
    for (int y = 0; y < h2; ++y)
        for (int x = 0; x < w2; ++x) {
            size_t a = size_t(2 * y) * w + 2 * x, q[4] = {a, a + 1, a + w, a + w + 1}, o = size_t(y) * w2 + x;
            float sa = 0, sb = 0, sp = 0;
            bool ok = true;
            for (size_t j : q) {
                sa += A[j]; sp += (photo[j * 3] + photo[j * 3 + 1] + photo[j * 3 + 2]) / 3.0f;
                if (Bw[j] < 0) ok = false; else sb += Bw[j];
            }
            A2[o] = sa * 0.25f; P2[o] = sp * 0.25f;
            if (ok) B2[o] = sb * 0.25f;
        }
    double num = 0, den = 0;
    for (int y = 1; y < h2 - 1; ++y)
        for (int x = 1; x < w2 - 1; ++x) {
            size_t i = size_t(y) * w2 + x;
            if (B2[i] < 0 || B2[i - 1] < 0 || B2[i + 1] < 0 || B2[i - w2] < 0 || B2[i + w2] < 0) continue;
            float la = 4 * A2[i] - A2[i - 1] - A2[i + 1] - A2[i - w2] - A2[i + w2];
            float lb = 4 * B2[i] - B2[i - 1] - B2[i + 1] - B2[i - w2] - B2[i + w2];
            float lp = 4 * P2[i] - P2[i - 1] - P2[i + 1] - P2[i - w2] - P2[i + w2];
            num += fabs(la - lb); den += fabs(lp);
        }
    return den > 0 ? num / den : 0;
}

// ---------------------------------------------------------------- 3DGS PLY (as written by the app's PLYExporter)

static bool loadPLY(const std::string& path, std::vector<Gauss>& G) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    char line[512];
    std::vector<std::string> props;
    long count = 0;
    bool binary = false;
    while (fgets(line, sizeof(line), f)) {
        std::string l(line);
        if (l.rfind("format binary_little_endian", 0) == 0) binary = true;
        if (l.rfind("element vertex", 0) == 0) count = atol(l.c_str() + 15);
        if (l.rfind("property float", 0) == 0) {
            std::string n = l.substr(15);
            while (!n.empty() && (n.back() == '\n' || n.back() == '\r' || n.back() == ' ')) n.pop_back();
            props.push_back(n);
        }
        if (l.rfind("end_header", 0) == 0) break;
    }
    if (!binary || count <= 0) { fclose(f); return false; }
    auto idx = [&](const char* n) { for (size_t i = 0; i < props.size(); ++i) if (props[i] == n) return int(i); return -1; };
    int ix = idx("x"), iy = idx("y"), iz = idx("z"), io = idx("opacity"), is0 = idx("scale_0"), ir0 = idx("rot_0"), ic0 = idx("f_dc_0");
    if (ix < 0 || io < 0 || is0 < 0 || ir0 < 0 || ic0 < 0) { fclose(f); return false; }
    std::vector<float> row(props.size());
    const float C0 = 0.28209479177387814f;
    G.clear();
    for (long i = 0; i < count; ++i) {
        if (fread(row.data(), 4, row.size(), f) != row.size()) break;
        Gauss g{};
        g.px = row[ix]; g.py = row[iy]; g.pz = row[iz]; g.op = row[io];
        g.lsx = row[is0]; g.lsy = row[is0 + 1]; g.lsz = row[is0 + 2];
        g.qw = row[ir0]; g.qx = row[ir0 + 1]; g.qy = row[ir0 + 2]; g.qz = row[ir0 + 3];
        g.r = clampf(0.5f + C0 * row[ic0], 0, 1); g.g = clampf(0.5f + C0 * row[ic0 + 1], 0, 1); g.b = clampf(0.5f + C0 * row[ic0 + 2], 0, 1);
        G.push_back(g);
    }
    fclose(f);
    return true;
}

static bool savePLY(const std::string& path, const std::vector<Gauss>& G) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    const char* names[] = {"x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
                           "rot_0", "rot_1", "rot_2", "rot_3"};
    fprintf(f, "ply\nformat binary_little_endian 1.0\nelement vertex %zu\n", G.size());
    for (const char* n : names) fprintf(f, "property float %s\n", n);
    fprintf(f, "end_header\n");
    const float C0 = 0.28209479177387814f;
    for (const Gauss& g : G) {
        float row[14] = {g.px, g.py, g.pz, (g.r - 0.5f) / C0, (g.g - 0.5f) / C0, (g.b - 0.5f) / C0, g.op,
                         g.lsx, g.lsy, g.lsz, g.qw, g.qx, g.qy, g.qz};
        fwrite(row, 4, 14, f);
    }
    fclose(f);
    return true;
}

// ---------------------------------------------------------------- main loop (= MapTrainer)

struct Timing { double ingest = 0, densify = 0, fwd = 0, loss = 0, bwd = 0, adam = 0, prune = 0; };

static void usage() {
    printf("usage: splatsim <dataset dir> [options]\n"
           "  --mode 2|3            densification rules (v2 = LiDAR grid, >= 8 mm voxels; v3 = default)\n"
           "  --ipk N               training iterations per keyframe (default 10)\n"
           "  --refine N            iterations after the sequence, uniform keyframe sampling\n"
           "  --frames N            use the first N frames\n"
           "  --train WxH           training resolution (default 384x288)\n"
           "  --cull 0|1            LiDAR occlusion culling in training (default 1)\n"
           "  --freeze 0|1          RTG-style stable Gaussians (default 0)\n"
           "  --mask 0|1            train only tiles with high error (default 0)\n"
           "  --voxel MM            finest voxel (v3, default 2.5)\n"
           "  --footprint F         voxel / pixel footprint (v3, default 1.5)\n"
           "  --lrcolor X --lropacity X --lrscale X --lrpos X\n"
           "  --dump DIR            write PPM images (render above, ground truth below)\n"
           "  --eval-res WxH        extra evaluation resolution (default 640x480)\n"
           "  --ply FILE            start from a 3DGS PLY (e.g. map.ply from an app export)\n"
           "  --app / --app32       App v3.2 defaults (baseline); --app40: App v4.0 defaults (seeding study)\n"
           "  --save-ply FILE       write the final map (same format as the app's PLY export)\n"
           "  --verify N            check new seeds against the last N LiDAR frames (free space), --verify-fallback 0|1\n"
           "  --tsdf 1 --tsdf-seed 0 --tsdf-depth-target 0 --tsdf-carve 0.8   TSDF only for carving (v4.0)\n"
           "  --seed N              random generator seed (run-to-run variance)\n"
           "  --eval-only           only evaluate (with --ply: how the phone's map renders on its own keyframes)\n"
           "  --fallback-conf C     unobserved seeds may use LiDAR depth of confidence >= C (default off)\n"
           "  --edge-filter R       skip seeds at LiDAR depth edges (relative spread > R)\n"
           "  --random-bg 0|1       train against a random background colour (anti-transparency)\n"
           "  --far-fill M          camera-facing disks at M metres where LiDAR has no return (default off)\n"
           "  --mask-err E --explore P --full-every N   sparse tile training knobs (0.04 / 0.1 / 8)\n"
           "  --fallback-edge R     fallback (low-confidence) seeds need a 3x3 LiDAR spread <= R * depth\n"
           "  --carve K             at every prune remove floaters (LiDAR free-space test on K keyframes)\n"
           "  --carve-min N --carve-ratio R --carve-margin ABS,REL   floater test knobs (2 / 2.0 / 0.03,0.03)\n"
           "  --pose-refine 0|1     refine keyframe poses with the photometric + depth gradient (prototype)\n"
           "  --pose-lr T,R         pose Adam step sizes in m and rad (1e-4,1e-4); --pose-warmup N (10)\n"
           "  --eval-align N        align held-out poses with N pose-only steps before scoring (fair with --pose-refine)\n"
           "  --icp 0|1             frame-to-model LiDAR ICP when a keyframe is added (app default 1)\n"
           "  --ssim L              D-SSIM weight lambda (colour loss = (1-L) L1 + L (1 - SSIM)); app default 0.2\n"
           "  --infront 0|1         also seed the LiDAR surface where the map surface floats in front of it\n"
           "  --first N             start at frame N (skip e.g. a keyframe whose exported pose is stale)\n"
           "  --holdout-every N     frames with f %% N == N/2 are held out (needed for app exports, where every frame is a keyframe)\n"
           "  --app                 the app's defaults: --fallback-conf 0 --random-bg 1 --far-fill 5.5 --mask 1 --colorerr 0.2\n"
           "                        --infront 1 --carve 16\n"
           "                        (put further options after it to override)\n");
}

int main(int argc, char** argv) {
    if (argc < 2 || !strcmp(argv[1], "--help")) { usage(); return 0; }
    Settings cfg;
    std::string dir = argv[1];
    int evalW = 640, evalH = 480;
    std::string plyPath, savePlyPath;
    bool evalOnly = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* { if (i + 1 >= argc) { usage(); exit(1); } return argv[++i]; };
        if (a == "--app" || a == "--app32" || a == "--app40" || a == "--app50" || a == "--app51") {   // keep in sync with SLAMSettings (Settings.swift)
            // --app / --app32: v3.2 defaults (the official baseline); --app40: v4.0 defaults
            cfg.fallbackConf = 0;
            cfg.randomBg = true;
            cfg.farFill = 5.5f;
            cfg.tileMask = true;
            cfg.densifyColorErr = 0.2f;
            cfg.infront = true;
            cfg.carveViews = 16;
            if (a == "--app40" || a == "--app50" || a == "--app51") {
                cfg.voxelMin = 0.006f;                  // coarser, fainter seeds
                cfg.initOpacity = 0.3f;
                cfg.verifyFrames = 4;                   // multi-view seed check (incl. fallback seeds)
                cfg.verifyFallback = true;
                cfg.verifyMaxReject = 0.3f;
                cfg.tsdf = true;                        // TSDF only removes Gaussians in fused free space
                cfg.tsdfSeed = false;
                cfg.tsdfDepthTarget = false;
                cfg.tsdfCarve = 0.8f;
                cfg.tsdfCarveWeight = 3.0f;
            }
            if (a == "--app50" || a == "--app51") {     // v5.0: detail at display resolution + flying-pixel filter
                cfg.mixedFilter = 2;
                cfg.fallbackEdge = 0.05f;
                cfg.hrW = 960; cfg.hrH = 720;
                cfg.hrShare = 0.5f;
                cfg.detailMax = 400;
                cfg.poseRefine = true;
                cfg.poseCrop = true;
                cfg.poseLrT = 2e-4f; cfg.poseLrR = 2e-4f;
                cfg.hrDepthWeight = 0.1f;
            }
            if (a == "--app51") {                       // v5.1: detail seeds confirmed by other views, kept on their surface
                cfg.detailVerify = 3;
                cfg.detailPlanar = true;
            }
        }
        else if (a == "--mode") cfg.densifyMode = atoi(next());
        else if (a == "--ipk") cfg.itersPerKeyframe = float(atof(next()));
        else if (a == "--refine") cfg.refineIters = atoi(next());
        else if (a == "--tsdf") cfg.tsdf = atoi(next()) != 0;
        else if (a == "--tsdf-voxel") cfg.tsdfVoxel = float(atof(next()));
        else if (a == "--tsdf-trunc") cfg.tsdfTrunc = float(atof(next()));
        else if (a == "--tsdf-seed-weight") cfg.tsdfSeedWeight = float(atof(next()));
        else if (a == "--tsdf-depth-target") cfg.tsdfDepthTarget = atoi(next()) != 0;
        else if (a == "--tsdf-medium") cfg.tsdfMediumWeight = float(atof(next()));
        else if (a == "--tsdf-low") cfg.tsdfLowWeight = float(atof(next()));
        else if (a == "--tsdf-edge") cfg.tsdfEdge = float(atof(next()));
        else if (a == "--tsdf-carve") cfg.tsdfCarve = float(atof(next()));
        else if (a == "--tsdf-carve-weight") cfg.tsdfCarveWeight = float(atof(next()));
        else if (a == "--tsdf-lookahead") cfg.tsdfLookahead = atoi(next());
        else if (a == "--tsdf-provisional") cfg.tsdfProvisional = atoi(next()) != 0;
        else if (a == "--tsdf-gate-only") cfg.tsdfGateOnly = atoi(next()) != 0;
        else if (a == "--tsdf-seed") cfg.tsdfSeed = atoi(next()) != 0;
        else if (a == "--save-ply") savePlyPath = next();
        else if (a == "--tsdf-depth-conf") cfg.tsdfDepthConf = atoi(next()) != 0;
        else if (a == "--surfel") cfg.surfel = atoi(next()) != 0;
        else if (a == "--surfel-cell") cfg.surfelCell = float(atof(next()));
        else if (a == "--surfel-views") cfg.surfelMinViews = atoi(next());
        else if (a == "--surfel-baseline") cfg.surfelBaseline = float(atof(next()));
        else if (a == "--surfel-planar") cfg.surfelPlanar = float(atof(next()));
        else if (a == "--surfel-residual") cfg.surfelMaxResidual = float(atof(next()));
        else if (a == "--surfel-gate") cfg.surfelGate = atoi(next()) != 0;
        else if (a == "--verify") cfg.verifyFrames = atoi(next());
        else if (a == "--depth-align") cfg.depthAlign = atoi(next()) != 0;
        else if (a == "--seed") cfg.seed = unsigned(atoi(next()));
        else if (a == "--depth-align-max") cfg.depthAlignMax = float(atof(next()));
        else if (a == "--verify-tol") cfg.verifyTol = float(atof(next()));
        else if (a == "--verify-rel") cfg.verifyRel = float(atof(next()));
        else if (a == "--verify-baseline") cfg.verifyBaseline = float(atof(next()));
        else if (a == "--verify-defer") cfg.verifyDefer = atoi(next()) != 0;
        else if (a == "--verify-fallback") cfg.verifyFallback = atoi(next()) != 0;
        else if (a == "--verify-max-reject") cfg.verifyMaxReject = float(atof(next()));
        else if (a == "--surfel-gate-tol") cfg.surfelGateTol = float(atof(next()));
        else if (a == "--adc") cfg.adc = atoi(next()) != 0;
        else if (a == "--adc-interval") cfg.adcInterval = atoi(next());
        else if (a == "--adc-grad") cfg.adcGrad = float(atof(next()));
        else if (a == "--adc-split") cfg.adcSplitSize = float(atof(next()));
        else if (a == "--adc-growth") cfg.adcMaxGrowth = float(atof(next()));
        else if (a == "--adc-abs") cfg.adcAbs = atoi(next()) != 0;
        else if (a == "--adc-mincount") cfg.adcMinCount = atoi(next());
        else if (a == "--hr") { if (sscanf(next(), "%dx%d", &cfg.hrW, &cfg.hrH) != 2) return 1; }
        else if (a == "--hr-share") cfg.hrShare = float(atof(next()));
        else if (a == "--hr-keep") cfg.hrKeep = atoi(next());
        else if (a == "--hr-place") cfg.hrPlace = atoi(next());
        else if (a == "--hr-after") cfg.hrAfter = atoi(next());
        else if (a == "--hr-depthw") cfg.hrDepthWeight = float(atof(next()));
        else if (a == "--sh") gSh.deg = clampi(atoi(next()), 0, 2);
        else if (a == "--sh-lr") gSh.lr = float(atof(next()));
        else if (a == "--detail") cfg.detailMax = atoi(next());
        else if (a == "--detail-every") cfg.detailEvery = atoi(next());
        else if (a == "--detail-err") cfg.detailErr = float(atof(next()));
        else if (a == "--detail-tex") cfg.detailTex = float(atof(next()));
        else if (a == "--detail-voxel") cfg.detailVoxel = float(atof(next())) * 0.001f;
        else if (a == "--detail-scale") cfg.detailScale = float(atof(next()));
        else if (a == "--detail-opacity") cfg.detailOpacity = float(atof(next()));
        else if (a == "--detail-block") cfg.detailBlock = atoi(next());
        else if (a == "--detail-verify") cfg.detailVerify = atoi(next());
        else if (a == "--detail-verify-tol") cfg.detailVerifyTol = float(atof(next()));
        else if (a == "--detail-verify-need") cfg.detailVerifyNeed = atoi(next());
        else if (a == "--detail-planar") cfg.detailPlanar = atoi(next()) != 0;
        else if (a == "--blur-gate") cfg.blurGate = float(atof(next()));
        else if (a == "--blur-weight") cfg.blurWeight = float(atof(next()));
        else if (a == "--pose-crop") cfg.poseCrop = atoi(next()) != 0;
        else if (a == "--mask-quantile") cfg.maskQuantile = float(atof(next()));
        else if (a == "--mask-floor") cfg.maskFloor = float(atof(next()));
        else if (a == "--lr-decay") { if (sscanf(next(), "%d,%f", &cfg.lrDecaySteps, &cfg.lrDecayFloor) != 2) return 1; }
        else if (a == "--frames") cfg.maxFrames = atoi(next());
        else if (a == "--first") cfg.firstFrame = atoi(next());
        else if (a == "--train") { if (sscanf(next(), "%dx%d", &cfg.trainW, &cfg.trainH) != 2) return 1; }
        else if (a == "--fallback-edge") cfg.fallbackEdge = float(atof(next()));
        else if (a == "--carve") cfg.carveViews = atoi(next());
        else if (a == "--carve-min") cfg.carveMinViolations = atoi(next());
        else if (a == "--carve-ratio") cfg.carveSupportRatio = float(atof(next()));
        else if (a == "--carve-margin") { if (sscanf(next(), "%f,%f", &cfg.carveAbs, &cfg.carveRel) != 2) return 1; }
        else if (a == "--holdout-every") cfg.holdoutEvery = atoi(next());
        else if (a == "--infront") cfg.infront = atoi(next()) != 0;
        else if (a == "--ssim") cfg.ssimWeight = float(atof(next()));
        else if (a == "--icp") cfg.icp = atoi(next()) != 0;
        else if (a == "--pose-refine") cfg.poseRefine = atoi(next()) != 0;
        else if (a == "--pose-lr") { if (sscanf(next(), "%f,%f", &cfg.poseLrT, &cfg.poseLrR) != 2) return 1; }
        else if (a == "--pose-warmup") cfg.poseWarmup = atoi(next());
        else if (a == "--eval-align") cfg.evalAlign = atoi(next());
        else if (a == "--eval-res") { if (sscanf(next(), "%dx%d", &evalW, &evalH) != 2) return 1; }
        else if (a == "--cull") cfg.cull = atoi(next()) != 0;
        else if (a == "--freeze") cfg.freeze = atoi(next()) != 0;
        else if (a == "--freeze-after") cfg.freezeAfter = atoi(next());
        else if (a == "--freeze-err") cfg.freezeErr = float(atof(next()));
        else if (a == "--mask") cfg.tileMask = atoi(next()) != 0;
        else if (a == "--fallback-conf") cfg.fallbackConf = atoi(next());
        else if (a == "--newest-share") cfg.newestShare = float(atof(next()));
        else if (a == "--newest-iters") cfg.newestIters = atoi(next());
        else if (a == "--recent-share") cfg.recentShare = float(atof(next()));
        else if (a == "--edge-filter") cfg.edgeFilter = float(atof(next()));
        else if (a == "--mixed-filter") cfg.mixedFilter = atoi(next());
        else if (a == "--exposure") cfg.exposure = atoi(next()) != 0;
        else if (a == "--exposure-lr") { cfg.exposureLrA = float(atof(next())); cfg.exposureLrB = 0.1f * cfg.exposureLrA; }
        else if (a == "--far-fill") cfg.farFill = float(atof(next()));
        else if (a == "--random-bg") cfg.randomBg = atoi(next()) != 0;
        else if (a == "--nodepth-color") cfg.noDepthColorWeight = float(atof(next()));
        else if (a == "--minconf") cfg.minConfidence = unsigned(atoi(next()));
        else if (a == "--mask-err") cfg.tileMaskErr = float(atof(next()));
        else if (a == "--full-every") cfg.fullEvery = atoi(next());
        else if (a == "--explore") cfg.tileExplore = float(atof(next()));
        else if (a == "--voxel") cfg.voxelMin = float(atof(next())) * 0.001f;
        else if (a == "--footprint") cfg.footprintFactor = float(atof(next()));
        else if (a == "--tex-low") cfg.textureLow = float(atof(next()));
        else if (a == "--tex-high") cfg.textureHigh = float(atof(next()));
        else if (a == "--lrcolor") cfg.lrColor = float(atof(next()));
        else if (a == "--lropacity") cfg.lrOpacity = float(atof(next()));
        else if (a == "--lrscale") cfg.lrScale = float(atof(next()));
        else if (a == "--lrpos") cfg.lrPos = float(atof(next()));
        else if (a == "--opacity") cfg.initOpacity = float(atof(next()));
        else if (a == "--scale") cfg.scaleFactor = float(atof(next()));
        else if (a == "--depthw") cfg.depthWeight = float(atof(next()));
        else if (a == "--colorerr") cfg.densifyColorErr = float(atof(next()));
        else if (a == "--planar") cfg.largePlanar = atoi(next()) != 0;
        else if (a == "--stride") cfg.densifyStride = atoi(next());
        else if (a == "--prune") cfg.pruneInterval = atoi(next());
        else if (a == "--dump") {
            cfg.dumpDir = next();
            std::error_code ec;
            std::filesystem::create_directories(cfg.dumpDir, ec);
            if (ec) fprintf(stderr, "warning: cannot create %s: %s\n", cfg.dumpDir.c_str(), ec.message().c_str());
        }
        else if (a == "--ply") plyPath = next();
        else if (a == "--eval-only") evalOnly = true;
        else if (a == "--stats") cfg.statsEvery = atoi(next());
        else { printf("unknown option %s\n", a.c_str()); usage(); return 1; }
    }
    Dataset ds;
    if (!ds.open(dir)) { printf("cannot open dataset %s\n", dir.c_str()); return 1; }
    int frames = std::min(ds.n, cfg.maxFrames);
#ifdef _OPENMP
    printf("splatsim: %s, %d frames, camera %dx%d, LiDAR %dx%d, train %dx%d, densify v%d, cull %d, freeze %d, mask %d, %d threads\n",
           dir.c_str(), frames, ds.cw, ds.ch, ds.dw, ds.dh, cfg.trainW, cfg.trainH, cfg.densifyMode, cfg.cull, cfg.freeze,
           cfg.tileMask, omp_get_max_threads());
#endif

    std::vector<Gauss> G, M, V;
    std::vector<uint16_t> stab;
    std::vector<uint8_t> tag;
    gTag = &tag;
    G.reserve(cfg.capacity);
    if (!plyPath.empty()) {
        if (!loadPLY(plyPath, G)) { printf("cannot read %s\n", plyPath.c_str()); return 1; }
        M.assign(G.size(), Gauss{}); V.assign(G.size(), Gauss{}); stab.assign(G.size(), 0); tag.assign(G.size(), TAG_LOADED);
        printf("loaded %zu Gaussians from %s\n", G.size(), plyPath.c_str());
    }
    VoxelSet vox;
    std::vector<Keyframe> kfs;
    Raster raster(cfg.trainW, cfg.trainH);
    AdamP ap = adamParams(cfg);
    std::mt19937 rng(cfg.seed);
    std::uniform_real_distribution<float> U(0, 1);
    Timing tm;
    Work workSum;
    int iterations = 0;
    double iterBudget = 0;
    std::vector<uint8_t> color, conf;
    std::vector<float> ldepth;
    std::vector<int> heldOut;
    Mat4 lastKF{};
    bool haveKF = false;
    double lossL1 = 0, lossN = 0, trainCov = 0;
    std::vector<int> tileHist;
    double tileHistN = 0;

    long carvedTotal = 0;
    int icpTried = 0, icpApplied = 0;
    // latest accepted ICP offset in the world frame (corrected c2w x ARKit c2w^-1) = MapTrainer.worldCorrection
    Mat4 lastD{};
    for (int i = 0; i < 4; ++i) lastD.m[i * 5] = 1;
    std::vector<double> icpTrans, icpRot;
    SurfelGrid sgrid;
    long gatedViews = 0, gatedPlane = 0, mixedRejected = 0;
    std::vector<float> alignDeltas;
    // D': accept a LiDAR seed once its cell has enough independent views and the seed sits on the cell's plane
    SeedGate surfelGateFn = [&](const float pw[3], const float nw[3]) -> int {
        int ax = fabs(nw[0]) > fabs(nw[1]) ? (fabs(nw[0]) > fabs(nw[2]) ? 0 : 2) : (fabs(nw[1]) > fabs(nw[2]) ? 1 : 2);
        int axis = ax * 2 + (nw[ax] < 0 ? 1 : 0);
        auto it = sgrid.cells.find(SurfelGrid::key(int(floor(pw[0] / cfg.surfelCell)), int(floor(pw[1] / cfg.surfelCell)),
                                                   int(floor(pw[2] / cfg.surfelCell)), axis));
        if (it == sgrid.cells.end()) return 1;
        const SurfelCell& c = it->second;
        if (c.views < cfg.surfelMinViews || c.n < 3) return 1;
        double mu[3] = {c.s[0] / c.n, c.s[1] / c.n, c.s[2] / c.n};
        double nl = sqrt(double(c.ns[0]) * c.ns[0] + double(c.ns[1]) * c.ns[1] + double(c.ns[2]) * c.ns[2]);
        if (!(nl > 1e-9)) return 1;
        double nh[3] = {c.ns[0] / nl, c.ns[1] / nl, c.ns[2] / nl};
        double cxx = c.ss[0] / c.n - mu[0] * mu[0], cxy = c.ss[1] / c.n - mu[0] * mu[1], cxz = c.ss[2] / c.n - mu[0] * mu[2];
        double cyy = c.ss[3] / c.n - mu[1] * mu[1], cyz = c.ss[4] / c.n - mu[1] * mu[2], czz = c.ss[5] / c.n - mu[2] * mu[2];
        double vn = nh[0] * nh[0] * cxx + nh[1] * nh[1] * cyy + nh[2] * nh[2] * czz +
                    2 * (nh[0] * nh[1] * cxy + nh[0] * nh[2] * cxz + nh[1] * nh[2] * cyz);
        double dist = fabs((pw[0] - mu[0]) * nh[0] + (pw[1] - mu[1]) * nh[1] + (pw[2] - mu[2]) * nh[2]);
        return dist <= std::max(3.0 * sqrt(std::max(vn, 0.0)), double(cfg.surfelGateTol)) ? 0 : 2;
    };
    // D2: ring of recent LiDAR frames (the app keeps them as a small texture array, 256x192 half each)
    struct RecentDepth { std::vector<float> d; std::vector<uint8_t> c; Mat4 w2c; float cam[3]; Intr K; };
    std::vector<RecentDepth> recent;
    long verSupport = 0, verContra = 0, verNoInfo = 0, verFlushes = 0;
    auto pushRecent = [&](const std::vector<float>& d, const std::vector<uint8_t>& c, const Mat4& c2w, int frame) {
        if (cfg.verifyFrames <= 0) return;
        RecentDepth r;
        r.d = d; r.c = c; r.w2c = rigidInverse(c2w); r.K = ds.Kof(frame).scaled(ds.dw, ds.dh);
        r.cam[0] = float(c2w.m[3]); r.cam[1] = float(c2w.m[7]); r.cam[2] = float(c2w.m[11]);
        if (!recent.empty()) {          // keep only frames with some baseline to the newest kept one
            const RecentDepth& l = recent.back();
            float dx = r.cam[0] - l.cam[0], dy = r.cam[1] - l.cam[1], dz = r.cam[2] - l.cam[2];
            if (dx * dx + dy * dy + dz * dz < cfg.verifyBaseline * cfg.verifyBaseline) return;
        }
        recent.push_back(std::move(r));
        if (int(recent.size()) > cfg.verifyFrames) recent.erase(recent.begin());
    };
    SeedGate verifyGateFn = [&](const float pw[3], const float nw[3]) -> int {
        (void)nw;
        int support = 0, contra = 0;
        for (const RecentDepth& r : recent) {
            const double* m = r.w2c.m;
            float x = float(m[0] * pw[0] + m[1] * pw[1] + m[2] * pw[2] + m[3]);
            float y = float(m[4] * pw[0] + m[5] * pw[1] + m[6] * pw[2] + m[7]);
            float z = float(m[8] * pw[0] + m[9] * pw[1] + m[10] * pw[2] + m[11]);
            if (!(z > cfg.minDepth)) continue;
            int u = int(floor(r.K.fx * x / z + r.K.cx + 0.5f)), v = int(floor(r.K.fy * y / z + r.K.cy + 0.5f));
            if (u < 1 || v < 1 || u >= ds.dw - 1 || v >= ds.dh - 1) continue;
            float lo = 1e9f, hi = 0;
            int nv = 0;
            for (int oy = -1; oy <= 1; ++oy)
                for (int ox = -1; ox <= 1; ++ox) {
                    size_t i = size_t(v + oy) * ds.dw + (u + ox);
                    float dd = r.d[i];
                    if (!(dd > cfg.minDepth && dd < cfg.maxDepth) || r.c[i] < cfg.minConfidence) continue;
                    lo = std::min(lo, dd); hi = std::max(hi, dd); nv++;
                }
            if (nv < 3) continue;
            float tol = cfg.verifyTol + cfg.verifyRel * z;
            if (z < lo - tol) contra++;                 // in front of every surface this view measured: free space
            else if (z <= hi + tol) support++;          // on a measured surface
            // else: behind what this view saw (occluded there): no information
        }
        if (contra > support) { verContra++; return 2; }
        if (support == 0) { verNoInfo++; return cfg.verifyDefer ? 1 : 0; }
        verSupport++;
        return 0;
    };
    std::vector<float> gradAcc;
    std::vector<uint16_t> gradCnt;
    long adcAdded = 0, adcSplits = 0, surfelAdded = 0, hrCropsTotal = 0, detailAdded = 0;
    TSDF vol;
    vol.voxel = cfg.tsdfVoxel;
    vol.trunc = cfg.tsdfTrunc;
    vol.maxW = cfg.tsdfMaxWeight;
    long tsdfCarved = 0;
    int refreshCursor = 0;
    int tsdfIntegrated = -1;              // last dataset frame fused into the TSDF
    // ablation 2: TSDF confidence of each raw LiDAR pixel (consensus weight x agreement with the fused surface)
    auto depthConfidence = [&](const Keyframe& k, const Fused& F) {
        std::vector<float> c(k.rawDepth.size(), 0.0f);
        for (size_t i = 0; i < c.size(); ++i) {
            float raw = k.rawDepth[i], fd = F.depth[i];
            if (!(raw > 0) || !(fd > 0)) continue;
            float diff = fabs(raw - fd);
            float agree = diff <= cfg.tsdfConfAgree ? 1.0f
                        : (diff >= cfg.tsdfConfReject ? 0.0f : (cfg.tsdfConfReject - diff) / (cfg.tsdfConfReject - cfg.tsdfConfAgree));
            c[i] = min(1.0f, F.weight[i] / cfg.tsdfConfFull) * agree;
        }
        return c;
    };
    // fused depth as training target (0 where the TSDF has no surface yet), or (ablation 2) confidence weights
    auto refreshDepth = [&](Keyframe& k) {
        if (!cfg.tsdf || !(cfg.tsdfDepthTarget || cfg.tsdfDepthConf) || k.rawDepth.empty()) return;
        Fused F = tsdfRaycast(cfg, vol, k, k.rawDepth);
        if (cfg.tsdfDepthTarget) {
            k.depth = F.depth;
            for (float& d : k.depth) d = half(d);
        }
        if (cfg.tsdfDepthConf) k.depthConf = depthConfidence(k, F);
    };
    // tsdf_carve: Gaussians whose centre lies in well-observed fused free space
    auto tsdfCarve = [&]() {
        if (!cfg.tsdf || cfg.tsdfCarve <= 0) return;
        for (size_t i = 0; i < G.size(); ++i) {
            if (G[i].op < -15.0f) continue;
            float p[3] = {G[i].px, G[i].py, G[i].pz}, t, w;
            if (vol.sample(p, t, w) && w >= cfg.tsdfCarveWeight && t > cfg.tsdfCarve) { G[i].op = -20.0f; tsdfCarved++; }
        }
    };
    auto carve = [&](int nViews) {
        tsdfCarve();
        if (nViews <= 0 || kfs.empty()) { prune(cfg, G, M, V, stab, tag, vox); return; }
        std::vector<const Keyframe*> views;
        int n = int(kfs.size());
        if (n <= nViews) for (const Keyframe& k : kfs) views.push_back(&k);
        else {
            for (int k = n - nViews / 2; k < n; ++k) views.push_back(&kfs[k]);          // newest half
            while (int(views.size()) < nViews) views.push_back(&kfs[std::uniform_int_distribution<int>(0, n - nViews / 2 - 1)(rng)]);
        }
        std::vector<uint8_t> fl = findFloaters(cfg, G, tag, views, nullptr);
        for (size_t i = 0; i < G.size(); ++i) if (fl[i]) { G[i].op = -20.0f; carvedTotal++; }   // pruned below
        prune(cfg, G, M, V, stab, tag, vox);
    };

    auto trainIteration = [&](bool uniform) {
        int n = int(kfs.size());
        Keyframe* kf;
        if (uniform) kf = &kfs[std::uniform_int_distribution<int>(0, n - 1)(rng)];
        else {
            Keyframe& latest = kfs[n - 1];
            if (latest.iterations < cfg.newestIters && U(rng) < cfg.newestShare) kf = &latest;
            else if (U(rng) < cfg.recentShare) kf = &kfs[std::uniform_int_distribution<int>(std::max(0, n - 10), n - 1)(rng)];
            else kf = &kfs[std::uniform_int_distribution<int>(0, n - 1)(rng)];
        }
        // HR crop (--hr): a trainW x trainH window of the keyframe's high-resolution copy, placed where the HR
        // error is high (unknown cells first); same raster size, so the cost per iteration is unchanged
        bool crop = cfg.hrW > 0 && !kf->hrColor.empty() && kf->iterations >= cfg.hrAfter && U(rng) < cfg.hrShare;
        Keyframe ck;
        int cx0 = 0, cy0 = 0;
        if (crop) {
            int cellsX = (cfg.hrW + 31) / 32, cellsY = (cfg.hrH + 31) / 32;
            int cell = 0;
            if (cfg.hrPlace == 1) {
                double tot = 0;
                for (float e : kf->hrErr) tot += e < 0 ? 0.2 : e + 0.005;
                double r = U(rng) * tot;
                for (cell = 0; cell < int(kf->hrErr.size()) - 1; ++cell) {
                    float e = kf->hrErr[cell];
                    r -= e < 0 ? 0.2 : e + 0.005;
                    if (r <= 0) break;
                }
            } else cell = std::uniform_int_distribution<int>(0, cellsX * cellsY - 1)(rng);
            int ccx = (cell % cellsX) * 32 + 16 + int((U(rng) - 0.5f) * 32), ccy = (cell / cellsX) * 32 + 16 + int((U(rng) - 0.5f) * 32);
            cx0 = clampi(ccx - cfg.trainW / 2, 0, cfg.hrW - cfg.trainW);
            cy0 = clampi(ccy - cfg.trainH / 2, 0, cfg.hrH - cfg.trainH);
            ck.id = kf->id; ck.frame = kf->frame; ck.w2c = kf->w2c; ck.c2w = kf->c2w;
            ck.K = {kf->hrK.fx, kf->hrK.fy, kf->hrK.cx - cx0, kf->hrK.cy - cy0, cfg.trainW, cfg.trainH};
            ck.color.resize(size_t(cfg.trainW) * cfg.trainH * 3);
            ck.depth.resize(size_t(cfg.trainW) * cfg.trainH);
            for (int y = 0; y < cfg.trainH; ++y) {
                memcpy(&ck.color[size_t(y) * cfg.trainW * 3], &kf->hrColor[(size_t(y + cy0) * cfg.hrW + cx0) * 3], sizeof(float) * 3 * cfg.trainW);
                memcpy(&ck.depth[size_t(y) * cfg.trainW], &kf->hrDepth[size_t(y + cy0) * cfg.hrW + cx0], sizeof(float) * cfg.trainW);
            }
            for (int k = 0; k < 3; ++k) { ck.ea[k] = kf->ea[k]; ck.eb[k] = kf->eb[k]; }
            ck.colorW = kf->colorW;
            kf->hrCrops++;
            hrCropsTotal++;
        }
        Keyframe* tk = crop ? &ck : kf;
        Cam cam = makeCam(tk->w2c, tk->K);
        if (cfg.cull) raster.tileDepth(tk->depth, cfg);
        bool useMask = false;
        if (!crop && cfg.tileMask && !kf->tileErr.empty() && iterations % std::max(1, cfg.fullEvery) != 0) {
            int on = 0;
            float thr = cfg.tileMaskErr;
            if (cfg.maskQuantile > 0) {
                std::vector<float> es;
                for (float e : kf->tileErr) if (e >= 0) es.push_back(e);
                if (!es.empty()) {
                    size_t qi = std::min(es.size() - 1, size_t(cfg.maskQuantile * es.size()));
                    std::nth_element(es.begin(), es.begin() + qi, es.end());
                    thr = std::min(cfg.tileMaskErr, std::max(cfg.maskFloor, es[qi]));
                }
            }
            for (int t = 0; t < raster.numTiles; ++t) {
                float e = kf->tileErr[t];
                raster.tileOn[t] = (e < 0 || e > thr || U(rng) < cfg.tileExplore) ? 1 : 0;
                on += raster.tileOn[t];
            }
            useMask = on < raster.numTiles;
        }
        std::vector<uint8_t> frozen;
        if (cfg.freeze) {
            frozen.resize(G.size());
            for (size_t i = 0; i < G.size(); ++i) frozen[i] = stab[i] >= cfg.freezeAfter ? 1 : 0;
        }
        if (cfg.randomBg) for (int c = 0; c < 3; ++c) raster.bg[c] = U(rng);
        double t0 = now();
        raster.forward(G, cam, cfg.cull, useMask, cfg.freeze ? &frozen : nullptr, cfg.maxInstances);
        double t1 = now();
        std::vector<float> te;
        Settings lcfg = cfg;
        if (crop && cfg.hrDepthWeight >= 0) lcfg.depthWeight = cfg.hrDepthWeight;
        Raster::Loss L = raster.loss(*tk, lcfg, useMask, &te);
        if (crop) {
            int cellsX = (cfg.hrW + 31) / 32;
            std::vector<double> cs(kf->hrErr.size(), 0.0), cn(kf->hrErr.size(), 0.0);
            for (int t = 0; t < raster.numTiles; ++t) {
                int hx = cx0 + (t % raster.tilesX) * 16 + 8, hy = cy0 + (t / raster.tilesX) * 16 + 8;
                if (hx >= cfg.hrW || hy >= cfg.hrH) continue;
                int c = (hy / 32) * cellsX + hx / 32;
                cs[c] += te[t]; cn[c] += 1;
            }
            for (size_t c = 0; c < cs.size(); ++c) if (cn[c] > 0) kf->hrErr[c] = float(cs[c] / cn[c]);
        } else {
            if (kf->tileErr.empty()) kf->tileErr.assign(raster.numTiles, -1.0f);
            for (int t = 0; t < raster.numTiles; ++t) if (!useMask || raster.tileOn[t]) kf->tileErr[t] = te[t];
        }
        double t2 = now();
        float bgSave[3] = {raster.bg[0], raster.bg[1], raster.bg[2]};
        if (cfg.exposure)
            for (int k = 0; k < 3; ++k) raster.bg[k] = bgSave[k] / expf(kf->ea[k]);
        raster.backward(G);
        for (int k = 0; k < 3; ++k) raster.bg[k] = bgSave[k];
        if (cfg.exposure && kf->id > 0) {           // keyframe 0 fixes the map's colour scale
            kf->estep++;
            const double b1 = 0.9, b2 = 0.999;
            for (int k = 0; k < 6; ++k) {
                double gr = k < 3 ? L.gea[k] : L.geb[k - 3];
                kf->em[k] = b1 * kf->em[k] + (1 - b1) * gr;
                kf->ev[k] = b2 * kf->ev[k] + (1 - b2) * gr * gr;
                double mh = kf->em[k] / (1 - pow(b1, kf->estep)), vh = kf->ev[k] / (1 - pow(b2, kf->estep));
                double st = (k < 3 ? cfg.exposureLrA : cfg.exposureLrB) * mh / (sqrt(vh) + 1e-12);
                if (k < 3) kf->ea[k] = clampf(kf->ea[k] - float(st), -1.0f, 1.0f);
                else kf->eb[k - 3] = clampf(kf->eb[k - 3] - float(st), -0.2f, 0.2f);
            }
        }
        if (cfg.poseRefine && (!crop || cfg.poseCrop) && kf->id > 0 && kf->iterations >= cfg.poseWarmup) {
            double g6[6];
            poseGradient(G, raster, cam, g6);
            poseStep(kf->w2c, kf->pm, kf->pv, kf->pstep, g6, cfg.poseLrT, cfg.poseLrR);
            kf->c2w = rigidInverse(kf->w2c);
        }
        double t3 = now();
        if (cfg.adc && gradAcc.size() != G.size()) { gradAcc.resize(G.size(), 0.0f); gradCnt.resize(G.size(), 0); }
        adamStep(G, M, V, raster, cam, ap, cfg.freeze && !crop ? &stab : nullptr, cfg.freeze && !crop ? &kf->tileErr : nullptr, cfg,
                 cfg.adc ? &gradAcc : nullptr, cfg.adc ? &gradCnt : nullptr);
        if (crop && cfg.detailMax > 0 && kf->hrCrops % std::max(1, cfg.detailEvery) == 0)
            detailAdded += detailSeeds(cfg, ck, *kf, raster, G, M, V, stab, tag, vox, &kfs);
        double t4 = now();
        tm.fwd += t1 - t0; tm.loss += t2 - t1; tm.bwd += t3 - t2; tm.adam += t4 - t3;
        workSum.add(raster.work);
        if (tileHist.empty()) tileHist.assign(raster.numTiles, 0);
        {
            std::vector<int> pt = raster.work.perTile;
            std::sort(pt.begin(), pt.end());
            for (int t = 0; t < raster.numTiles; ++t) tileHist[t] += pt[t];
            tileHistN += 1;
        }
        lossL1 += L.pix > 0 ? L.l1 / (3 * L.pix) : 0; lossN += 1;
        trainCov += L.pix > 0 ? L.alpha / L.pix : 0;
        kf->iterations++;
        iterations++;
        if (cfg.adc && iterations % std::max(1, cfg.adcInterval) == 0) {
            int sp = 0;
            adcAdded += adcStep(cfg, G, M, V, stab, tag, gradAcc, gradCnt, cfg.trainW, &sp);
            adcSplits += sp;
            gradAcc.assign(G.size(), 0.0f);
            gradCnt.assign(G.size(), 0);
        }
        if (cfg.pruneInterval > 0 && iterations % cfg.pruneInterval == 0) {
            double t5 = now();
            if (cfg.carveViews > 0 || (cfg.tsdf && cfg.tsdfCarve > 0)) carve(cfg.carveViews);
            else prune(cfg, G, M, V, stab, tag, vox);
            if (cfg.adc) { gradAcc.assign(G.size(), 0.0f); gradCnt.assign(G.size(), 0); }
            tm.prune += now() - t5;
        }
    };

    auto report = [&](const char* tag) {
        double it = std::max(1, iterations);
        double perTileP50 = 0, perTileP90 = 0, perTileMax = 0;
        if (tileHistN > 0) {
            int nt = raster.numTiles;
            perTileP50 = tileHist[nt / 2] / tileHistN;
            perTileP90 = tileHist[std::min(nt - 1, nt * 9 / 10)] / tileHistN;
            perTileMax = tileHist[nt - 1] / tileHistN;
        }
        printf("%-10s kf %3d | it %5d | G %7zu | inst/it %7.0f vis/it %7.0f | tile p50 %4.0f p90 %4.0f max %5.0f | "
               "fwd %.1fM bwd %.1fM act %.1fM /it | L1 %.4f cov %.2f\n",
               tag, int(kfs.size()), iterations, G.size(), workSum.instances / it, workSum.visible / it,
               perTileP50, perTileP90, perTileMax, workSum.fwdSlots / it / 1e6, workSum.bwdSlots / it / 1e6,
               workSum.bwdActive / it / 1e6, lossN > 0 ? lossL1 / lossN : 0, lossN > 0 ? trainCov / lossN : 0);
        fflush(stdout);
    };

    double tStart = now();
    for (int f = std::max(0, cfg.firstFrame); f < frames; ++f) {
        const Mat4& P = ds.pose[f];
        if (cfg.holdoutEvery > 0 && f % cfg.holdoutEvery == cfg.holdoutEvery / 2) { heldOut.push_back(f); continue; }
        bool isKF = !haveKF;
        if (haveKF) {
            double dx = P.m[3] - lastKF.m[3], dy = P.m[7] - lastKF.m[7], dz = P.m[11] - lastKF.m[11];
            double dist = sqrt(dx * dx + dy * dy + dz * dz);
            isKF = dist > cfg.kfMinTranslation || rotationAngle(lastKF, P) > cfg.kfMinRotation;
        }
        if (!isKF) {
            if (cfg.holdoutEvery <= 0 && f % cfg.evalEvery == 0) { heldOut.push_back(f); continue; }
            if (cfg.verifyFrames > 0 && !evalOnly) {
                ds.read(f, color, ldepth, conf);
                pushRecent(ldepth, conf, P, f);
            }
            if ((cfg.surfel || cfg.surfelGate) && !evalOnly) {   // in-between frames count as observations (the app fuses them too)
                std::vector<uint64_t> tch;
                ds.read(f, color, ldepth, conf);
                surfelAggregate(cfg, sgrid, ldepth, conf, ds.dw, ds.dh, ds.Kof(f).scaled(ds.dw, ds.dh), P, f, tch);
            }
            continue;
        }
        haveKF = true;
        lastKF = P;
        if (evalOnly) {
            Keyframe kf;
            kf.id = int(kfs.size());
            kf.frame = f;
            kf.c2w = P;
            kf.w2c = rigidInverse(P);
            kf.K = ds.Kof(f).scaled(cfg.trainW, cfg.trainH);
            kfs.push_back(std::move(kf));
            continue;
        }
        double t0 = now();
        ds.read(f, color, ldepth, conf);
        Keyframe kf;
        kf.id = int(kfs.size());
        kf.frame = f;
        kf.c2w = P;
        kf.w2c = rigidInverse(P);
        kf.K = ds.Kof(f).scaled(cfg.trainW, cfg.trainH);
        ingest(cfg, ds, color, ldepth, conf, kf);
        std::vector<uint64_t> surfelTouched;
        if (cfg.surfel || cfg.surfelGate)
            surfelAggregate(cfg, sgrid, ldepth, conf, ds.dw, ds.dh, ds.Kof(f).scaled(ds.dw, ds.dh), kf.c2w, f, surfelTouched);
        Fused fz;
        if (cfg.tsdf) {
            if (f > tsdfIntegrated) {
                tsdfIntegrate(cfg, vol, ldepth, conf, ds.dw, ds.dh, ds.Kof(f).scaled(ds.dw, ds.dh), kf.c2w);
                tsdfIntegrated = f;
            }
            for (int g = tsdfIntegrated + 1, added = 0; g < frames && added < cfg.tsdfLookahead; ++g) {
                if (cfg.holdoutEvery > 0 && g % cfg.holdoutEvery == cfg.holdoutEvery / 2) continue;
                std::vector<uint8_t> c3, f3;
                std::vector<float> d3;
                ds.read(g, c3, d3, f3);
                tsdfIntegrate(cfg, vol, d3, f3, ds.dw, ds.dh, ds.Kof(g).scaled(ds.dw, ds.dh), ds.pose[g]);
                tsdfIntegrated = g;
                added++;
            }
            kf.rawDepth = kf.depth;
            fz = tsdfRaycast(cfg, vol, kf, kf.rawDepth);
            if (getenv("TSDF_DEBUG")) {
                int raw = 0, found = 0, w1 = 0, w2 = 0, foundNoRaw = 0;
                for (size_t i = 0; i < fz.depth.size(); ++i) {
                    bool r = kf.rawDepth[i] > 0;
                    raw += r;
                    if (fz.depth[i] > 0) { found++; if (!r) foundNoRaw++; if (fz.weight[i] >= 1) w1++; if (fz.weight[i] >= 2) w2++; }
                }
                std::vector<float> wgt = tsdfPrefilter(cfg, ldepth, conf, ds.dw, ds.dh);
                int lv = 0, lw = 0, lc[3] = {0, 0, 0};
                for (size_t i = 0; i < wgt.size(); ++i) {
                    if (ldepth[i] > cfg.minDepth && ldepth[i] < cfg.maxDepth) { lv++; lc[std::min<int>(conf[i], 2)]++; }
                    if (wgt[i] > 0) lw++;
                }
                std::vector<float> dd;
                for (size_t i = 0; i < fz.depth.size(); ++i)
                    if (kf.rawDepth[i] > 0 && fz.depth[i] > 0) dd.push_back(fz.depth[i] - kf.rawDepth[i]);
                std::sort(dd.begin(), dd.end());
                int far5 = 0, near5 = 0;
                for (float v : dd) { if (v > 0.05f) far5++; if (v < -0.05f) near5++; }
                std::vector<float> ad(dd.size());
                for (size_t i = 0; i < dd.size(); ++i) ad[i] = fabs(dd[i]);
                std::sort(ad.begin(), ad.end());
                printf("  dbg kf %d: train px raw %d found %d (w>=1 %d, w>=2 %d, no-raw %d) | lidar valid %d integrated %d conf l/m/h %d/%d/%d"
                       " | fused-raw median %+.1f mm |d| p50 %.1f p90 %.1f mm, fused >5cm in front %.1f%% behind %.1f%%\n",
                       kf.id, raw, found, w1, w2, foundNoRaw, lv, lw, lc[0], lc[1], lc[2],
                       dd.empty() ? 0 : dd[dd.size() / 2] * 1000, ad.empty() ? 0 : ad[ad.size() / 2] * 1000,
                       ad.empty() ? 0 : ad[ad.size() * 9 / 10] * 1000, dd.empty() ? 0 : 100.0 * near5 / dd.size(),
                       dd.empty() ? 0 : 100.0 * far5 / dd.size());
            }
            if (cfg.tsdfDepthTarget) {
                kf.depth = fz.depth;
                for (float& d : kf.depth) d = half(d);
            }
            if (cfg.tsdfDepthConf) kf.depthConf = depthConfidence(kf, fz);
        }
        double t1 = now();
        // render the map from the new keyframe (with culling, like the app), then densify
        Cam cam = makeCam(kf.w2c, kf.K);
        if (cfg.cull) raster.tileDepth(kf.depth, cfg);
        raster.forward(G, cam, cfg.cull, false, nullptr, cfg.maxInstances);
        if (cfg.icp && !G.empty()) {
            // Frame-to-model ICP against the map rendered at the ARKit pose, warm-started from the previous
            // keyframe's correction (ARKit offsets persist). The result is kept only if the map rendered at the
            // corrected pose also matches the keyframe image better than at the ARKit pose (photometric check:
            // guards against sliding along walls/floors, which geometry alone cannot see).
            int nA = 0, nC = 0;
            double eA = coveredL1(raster.outC, kf, cfg.trainW, cfg.trainH, &nA);
            double Rc[9], tc[3];
            Mat4 init = mul(rigidInverse(kf.c2w), mul(lastD, kf.c2w));     // world offset in this camera's frame
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) Rc[i * 3 + j] = init.m[i * 4 + j];
                tc[i] = init.m[i * 4 + 3];
            }
            IcpResult ir = icpAlign(cfg, raster.outC, raster.outD, kf, Rc, tc);
            icpTried++;
            bool use = false;
            double eC = 0;
            Mat4 T{};
            if (ir.applied) {
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < 3; ++j) T.m[i * 4 + j] = Rc[i * 3 + j];
                    T.m[i * 4 + 3] = tc[i];
                }
                T.m[15] = 1;
                Cam camC = makeCam(rigidInverse(mul(kf.c2w, T)), kf.K);
                if (cfg.cull) raster.tileDepth(kf.depth, cfg);
                raster.forward(G, camC, cfg.cull, false, nullptr, cfg.maxInstances);
                eC = coveredL1(raster.outC, kf, cfg.trainW, cfg.trainH, &nC);
                use = nC > nA / 2 && eC < eA * 0.98;
            }
            if (use) {
                icpApplied++;
                icpTrans.push_back(ir.transMm);
                icpRot.push_back(ir.rotDeg);
                Mat4 arkitC2W = kf.c2w;
                kf.c2w = mul(kf.c2w, T);
                kf.w2c = rigidInverse(kf.c2w);
                lastD = mul(kf.c2w, rigidInverse(arkitC2W));
                cam = makeCam(kf.w2c, kf.K);          // raster already holds the render at this pose
            } else if (ir.applied) {
                cam = makeCam(kf.w2c, kf.K);          // back to the ARKit pose for densification
                if (cfg.cull) raster.tileDepth(kf.depth, cfg);
                raster.forward(G, cam, cfg.cull, false, nullptr, cfg.maxInstances);
            }
            if (cfg.statsEvery > 0 && (int(kfs.size()) % cfg.statsEvery == 1 || ir.transMm > 15))
                printf("  icp kf %d: %s  inliers %d -> %d of %d (rank %d), rms %.1f -> %.1f mm, correction %.1f mm / %.2f deg, L1 %.4f -> %.4f\n",
                       int(kfs.size()), use ? "applied" : "kept ARKit", ir.inliers0, ir.inliers1, ir.sources, ir.rank,
                       ir.rms0 * 1000, ir.rms1 * 1000, ir.transMm, ir.rotDeg, eA, ir.applied ? eC : eA);
        }
        if (cfg.depthAlign && !G.empty()) {
            std::vector<float> diffs;
            for (size_t p = 0; p < kf.depth.size(); ++p) {
                float d = kf.depth[p], a = raster.outC[p * 4 + 3];
                if (!(d > cfg.minDepth) || a < 0.9f) continue;
                float r = raster.outD[p] / a - d;
                if (fabs(r) < 0.05f + 0.02f * d) diffs.push_back(r);
            }
            if (diffs.size() > 2000) {
                std::nth_element(diffs.begin(), diffs.begin() + diffs.size() / 2, diffs.end());
                float delta = clampf(diffs[diffs.size() / 2], -cfg.depthAlignMax, cfg.depthAlignMax);
                for (float& d : kf.depth) if (d > 0) d += delta;
                for (float& d : ldepth) if (d > 0) d += delta;
                alignDeltas.push_back(delta);
                if (cfg.statsEvery > 0 && int(kfs.size()) % cfg.statsEvery == 0)
                    printf("  align kf %zu: LiDAR offset to map %+.1f mm (%zu px)\n", kfs.size(), delta * 1000, diffs.size());
            }
        }
        if (cfg.exposure && !kfs.empty()) {
            // a new keyframe starts from its predecessor's exposure, then is aligned to the map where the map
            // already covers it (median photo / render per channel); the Adam steps in training refine it
            for (int k = 0; k < 3; ++k) { kf.ea[k] = kfs.back().ea[k]; kf.eb[k] = kfs.back().eb[k]; }
            std::vector<float> ratio[3];
            for (size_t p = 0; p < kf.depth.size(); ++p) {
                float a = raster.outC[p * 4 + 3];
                if (a < 0.95f) continue;
                for (int k = 0; k < 3; ++k) {
                    float c = raster.outC[p * 4 + k] / a, t = kf.color[p * 3 + k];
                    if (c > 0.05f && t > 0.02f && t < 0.98f) ratio[k].push_back(t / c);
                }
            }
            if (ratio[1].size() > 2000)
                for (int k = 0; k < 3; ++k) {
                    std::nth_element(ratio[k].begin(), ratio[k].begin() + ratio[k].size() / 2, ratio[k].end());
                    kf.ea[k] = clampf(logf(ratio[k][ratio[k].size() / 2]), -1.0f, 1.0f);
                    kf.eb[k] = 0;
                }
            if (cfg.statsEvery > 0 && int(kfs.size()) % cfg.statsEvery == 0)
                printf("  exposure kf %zu: gain %.2f %.2f %.2f\n", kfs.size(), expf(kf.ea[0]), expf(kf.ea[1]), expf(kf.ea[2]));
        }
        DensifyStats st = densify(cfg, ds, color, ldepth, conf, kf, raster, G, M, V, vox, stab, tag, cfg.tsdf && cfg.tsdfSeed ? &fz : nullptr,
                                  cfg.surfelGate ? &surfelGateFn : (cfg.verifyFrames > 0 ? &verifyGateFn : nullptr));
        gatedViews += st.gatedViews;
        gatedPlane += st.gatedPlane;
        mixedRejected += st.mixed;
        if (cfg.verifyFrames > 0) {
            static long s0 = 0, c0 = 0, n0 = 0;
            long ds = verSupport - s0, dc = verContra - c0, dn = verNoInfo - n0;
            s0 = verSupport; c0 = verContra; n0 = verNoInfo;
            long tot = ds + dc + dn;
            bool flush = cfg.verifyMaxReject > 0 && tot >= 2000 && double(dc) > cfg.verifyMaxReject * double(tot);
            if (getenv("VERIFY_DEBUG") || flush)
                printf("  verify kf %zu: checked %ld, rejected %ld (%.1f%%), confirmed %ld, unverifiable %ld, added %d%s\n",
                       kfs.size(), tot, dc, tot ? 100.0 * dc / tot : 0.0, ds, dn, st.added, flush ? " -> ring flushed" : "");
            if (flush) { recent.clear(); verFlushes++; }
        }
        if (cfg.surfel) {
            int a = surfelSpawn(cfg, sgrid, surfelTouched, ds, color, kf, G, M, V, stab, tag);
            st.added += a;
            surfelAdded += a;
        }
        double t2 = now();
        tm.ingest += t1 - t0;
        tm.densify += t2 - t1;
        pushRecent(ldepth, conf, kf.c2w, f);
        kfs.push_back(std::move(kf));
        if (cfg.blurGate > 0) {
            int n = int(kfs.size());
            for (int k = std::max(0, n - 4); k < n; ++k) {
                float ref = 0;
                for (int j = std::max(0, k - 3); j <= std::min(n - 1, k + 3); ++j) ref = max(ref, kfs[j].sharp);
                kfs[k].colorW = kfs[k].sharp < cfg.blurGate * ref ? cfg.blurWeight : 1.0f;
            }
        }
        if (cfg.hrKeep > 0 && int(kfs.size()) > cfg.hrKeep) {     // HR ring: older keyframes drop their HR copy
            Keyframe& old = kfs[kfs.size() - 1 - cfg.hrKeep];
            std::vector<float>().swap(old.hrColor); std::vector<float>().swap(old.hrDepth);
        }

        // colour probe (COLOR_PROBE=2,7): every 5 keyframes render fixed (held-out) viewpoints and report how the map's
        // colour there changes over the scan, relative to the photo of that view (the user's "the table's colour changes
        // after walking around the room"); mask = pixels covered at the probe's first render
        if (const char* cp = getenv("COLOR_PROBE")) {
            static std::map<int, std::vector<uint8_t>> masks;
            static std::map<int, double> first;
            if (kfs.size() % 5 == 0) {
                std::string list(cp);
                size_t pos = 0;
                while (pos < list.size()) {
                    size_t e = list.find(',', pos);
                    int pf = atoi(list.substr(pos, e == std::string::npos ? std::string::npos : e - pos).c_str());
                    pos = e == std::string::npos ? list.size() : e + 1;
                    if (pf < 0 || pf >= ds.n) continue;
                    Raster pr(320, 240);
                    Cam pc = makeCam(rigidInverse(ds.pose[pf]), ds.Kof(pf).scaled(320, 240));
                    pr.forward(G, pc, false, false, nullptr, 1 << 30);
                    std::vector<uint8_t> pcol; std::vector<float> pd; std::vector<uint8_t> pconf;
                    ds.read(pf, pcol, pd, pconf);
                    auto& mk = masks[pf];
                    bool init = mk.empty();
                    if (init) mk.assign(320 * 240, 0);
                    double sr[3] = {0, 0, 0}, sp[3] = {0, 0, 0}, nn = 0;
                    for (int y = 0; y < 240; ++y)
                        for (int x = 0; x < 320; ++x) {
                            size_t q = size_t(y) * 320 + x;
                            float a = pr.outC[q * 4 + 3];
                            if (init) mk[q] = a > 0.9f ? 1 : 0;
                            if (!mk[q] || a < 0.9f) continue;
                            float ph[3];
                            sampleRGB(pcol.data(), ds.cw, ds.ch, (x + 0.5f) / 320, (y + 0.5f) / 240, ph);
                            for (int k = 0; k < 3; ++k) { sr[k] += pr.outC[q * 4 + k] / a; sp[k] += ph[k]; }
                            nn += 1;
                        }
                    if (nn < 500) { if (init) mk.clear(); continue; }
                    double ratio = (sr[0] + sr[1] + sr[2]) / std::max(1e-9, sp[0] + sp[1] + sp[2]);
                    if (init) first[pf] = ratio;
                    printf("  probe frame %d at kf %zu: map/photo brightness %.3f (x%.3f vs first probe), map RGB %.3f %.3f %.3f\n", pf,
                           kfs.size(), ratio, ratio / first[pf], sr[0] / nn, sr[1] / nn, sr[2] / nn);
                }
            }
        }
        if (cfg.tsdf && (cfg.tsdfDepthTarget || cfg.tsdfDepthConf) && kfs.size() > 1) {
            // older keyframes see surfaces that later keyframes confirmed: re-raycast a few per keyframe
            for (int k = 0; k < cfg.tsdfRefreshPerKF; ++k) {
                refreshCursor = refreshCursor % int(kfs.size() - 1);
                refreshDepth(kfs[refreshCursor]);
                refreshCursor++;
            }
        }
        if (int(kfs.size()) > cfg.maxKeyframes) {
            int protect = std::min(20, int(kfs.size()) - 1);
            kfs.erase(kfs.begin() + std::uniform_int_distribution<int>(0, int(kfs.size()) - protect - 1)(rng));
        }
        if (cfg.tsdf && int(kfs.size()) % cfg.statsEvery == 1)
            printf("  tsdf: %zu blocks (%.0f MB as half2), carved %ld\n", vol.blocks.size(),
                   vol.blocks.size() * 512.0 * 4 / 1e6, tsdfCarved);
        if (int(kfs.size()) % cfg.statsEvery == 1 || getenv("TSDF_DEBUG"))
            printf("  kf %d (frame %d): +%d Gaussians (seeds %d: unobs %d, behind %d, colour %d, infront %d, refined %d) levels %d/%d/%d/%d/%d/%d\n",
                   int(kfs.size()) - 1, f, st.added, st.seeds, st.unobserved, st.behind, st.badColor, st.infront, st.refined,
                   st.levels[0], st.levels[1], st.levels[2], st.levels[3], st.levels[4], st.levels[5]);
        iterBudget += cfg.itersPerKeyframe;
        while (iterBudget >= 1.0) { trainIteration(false); iterBudget -= 1.0; }
        if (int(kfs.size()) % cfg.statsEvery == 0) report("mapping");
    }
    if (!evalOnly) report("mapped");
    double tMapped = now();

    // evaluation helper over train views (keyframes) and held-out views
    // floater census over (up to 80) keyframes with the same LiDAR free-space test the carving uses
    auto floaterReport = [&](const char* label) {
        if (kfs.empty() || kfs[0].depth.empty()) return;
        std::vector<const Keyframe*> views;
        int stepV = std::max(1, int(kfs.size()) / 80);
        for (size_t k = 0; k < kfs.size(); k += size_t(stepV)) views.push_back(&kfs[k]);
        FloaterReport R;
        findFloaters(cfg, G, tag, views, &R, true);     // census always against the raw LiDAR
        printf("FLOAT %-8s tested %d floaters %d (%.2f%%, opacity sum %.0f) | source lidar %d / fallback %d / far %d "
               "(of all: %d / %d / %d) | reason unobs %d behind %d colour %d infront %d | refined %d | carved so far %ld\n",
               label, R.tested, R.floaters, 100.0 * R.floaters / std::max(1, R.tested), R.opacitySum,
               R.src[0], R.src[1], R.src[2], R.srcAll[0], R.srcAll[1], R.srcAll[2],
               R.reason[1], R.reason[2], R.reason[3], R.reason[0], R.refined, carvedTotal);
        fflush(stdout);
    };
    auto evaluate = [&](const char* tag, bool dump) {
        Raster er(cfg.trainW, cfg.trainH), ef(evalW, evalH);
        EvalResult tr, ho, hoFull;
        std::vector<uint8_t> c2, cf2;
        std::vector<float> d2;
        int nk = int(kfs.size());
        int stepK = getenv("DUMP_ALL") ? 1 : std::max(1, nk / 25);   // DUMP_ALL=1: every keyframe (demo videos)
        int dumped = 0;
        EvalResult trFull;
        for (int k = 0; k < nk; k += stepK) {
            ds.read(kfs[k].frame, c2, d2, cf2);
            EvalResult e = evalView(cfg, ds, kfs[k].frame, G, er, c2, d2, cf2, "", &kfs[k].w2c);
            tr.psnr += e.psnr; tr.psnrCov += e.psnrCov; tr.coverage += e.coverage; tr.depthErr += e.depthErr;
            tr.covDepthErr += e.covDepthErr; tr.views++;
            if (heldOut.empty() || getenv("TRAIN_FULL")) {
                // app exports contain keyframes only: dump / full-resolution numbers from train views
                std::string name;
                if (dump && (getenv("DUMP_ALL") || (dumped < 4 && (k / stepK) % 6 == 0))) { name = std::string(tag) + "_kf" + std::to_string(k); dumped++; }
                EvalResult e2 = evalView(cfg, ds, kfs[k].frame, G, ef, c2, d2, cf2, name, &kfs[k].w2c);
                if (getenv("EVAL_PERVIEW"))
                    printf("  train %-8s frame %2d sharp %.5f w %.1f: @384 PSNR %.2f | @%d PSNR %.2f SSIM %.4f kept %.2f\n", tag, kfs[k].frame,
                           kfs[k].sharp, kfs[k].colorW, e.psnr, evalW, e2.psnr, e2.ssim, e2.hfKeep);
                trFull.psnr += e2.psnr; trFull.ssim += e2.ssim; trFull.sharp += e2.sharp; trFull.views++;
                trFull.hfKeep += e2.hfKeep; trFull.grain += e2.grain;
            }
        }
        double shimmerSum = 0; int shimmerN = 0;
        int stepH = std::max(1, int(heldOut.size()) / 25);
        for (size_t h = 0; h < heldOut.size(); h += stepH) {
            int f = heldOut[h];
            ds.read(f, c2, d2, cf2);
            Mat4 hw2c = rigidInverse(ds.pose[f]);
            if (cfg.evalAlign > 0) {
                // test-time pose alignment (map frozen): same for every configuration, so poses that the
                // map has been refined against are compared fairly with ARKit's held-out poses
                Keyframe hk;
                hk.frame = f;
                hk.K = ds.Kof(f).scaled(cfg.trainW, cfg.trainH);
                ingest(cfg, ds, c2, d2, cf2, hk);
                double pm[6] = {0}, pv[6] = {0};
                int ps = 0;
                for (int c = 0; c < 3; ++c) raster.bg[c] = 0.0f;
                for (int it = 0; it < cfg.evalAlign; ++it) {
                    Cam hc = makeCam(hw2c, hk.K);
                    raster.forward(G, hc, false, false, nullptr, cfg.maxInstances);
                    raster.loss(hk, cfg, false, nullptr);
                    raster.backward(G);
                    double g6[6];
                    poseGradient(G, raster, hc, g6);
                    poseStep(hw2c, pm, pv, ps, g6, cfg.poseLrT, cfg.poseLrR);
                }
                if (const char* af = getenv("EVAL_ALIGN_FULL")) {     // finish at eval resolution
                    Keyframe hf;
                    hf.frame = f;
                    hf.K = ds.Kof(f).scaled(evalW, evalH);
                    ingestAt(cfg, ds, c2, d2, cf2, evalW, evalH, hf.color, hf.depth);
                    double qm[6] = {0}, qv[6] = {0};
                    int qs = 0;
                    for (int c = 0; c < 3; ++c) ef.bg[c] = 0.0f;
                    for (int it = 0; it < atoi(af); ++it) {
                        Cam hc = makeCam(hw2c, hf.K);
                        ef.forward(G, hc, false, false, nullptr, 1 << 30);
                        ef.loss(hf, cfg, false, nullptr);
                        ef.backward(G);
                        double g6[6];
                        poseGradient(G, ef, hc, g6);
                        poseStep(hw2c, qm, qv, qs, g6, cfg.poseLrT * 0.3f, cfg.poseLrR * 0.3f);
                    }
                }
            }
            EvalResult e = evalView(cfg, ds, f, G, er, c2, d2, cf2, "", &hw2c);
            ho.psnr += e.psnr; ho.psnrCov += e.psnrCov; ho.coverage += e.coverage; ho.depthErr += e.depthErr;
            ho.covDepthErr += e.covDepthErr; ho.views++;
            std::string name;
            if (dump && dumped < 4 && h % (stepH * 6) == 0) { name = std::string(tag) + "_frame" + std::to_string(f); dumped++; }
            EvalResult e2 = evalView(cfg, ds, f, G, ef, c2, d2, cf2, name, &hw2c);
            if (getenv("EVAL_SHIMMER")) {
                std::vector<float> pc, pd;
                ingestAt(cfg, ds, c2, d2, cf2, evalW, evalH, pc, pd);
                double sh = shimmerMetric(G, ef, ds.Kof(f).scaled(evalW, evalH), hw2c, pc);
                shimmerSum += sh; shimmerN += 1;
                if (getenv("EVAL_PERVIEW")) printf("  shimmer %-8s frame %2d: %.3f\n", tag, f, sh);
            }
            if (getenv("EVAL_PERVIEW"))
                printf("  view %-8s frame %2d t=%5.1f s: PSNR %.2f aligned %.2f SSIM %.4f\n", tag, f, ds.ts[f] - ds.ts[0], e2.psnr,
                       e2.psnrAligned, e2.ssim);
            hoFull.psnr += e2.psnr; hoFull.ssim += e2.ssim; hoFull.sharp += e2.sharp; hoFull.views++;
            hoFull.fgFloat += e2.fgFloat; hoFull.flatErr += e2.flatErr; hoFull.hfKeep += e2.hfKeep; hoFull.grain += e2.grain;
            hoFull.psnrAligned += e2.psnrAligned;
        }
        auto avg = [](EvalResult& e) { if (e.views) { e.psnr /= e.views; e.psnrCov /= e.views; e.coverage /= e.views; e.depthErr /= e.views; e.covDepthErr /= e.views; } };
        avg(tr); avg(ho);
        if (hoFull.views) { hoFull.psnr /= hoFull.views; hoFull.ssim /= hoFull.views; hoFull.sharp /= hoFull.views;
                            hoFull.fgFloat /= hoFull.views; hoFull.flatErr /= hoFull.views;
                            hoFull.hfKeep /= hoFull.views; hoFull.grain /= hoFull.views; hoFull.psnrAligned /= hoFull.views; }
        if (heldOut.empty()) {
            if (trFull.views) { trFull.psnr /= trFull.views; trFull.ssim /= trFull.views; trFull.sharp /= trFull.views; }
            printf("EVAL %-8s train views: PSNR %.2f (covered %.2f) cov %.2f depth %.1f cm (geom %.1f cm) | @%dx%d PSNR %.2f SSIM %.4f detail %.2f | "
                   "held-out: none (every frame is a keyframe) | G %zu\n",
                   tag, tr.psnr, tr.psnrCov, tr.coverage, tr.depthErr * 100, tr.covDepthErr * 100, evalW, evalH,
                   trFull.psnr, trFull.ssim, trFull.sharp, G.size());
            fflush(stdout);
            return;
        }
        printf("EVAL %-8s train views: PSNR %.2f (covered %.2f) cov %.2f depth %.1f cm (geom %.1f cm) | held-out: PSNR %.2f (covered %.2f) cov %.2f | held-out @%dx%d PSNR %.2f SSIM %.4f detail %.2f (kept %.2f grain %.2f) fg-float %.2f%% flat-depth %.2f cm aligned PSNR %.2f | G %zu\n",
               tag, tr.psnr, tr.psnrCov, tr.coverage, tr.depthErr * 100, tr.covDepthErr * 100, ho.psnr, ho.psnrCov,
               ho.coverage, evalW, evalH, hoFull.psnr, hoFull.ssim, hoFull.sharp, hoFull.hfKeep, hoFull.grain,
               hoFull.fgFloat * 100, hoFull.flatErr * 100, hoFull.psnrAligned, G.size());
        if (shimmerN) printf("SHIMMER %-8s held-out @%dx%d: %.3f (1 cm sideways, |Lap(A) - Lap(warp B)| / |Lap(photo)|, %d views)\n",
                             tag, evalW, evalH, shimmerSum / shimmerN, shimmerN);
        if (trFull.views)   // TRAIN_FULL: how close the map gets to the photos it was trained on, at eval resolution
            printf("TRAINFULL %-8s @%dx%d PSNR %.2f SSIM %.4f kept %.2f grain %.2f (%d views)\n", tag, evalW, evalH,
                   trFull.psnr / trFull.views, trFull.ssim / trFull.views, trFull.hfKeep / trFull.views,
                   trFull.grain / trFull.views, trFull.views);
        fflush(stdout);
    };
    if ((cfg.carveViews > 0 || (cfg.tsdf && cfg.tsdfCarve > 0)) && !evalOnly) carve(cfg.carveViews);
    if (cfg.tsdf) printf("TSDF %zu blocks, %.0f MB (half2 per voxel), carved %ld Gaussians\n", vol.blocks.size(),
                         vol.blocks.size() * 512.0 * 4 / 1e6, tsdfCarved);
    if (cfg.icp && icpTried > 0) {
        auto med = [](std::vector<double> v) { if (v.empty()) return 0.0; std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        auto mx = [](const std::vector<double>& v) { double m = 0; for (double x : v) m = std::max(m, x); return m; };
        printf("ICP applied %d of %d keyframes | correction median %.1f mm (max %.1f) / %.2f deg (max %.2f)\n",
               icpApplied, icpTried, med(icpTrans), mx(icpTrans), med(icpRot), mx(icpRot));
    }
    // reference surface for MAPSTATS: TSDF of every frame of the sequence (evaluation only)
    TSDF refVol;
    RefPoints refPts, refPtsAll;
    refVol.voxel = 0.02f;
    refVol.trunc = 0.06f;
    refVol.maxW = 64.0f;
    if (!evalOnly) {
        Settings rc = cfg;
        rc.tsdfMediumWeight = 1.0f;
        rc.tsdfLowWeight = 0.5f;
        std::vector<uint8_t> c4, f4;
        std::vector<float> d4;
        for (int g = std::max(0, cfg.firstFrame); g < frames; ++g) {
            ds.read(g, c4, d4, f4);
            tsdfIntegrate(rc, refVol, d4, f4, ds.dw, ds.dh, ds.Kof(g).scaled(ds.dw, ds.dh), ds.pose[g]);
            std::vector<float> wgt = tsdfPrefilter(rc, d4, f4, ds.dw, ds.dh);
            Intr Kd = ds.Kof(g).scaled(ds.dw, ds.dh);
            const Mat4& c2w = ds.pose[g];
            for (int y = 0; y < ds.dh; ++y)
                for (int x = 0; x < ds.dw; ++x) {
                    size_t i = size_t(y) * ds.dw + x;
                    if (!(wgt[i] > 0.0f) || f4[i] < 1) continue;
                    float d = d4[i];
                    float pc[3] = {(float(x) - Kd.cx) / Kd.fx * d, (float(y) - Kd.cy) / Kd.fy * d, d}, pw[3];
                    for (int k = 0; k < 3; ++k)
                        pw[k] = float(c2w.m[k * 4] * pc[0] + c2w.m[k * 4 + 1] * pc[1] + c2w.m[k * 4 + 2] * pc[2] + c2w.m[k * 4 + 3]);
                    refPtsAll.add(pw);
                    if (wgt[i] >= 1.0f && f4[i] >= 2) refPts.add(pw);
                }
        }
    }
    if (cfg.surfel) {
        long pts[4] = {0, 0, 0, 0};
        for (auto& kv : sgrid.cells) pts[kv.second.n < 2 ? 0 : (kv.second.n < 4 ? 1 : (kv.second.n < 8 ? 2 : 3))]++;
        printf("SURFEL cells %zu (points <2 %ld, 2-4 %ld, 4-8 %ld, >=8 %ld), spawned %ld Gaussians | spawn rejections: views %ld, "
               "points %ld, normals %ld, thick %ld\n", sgrid.cells.size(), pts[0], pts[1], pts[2], pts[3], surfelAdded,
               gSpawnFail[0], gSpawnFail[1], gSpawnFail[2], gSpawnFail[3]);
    }
    if (cfg.adc) printf("ADC added %ld Gaussians (%ld splits, %ld clones)\n", adcAdded, adcSplits, adcAdded - adcSplits);
    if (cfg.mixedFilter > 0) printf("MIXED flying-pixel seeds skipped: %ld\n", mixedRejected);
    if (cfg.exposure && !kfs.empty()) {
        float lo = 1e9f, hi = 0;
        for (const Keyframe& k : kfs) { float g = expf(k.ea[1]); lo = std::min(lo, g); hi = std::max(hi, g); }
        printf("EXPOSURE per-keyframe green gain range %.2f .. %.2f (keyframe 0 = 1)\n", lo, hi);
    }
    if (cfg.depthAlign && !alignDeltas.empty()) {
        std::vector<float> a(alignDeltas);
        for (float& v : a) v = fabs(v);
        std::sort(a.begin(), a.end());
        printf("ALIGN %zu keyframes: |LiDAR offset to map| p50 %.1f p90 %.1f max %.1f mm\n", a.size(), a[a.size() / 2] * 1000,
               a[a.size() * 9 / 10] * 1000, a.back() * 1000);
    }
    if (cfg.verifyFrames > 0)
        printf("VERIFY last %d frames: LiDAR seeds confirmed %ld, rejected (free space in another view) %ld, unverifiable %ld (%s), "
               "ring flushes %ld\n", cfg.verifyFrames, verSupport, verContra, verNoInfo, cfg.verifyDefer ? "deferred" : "accepted",
               verFlushes);
    if (cfg.surfelGate) {
        long vh[4] = {0, 0, 0, 0}, nh[4] = {0, 0, 0, 0};
        for (auto& kv : sgrid.cells) {
            vh[std::min(kv.second.views, 3)]++;
            nh[kv.second.n < 3 ? 0 : kv.second.n < 8 ? 1 : kv.second.n < 20 ? 2 : 3]++;
        }
        printf("SURFEL-GATE cells %zu (views 0/1/2/3+: %ld/%ld/%ld/%ld; points <3/3-8/8-20/20+: %ld/%ld/%ld/%ld) | LiDAR seeds deferred "
               "(too few views) %ld, rejected (off the cell plane) %ld\n", sgrid.cells.size(), vh[0], vh[1], vh[2], vh[3],
               nh[0], nh[1], nh[2], nh[3], gatedViews, gatedPlane);
    }
    floaterReport("mapped");
    if (!evalOnly) mapStats("mapped", G, tag, refVol, &refPtsAll, &refPts);
    evaluate("mapped", true);
    if (cfg.refineIters > 0) {
        for (Keyframe& k : kfs) refreshDepth(k);          // final fused depth for every keyframe
        for (int i = 0; i < cfg.refineIters; ++i) trainIteration(true);
        if (cfg.carveViews > 0 || (cfg.tsdf && cfg.tsdfCarve > 0)) carve(cfg.carveViews);
        report("refined");
        floaterReport("refined");
        if (cfg.adc) printf("ADC added %ld Gaussians (%ld splits, %ld clones) incl. refinement\n", adcAdded, adcSplits, adcAdded - adcSplits);
        if (cfg.blurGate > 0) {
            int gated = 0;
            for (const Keyframe& k : kfs) gated += k.colorW < 1.0f;
            printf("BLUR gate %.2f: %d of %zu keyframes down-weighted:", cfg.blurGate, gated, kfs.size());
            for (const Keyframe& k : kfs) if (k.colorW < 1.0f) printf(" %d", k.frame);
            printf("\n");
        }
        if (gSh.deg > 0) {      // how much view dependence the map actually learned
            int K3 = gSh.K() * 3;
            size_t n = std::min(G.size(), gSh.c.size() / std::max(1, K3));
            double sabs = 0, smax = 0;
            for (size_t i = 0; i < n * K3; ++i) { sabs += fabs(gSh.c[i]); smax = std::max(smax, double(fabs(gSh.c[i]))); }
            printf("SH degree %d: mean |coef| %.4f, max %.3f over %zu Gaussians (lr %.1e)\n", gSh.deg, n ? sabs / (n * K3) : 0.0,
                   smax, n, gSh.lr);
        }
        if (cfg.hrW > 0) printf("HR crops %ld of %d iterations (%dx%d), detail seeds %ld (multi-view check: rejected %ld, no other view %ld)\n",
                                hrCropsTotal, iterations, cfg.hrW, cfg.hrH, detailAdded, gDetailRejected, gDetailNoView);
        mapStats("refined", G, tag, refVol, &refPtsAll, &refPts);
        evaluate("refined", true);
    }
    if (!savePlyPath.empty()) printf("%s %s\n", savePLY(savePlyPath, G) ? "saved" : "cannot write", savePlyPath.c_str());
    double it = std::max(1, iterations);
    printf("TIME (CPU, s) ingest %.1f densify %.1f | per iteration: fwd %.3f loss %.3f bwd %.3f adam %.3f | prune %.1f | total %.0f s (mapping %.0f s)\n",
           tm.ingest, tm.densify, tm.fwd / it, tm.loss / it, tm.bwd / it, tm.adam / it, tm.prune, now() - tStart, tMapped - tStart);
    printf("WORK per iteration: instances %.0f, visible Gaussians %.0f, fwd lane-slots %.2fM, bwd SG-slots %.2fM, bwd SG-reductions %.2fM\n",
           workSum.instances / it, workSum.visible / it, workSum.fwdSlots / it / 1e6, workSum.bwdSlots / it / 1e6, workSum.bwdActive / it / 1e6);
    return 0;
}
