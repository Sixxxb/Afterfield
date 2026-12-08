// chunkcull.cpp — host check for the v8.1 display chunk frustum culling (Display.metal
// display_chunk_bounds / display_chunk_cull, DisplaySortReuse.swift DisplayChunkBounds.planes).
// Builds a room-sized map appended in keyframe-like batches, then for many random cameras checks
// that every Gaussian the display preprocess would keep (2DGS surfel path and EWA path) lies in a
// chunk that survives the frustum test, also after positions drift by less than the padding.
// Reports how many chunks / Gaussians the culled preprocess still has to touch.
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <random>
#include <algorithm>
#include <string>
static inline float min(float a, float b) { return a < b ? a : b; }
static inline float max(float a, float b) { return a > b ? a : b; }
static inline float min(double a, float b) { return min(float(a), b); }
static inline float max(double a, float b) { return max(float(a), b); }
static inline int min(int a, int b) { return a < b ? a : b; }
#include "../../SplatSLAM/Shaders/SplatMath.h"

static const int CHUNK = 256;
struct G { float p[3]; float ls[3]; float q[4]; float op; };
struct V3 { float x, y, z; };

// Same constants as display_chunk_bounds.
static void chunkBounds(const std::vector<G>& g, float padding, std::vector<float>& lo, std::vector<float>& hi) {
    int chunks = int((g.size() + CHUNK - 1) / CHUNK);
    lo.assign(chunks * 3, 1e30f); hi.assign(chunks * 3, -1e30f);
    for (size_t i = 0; i < g.size(); ++i) {
        const G& s = g[i];
        float opacity = 1.0f / (1.0f + std::exp(-s.op));
        float ls = max(s.ls[0], max(s.ls[1], s.ls[2]));
        float r = 3.5f * std::exp(min(ls, 2.0f)) + padding;
        if (!(opacity >= 1.0f / 255.0f)) continue;
        int c = int(i / CHUNK);
        for (int k = 0; k < 3; ++k) { lo[c*3+k] = min(lo[c*3+k], s.p[k] - r); hi[c*3+k] = max(hi[c*3+k], s.p[k] + r); }
    }
}

// Port of DisplayChunkBounds.planes (Swift).
static void planes(const float R[9], const float t[3], float fx, float fy, float cx, float cy, int W, int H,
                   float nearZ, float farZ, float out[6][4], float marginPx = 4) {
    float a = (-marginPx - cx) / fx, b = (W + marginPx - cx) / fx;
    float c = (-marginPx - cy) / fy, e = (H + marginPx - cy) / fy;
    float cam[6][4] = { {0,0,1,-nearZ}, {0,0,-1,farZ}, {1,0,-a,0}, {-1,0,b,0}, {0,1,-c,0}, {0,-1,e,0} };
    for (int p = 0; p < 6; ++p) {
        float n[3] = { cam[p][0], cam[p][1], cam[p][2] };
        for (int k = 0; k < 3; ++k) out[p][k] = n[0]*R[0*3+k] + n[1]*R[1*3+k] + n[2]*R[2*3+k];
        out[p][3] = n[0]*t[0] + n[1]*t[1] + n[2]*t[2] + cam[p][3];
    }
}

static bool chunkInside(const float pl[6][4], const float* lo, const float* hi) {
    if (!(lo[0] <= hi[0] && lo[1] <= hi[1] && lo[2] <= hi[2])) return false;
    for (int p = 0; p < 6; ++p) {
        float x = pl[p][0] >= 0 ? hi[0] : lo[0], y = pl[p][1] >= 0 ? hi[1] : lo[1], z = pl[p][2] >= 0 ? hi[2] : lo[2];
        if (pl[p][0]*x + pl[p][1]*y + pl[p][2]*z + pl[p][3] < 0) return false;
    }
    return true;
}

// Visibility exactly as display_preprocess / live_ewa_preprocess decide it.
static bool visibleSurfel(const G& g, const SMMat3& W, const float t[3], float fx, float fy, float cx, float cy,
                          int Wt, int Ht, float nearZ, float farZ) {
    SMSurfel2D s = sm_preprocess_surfel(g.p[0], g.p[1], g.p[2], g.ls[0], g.ls[1], g.ls[2], g.q[0], g.q[1], g.q[2], g.q[3],
                                        g.op, W, t[0], t[1], t[2], fx, fy, cx, cy, nearZ, farZ);
    if (s.valid == 0.0f || !(s.opacity >= 1.0f / 255.0f)) return false;
    return !(s.xMax < -1.0f || s.xMin > Wt + 1.0f || s.yMax < -1.0f || s.yMin > Ht + 1.0f);
}
static bool visibleEWA(const G& g, const SMMat3& W, const float t[3], float fx, float fy, float cx, float cy,
                       int Wt, int Ht, float limX, float limY, float nearZ, float farZ) {
    SMSplat2D s = sm_preprocess(g.p[0], g.p[1], g.p[2], g.ls[0], g.ls[1], g.ls[2], g.q[0], g.q[1], g.q[2], g.q[3],
                                g.op, W, t[0], t[1], t[2], fx, fy, cx, cy, limX, limY, nearZ, farZ);
    if (!(s.valid != 0.0f && s.opacity >= 1.0f / 255.0f && std::fabs(s.mx) < 1e6f && std::fabs(s.my) < 1e6f)) return false;
    float mid = 0.5f * (s.a + s.c);
    float rad = std::sqrt(max(0.25f * (s.a - s.c) * (s.a - s.c) + s.b * s.b, 0.0f));
    float l1 = mid + rad;
    float k2 = max(2.0f * std::log(255.0f * s.opacity), 0.0f);
    float r1 = min(std::sqrt(k2) * std::sqrt(l1), 4096.0f);
    return !(s.mx + r1 < -1.0f || s.mx - r1 > Wt + 1.0f || s.my + r1 < -1.0f || s.my - r1 > Ht + 1.0f);
}

static uint32_t spread3(uint32_t v) {
    v &= 1023u;
    v = (v | (v << 16)) & 0x030000FFu; v = (v | (v << 8)) & 0x0300F00Fu;
    v = (v | (v << 4)) & 0x030C30C3u; v = (v | (v << 2)) & 0x09249249u;
    return v;
}

int main(int argc, char** argv) {
    // --morton: what a spatially ordered map (e.g. Morton-sorted on compaction) would cull
    bool morton = argc > 1 && std::string(argv[1]) == "--morton";
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> U(0, 1);
    std::normal_distribution<float> N(0, 1);
    // A 6 x 2.6 x 5 m room scanned in 400 keyframe-like batches: each batch seeds surfels on the
    // walls / floor / furniture seen from one viewpoint, so chunks are spatially coherent but large.
    std::vector<G> g;
    const int batches = 400, perBatch = 500;
    for (int b = 0; b < batches; ++b) {
        V3 c = { -3 + 6 * U(rng), 0.2f + 2.2f * U(rng), -2.5f + 5 * U(rng) };   // centre of what this view saw
        float spread = 0.3f + 0.9f * U(rng);
        for (int k = 0; k < perBatch; ++k) {
            G s;
            s.p[0] = c.x + spread * N(rng); s.p[1] = c.y + 0.5f * spread * N(rng); s.p[2] = c.z + spread * N(rng);
            float base = std::log(0.004f + 0.03f * U(rng) * U(rng));
            s.ls[0] = base + 0.3f * N(rng); s.ls[1] = base + 0.3f * N(rng); s.ls[2] = std::log(1e-4f);
            float q[4] = { N(rng), N(rng), N(rng), N(rng) };
            float qn = std::sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
            for (int j = 0; j < 4; ++j) s.q[j] = q[j] / qn;
            s.op = U(rng) < 0.05f ? -7.0f : 3.0f * N(rng);            // a few near-transparent ones
            g.push_back(s);
        }
    }
    if (morton) {
        std::vector<std::pair<uint32_t, size_t>> order(g.size());
        for (size_t i = 0; i < g.size(); ++i) {
            auto q = [](float x, float a, float b) { return uint32_t(std::min(1023.0f, std::max(0.0f, (x - a) / (b - a) * 1023.0f))); };
            order[i] = { spread3(q(g[i].p[0], -6, 6)) | (spread3(q(g[i].p[1], -3, 5)) << 1) | (spread3(q(g[i].p[2], -6, 6)) << 2), i };
        }
        std::sort(order.begin(), order.end());
        std::vector<G> s(g.size());
        for (size_t i = 0; i < g.size(); ++i) s[i] = g[order[i].second];
        g.swap(s);
    }
    const float padding = 0.02f;
    std::vector<float> lo, hi;
    chunkBounds(g, padding, lo, hi);
    const int chunks = int(lo.size() / 3);

    // display target ~ 0.6 x 1206 x 2622 portrait
    const int Wt = 724, Ht = 1573;
    const float fx = 1150 * 0.6f * 1.08f, fy = fx, cx = 0.5f * (Wt - 1), cy = 0.5f * (Ht - 1);
    const float limX = 1.3f * max(cx + 0.5f, Wt - 0.5f - cx) / fx, limY = 1.3f * max(cy + 0.5f, Ht - 0.5f - cy) / fy;
    int failures = 0;
    double chunkFrac = 0, gaussFrac = 0, visFrac = 0;
    long missedSurfel = 0, missedEWA = 0, missedDrift = 0, missedNear = 0;
    const int cams = 300;
    for (int ci = 0; ci < cams; ++ci) {
        // random camera inside the room, random yaw, moderate pitch / roll
        float yaw = 6.2831853f * U(rng), pitch = 0.6f * (U(rng) - 0.5f), roll = 0.3f * (U(rng) - 0.5f);
        float C[3] = { -2.5f + 5 * U(rng), 0.8f + 1.0f * U(rng), -2 + 4 * U(rng) };
        // camera->world rotation (OpenCV: x right, y down, z forward)
        float cyw = std::cos(yaw), syw = std::sin(yaw), cp = std::cos(pitch), sp = std::sin(pitch), cr = std::cos(roll), sr = std::sin(roll);
        float fwd[3] = { syw * cp, -sp, cyw * cp };
        float right0[3] = { cyw, 0, -syw };
        float down0[3] = { fwd[1]*right0[2] - fwd[2]*right0[1], fwd[2]*right0[0] - fwd[0]*right0[2], fwd[0]*right0[1] - fwd[1]*right0[0] };
        float rgt[3], dwn[3];
        for (int k = 0; k < 3; ++k) { rgt[k] = cr * right0[k] + sr * down0[k]; dwn[k] = -sr * right0[k] + cr * down0[k]; }
        // world->camera rows R (rows = camera axes in world), t = -R C
        float R[9] = { rgt[0], rgt[1], rgt[2], dwn[0], dwn[1], dwn[2], fwd[0], fwd[1], fwd[2] };
        float t[3];
        for (int r = 0; r < 3; ++r) t[r] = -(R[r*3]*C[0] + R[r*3+1]*C[1] + R[r*3+2]*C[2]);
        SMMat3 Wm = { R[0], R[1], R[2], R[3], R[4], R[5], R[6], R[7], R[8] };
        const float nearZ = 0.05f, farZ = 100;
        float pl[6][4];
        planes(R, t, fx, fy, cx, cy, Wt, Ht, nearZ, farZ, pl);
        std::vector<char> keep(chunks);
        int kept = 0;
        for (int c = 0; c < chunks; ++c) { keep[c] = chunkInside(pl, &lo[c*3], &hi[c*3]); kept += keep[c]; }
        long vis = 0;
        for (size_t i = 0; i < g.size(); ++i) {
            bool vs = visibleSurfel(g[i], Wm, t, fx, fy, cx, cy, Wt, Ht, nearZ, farZ);
            bool ve = visibleEWA(g[i], Wm, t, fx, fy, cx, cy, Wt, Ht, limX, limY, nearZ, farZ);
            vis += vs;
            if (keep[i / CHUNK]) continue;
            // a culled visible splat is only tolerated within a few cm of the camera (near-plane fallback)
            float dz = R[6]*g[i].p[0] + R[7]*g[i].p[1] + R[8]*g[i].p[2] + t[2];
            bool near = dz < 0.15f;
            if (vs) { near ? ++missedNear : ++missedSurfel; }
            if (ve && !near) ++missedEWA;
            // drift: move the splat by up to the padding and test again
            G d = g[i];
            for (int k = 0; k < 3; ++k) d.p[k] += 0.98f * padding * (2 * U(rng) - 1) / 1.7320508f;
            if (!near && visibleSurfel(d, Wm, t, fx, fy, cx, cy, Wt, Ht, nearZ, farZ)) ++missedDrift;
        }
        chunkFrac += double(kept) / chunks;
        gaussFrac += double(kept) * CHUNK / g.size();
        visFrac += double(vis) / g.size();
    }
    std::printf("map %zu Gaussians (%s order), %d chunks, %d cameras\n", g.size(), morton ? "Morton" : "append", chunks, cams);
    std::printf("mean visible Gaussians      %5.1f %%\n", 100 * visFrac / cams);
    std::printf("mean chunks kept            %5.1f %%  (preprocess threads vs one per Gaussian)\n", 100 * chunkFrac / cams);
    std::printf("missed visible (surfel/EWA/drift): %ld / %ld / %ld, within 15 cm of the camera: %ld\n",
                missedSurfel, missedEWA, missedDrift, missedNear);
    if (missedSurfel || missedEWA || missedDrift) { std::printf("FAIL  chunk culling dropped visible splats\n"); failures++; }
    else std::printf("ok    chunk culling is conservative\n");
    return failures ? 1 : 0;
}
