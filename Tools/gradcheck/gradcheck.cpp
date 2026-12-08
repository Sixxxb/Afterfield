// Finite-difference check of the v7.0 2DGS + 4x4 GStex differentiable rasterizer used on-device.
#include <cmath>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <random>

#define float double
#define SP_TEX_FLOATS 48
#define SP_TEX_RADIUS 1.8
#define SP_LP_INV_VAR 2.0
static inline float min(float a, float b) { return a < b ? a : b; }
static inline float max(float a, float b) { return a > b ? a : b; }
static inline float clamp(float x, float a, float b) { return min(max(x, a), b); }
#include "../../SplatSLAM/Shaders/SplatMath.h"

struct Gauss {
    float v[14];
    float tex[48];
};
static const char* kNames[14] = {"px","py","pz","lsx","lsy","lsz","qw","qx","qy","qz","op","r","g","b"};

struct Cam {
    SMMat3 W; float tw[3];
    float fx, fy, cx, cy, nearZ, farZ;
    int width, height;
};

struct GradH {
    float g[13];
    float tex[48];
};

struct Scene {
    std::vector<Gauss> g;
    Cam cam;
    std::vector<float> wc;
    std::vector<float> wd;
    std::vector<float> td;
    std::vector<float> tileMax;
    float bg[3] = {0, 0, 0};
    float distWeight = 0.0;
    bool normDepth = false;
    bool useTex = false;
};

struct Binned {
    std::vector<SMSurfel2D> s;
    std::vector<int> minTx, minTy, maxTx, maxTy;
    std::vector<int> order;
};

static bool culled(const Scene& sc, const Binned& b, int i, int tile) {
    return !sc.tileMax.empty() && b.s[i].zFront > sc.tileMax[tile];
}

static Binned bin(const Scene& sc) {
    Binned b;
    const Cam& c = sc.cam;
    int n = (int)sc.g.size();
    int tilesX = (c.width + 15) / 16, tilesY = (c.height + 15) / 16;
    b.s.resize(n); b.minTx.resize(n); b.minTy.resize(n); b.maxTx.resize(n); b.maxTy.resize(n);
    for (int i = 0; i < n; ++i) {
        const float* v = sc.g[i].v;
        SMSurfel2D s = sm_preprocess_surfel(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10],
                                            c.W, c.tw[0], c.tw[1], c.tw[2], c.fx, c.fy, c.cx, c.cy, c.nearZ, c.farZ);
        b.s[i] = s;
        b.minTx[i] = b.maxTx[i] = b.minTy[i] = b.maxTy[i] = 0;
        if (s.valid == 0 || s.opacity < 1.0 / 255.0) continue;
        int x0 = std::max(0, std::min(tilesX, (int)floor(s.xMin / 16.0)));
        int x1 = std::max(0, std::min(tilesX, (int)floor(s.xMax / 16.0) + 1));
        int y0 = std::max(0, std::min(tilesY, (int)floor(s.yMin / 16.0)));
        int y1 = std::max(0, std::min(tilesY, (int)floor(s.yMax / 16.0) + 1));
        if (x0 >= x1 || y0 >= y1) continue;
        b.minTx[i] = x0; b.maxTx[i] = x1; b.minTy[i] = y0; b.maxTy[i] = y1;
        b.order.push_back(i);
    }
    std::stable_sort(b.order.begin(), b.order.end(), [&](int a, int c2) { return b.s[a].depth < b.s[c2].depth; });
    return b;
}

static std::vector<int> tileList(const Scene& sc, const Binned& b, int tx, int ty) {
    std::vector<int> l;
    int tilesX = (sc.cam.width + 15) / 16;
    for (int i : b.order)
        if (tx >= b.minTx[i] && tx < b.maxTx[i] && ty >= b.minTy[i] && ty < b.maxTy[i] &&
            !culled(sc, b, i, ty * tilesX + tx)) l.push_back(i);
    return l;
}

static void sampleTex(const float* tex, float u, float v, float out[3], int& x0, int& y0, float& fx, float& fy) {
    const float invSpan = 3.0 / (2.0 * SP_TEX_RADIUS);
    float tx = clamp((u + SP_TEX_RADIUS) * invSpan, 0.0, 3.0);
    float ty = clamp((v + SP_TEX_RADIUS) * invSpan, 0.0, 3.0);
    x0 = std::min((int)floor(tx), 2);
    y0 = std::min((int)floor(ty), 2);
    fx = tx - x0; fy = ty - y0;
    int i00 = (y0 * 4 + x0) * 3, i10 = (y0 * 4 + x0 + 1) * 3;
    int i01 = ((y0 + 1) * 4 + x0) * 3, i11 = ((y0 + 1) * 4 + x0 + 1) * 3;
    float w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
    for (int c = 0; c < 3; ++c)
        out[c] = w00 * tex[i00 + c] + w10 * tex[i10 + c] + w01 * tex[i01 + c] + w11 * tex[i11 + c];
}

static double renderLoss(const Scene& sc, std::vector<GradH>* grads) {
    Binned b = bin(sc);
    const Cam& c = sc.cam;
    double L = 0;
    if (grads) {
        grads->assign(sc.g.size(), GradH{});
        for (auto& gr : *grads) { for (int k = 0; k < 13; ++k) gr.g[k] = 0; for (int k = 0; k < 48; ++k) gr.tex[k] = 0; }
    }
    const float texScale = 3.0 / (2.0 * SP_TEX_RADIUS);
    for (int py = 0; py < c.height; ++py) for (int px = 0; px < c.width; ++px) {
        std::vector<int> list = tileList(sc, b, px / 16, py / 16);
        int pix = py * c.width + px;
        float T = 1, C[3] = {0, 0, 0}, D = 0, distS = 0, distQ = 0;
        int last = 0, cnt = 0;
        for (int j = 0; j < (int)list.size(); ++j) {
            int gi = list[j];
            const SMSurfel2D& s = b.s[gi];
            float invZ = 1.0 / s.h22, mx = s.h02 * invZ, my = s.h12 * invZ;
            float dxS = px - mx, dyS = py - my;
            float dScr2 = (dxS * dxS + dyS * dyS) * SP_LP_INV_VAR;
            float ax = px * s.h20 - s.h00, ay = px * s.h21 - s.h01, az = px * s.h22 - s.h02;
            float bx = py * s.h20 - s.h10, by = py * s.h21 - s.h11, bz = py * s.h22 - s.h12;
            float ku = ay * bz - az * by, kv = az * bx - ax * bz, kw = ax * by - ay * bx;
            float u = 0, v = 0, zHit = s.h22, dObj2 = 1e20;
            if (fabs(kw) > 1e-7) {
                u = ku / kw; v = kv / kw;
                zHit = s.h20 * u + s.h21 * v + s.h22;
                if (zHit > c.nearZ) dObj2 = u * u + v * v;
            }
            bool useObj = (dObj2 <= dScr2);
            float rho = useObj ? dObj2 : dScr2;
            if (rho > s.k2) continue;
            float alpha = min(0.99, s.opacity * exp(-0.5 * rho));
            if (alpha < 1.0 / 255.0) continue;
            float testT = T * (1 - alpha);
            if (testT < 0.0001) break;
            float w = alpha * T;
            float rgb[3] = {sc.g[gi].v[11], sc.g[gi].v[12], sc.g[gi].v[13]};
            if (sc.useTex) {
                float tr[3]; int x0, y0; float fx, fy;
                sampleTex(sc.g[gi].tex, useObj ? u : 0.0, useObj ? v : 0.0, tr, x0, y0, fx, fy);
                for (int k = 0; k < 3; ++k) rgb[k] += tr[k];
            }
            float zUse = useObj ? zHit : s.h22;
            for (int k = 0; k < 3; ++k) C[k] += rgb[k] * w;
            D += zUse * w;
            float sv = zUse / (zUse + 1.0);
            distS += sv * w;
            distQ += sv * sv * w;
            T = testT;
            last = j + 1;
            ++cnt;
        }
        float totalA = 1.0 - T;
        float distVar = (cnt >= 2) ? (totalA * distQ - distS * distS) : 0.0;
        for (int k = 0; k < 3; ++k) L += sc.wc[pix * 3 + k] * (C[k] + T * sc.bg[k]);
        float extraDT = sc.normDepth ? (sc.wd[pix] * sc.td[pix]) : 0.0;
        L += sc.wd[pix] * (sc.normDepth ? (D - totalA * sc.td[pix]) : D);
        if (distVar > 1e-9) L += sc.distWeight * distVar;
        if (!grads) continue;

        float dP[4] = {sc.wc[pix * 3], sc.wc[pix * 3 + 1], sc.wc[pix * 3 + 2], sc.wd[pix]};
        float accC[3] = {0, 0, 0}, accD = 0, lastAlpha = 0, lastColor[3] = {0, 0, 0}, lastDepth = 0;
        float bgDot = (sc.bg[0] * dP[0] + sc.bg[1] * dP[1] + sc.bg[2] * dP[2] + extraDT) * T;
        float lamDist = (sc.distWeight > 0 && distVar > 1e-9) ? sc.distWeight : 0.0;
        float sufDistDot = 0;
        for (int j = last - 1; j >= 0; --j) {
            int gi = list[j];
            const SMSurfel2D& s = b.s[gi];
            float invZ = 1.0 / s.h22, mx = s.h02 * invZ, my = s.h12 * invZ;
            float dxS = px - mx, dyS = py - my;
            float dScr2 = (dxS * dxS + dyS * dyS) * SP_LP_INV_VAR;
            float ax = px * s.h20 - s.h00, ay = px * s.h21 - s.h01, az = px * s.h22 - s.h02;
            float bx = py * s.h20 - s.h10, by = py * s.h21 - s.h11, bz = py * s.h22 - s.h12;
            float ku = ay * bz - az * by, kv = az * bx - ax * bz, kw = ax * by - ay * bx;
            float u = 0, v = 0, invKw = 0, zHit = s.h22, dObj2 = 1e20;
            if (fabs(kw) > 1e-7) {
                invKw = 1.0 / kw; u = ku * invKw; v = kv * invKw;
                zHit = s.h20 * u + s.h21 * v + s.h22;
                if (zHit > c.nearZ) dObj2 = u * u + v * v;
            }
            bool useObj = (dObj2 <= dScr2);
            float rho = useObj ? dObj2 : dScr2;
            if (rho > s.k2) continue;
            float G = exp(-0.5 * rho);
            float alpha = min(0.99, s.opacity * G);
            if (alpha < 1.0 / 255.0) continue;

            T = T / (1 - alpha);
            float w = alpha * T;
            float wRgb[3] = {w * dP[0], w * dP[1], w * dP[2]};
            GradH& gr = (*grads)[gi];
            gr.g[10] += wRgb[0]; gr.g[11] += wRgb[1]; gr.g[12] += wRgb[2];

            float rgb[3] = {sc.g[gi].v[11], sc.g[gi].v[12], sc.g[gi].v[13]};
            float gTexU = 0, gTexV = 0;
            if (sc.useTex) {
                float tr[3]; int x0, y0; float fx, fy;
                sampleTex(sc.g[gi].tex, useObj ? u : 0.0, useObj ? v : 0.0, tr, x0, y0, fx, fy);
                for (int k = 0; k < 3; ++k) rgb[k] += tr[k];
                int i00 = (y0 * 4 + x0) * 3, i10 = (y0 * 4 + x0 + 1) * 3;
                int i01 = ((y0 + 1) * 4 + x0) * 3, i11 = ((y0 + 1) * 4 + x0 + 1) * 3;
                float w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
                for (int k = 0; k < 3; ++k) {
                    gr.tex[i00 + k] += w00 * wRgb[k];
                    gr.tex[i10 + k] += w10 * wRgb[k];
                    gr.tex[i01 + k] += w01 * wRgb[k];
                    gr.tex[i11 + k] += w11 * wRgb[k];
                }
                if (useObj) {
                    float rawX = (u + SP_TEX_RADIUS) * texScale, rawY = (v + SP_TEX_RADIUS) * texScale;
                    const float* tp = sc.g[gi].tex;
                    if (rawX > 0.0 && rawX < 3.0) {
                        for (int k = 0; k < 3; ++k) {
                            float dx = (1 - fy) * (tp[i10 + k] - tp[i00 + k]) + fy * (tp[i11 + k] - tp[i01 + k]);
                            gTexU += wRgb[k] * dx * texScale;
                        }
                    }
                    if (rawY > 0.0 && rawY < 3.0) {
                        for (int k = 0; k < 3; ++k) {
                            float dy = (1 - fx) * (tp[i01 + k] - tp[i00 + k]) + fx * (tp[i11 + k] - tp[i10 + k]);
                            gTexV += wRgb[k] * dy * texScale;
                        }
                    }
                }
            }
            float zUse = useObj ? zHit : s.h22;
            float gZ = w * dP[3];
            for (int k = 0; k < 3; ++k) accC[k] = lastAlpha * lastColor[k] + (1 - lastAlpha) * accC[k];
            accD = lastAlpha * lastDepth + (1 - lastAlpha) * accD;
            lastAlpha = alpha;
            for (int k = 0; k < 3; ++k) lastColor[k] = rgb[k];
            lastDepth = zUse;
            float dLdAlpha = ((rgb[0] - accC[0]) * dP[0] + (rgb[1] - accC[1]) * dP[1] +
                              (rgb[2] - accC[2]) * dP[2] + (zUse - accD) * dP[3]) * T - bgDot / (1 - alpha);
            if (lamDist > 0.0) {
                float invZp1 = 1.0 / (zUse + 1.0), sv = zUse * invZp1;
                float dDist_dw = max(0.0, distQ + totalA * sv * sv - 2.0 * distS * sv);
                float dDist_dz = 2.0 * w * (totalA * sv - distS) * invZp1 * invZp1;
                gZ += lamDist * dDist_dz;
                dLdAlpha += lamDist * (T * dDist_dw - sufDistDot / (1 - alpha));
                sufDistDot += w * dDist_dw;
            }
            gr.g[9] += G * dLdAlpha;
            float dLdRho = -0.5 * s.opacity * G * dLdAlpha;
            if (useObj) {
                float gU = 2.0 * u * dLdRho + gTexU + gZ * s.h20;
                float gV = 2.0 * v * dLdRho + gTexV + gZ * s.h21;
                gr.g[6] += gZ * u; gr.g[7] += gZ * v; gr.g[8] += gZ;
                float gkx = gU * invKw, gky = gV * invKw, gkz = -(gU * u + gV * v) * invKw;
                float gax = by * gkz - bz * gky, gay = bz * gkx - bx * gkz, gaz = bx * gky - by * gkx;
                float gbx = gky * az - gkz * ay, gby = gkz * ax - gkx * az, gbz = gkx * ay - gky * ax;
                gr.g[0] -= gax; gr.g[1] -= gay; gr.g[2] -= gaz;
                gr.g[3] -= gbx; gr.g[4] -= gby; gr.g[5] -= gbz;
                gr.g[6] += px * gax + py * gbx;
                gr.g[7] += px * gay + py * gby;
                gr.g[8] += px * gaz + py * gbz;
            } else {
                float gMx = -2.0 * dxS * SP_LP_INV_VAR * dLdRho;
                float gMy = -2.0 * dyS * SP_LP_INV_VAR * dLdRho;
                gr.g[2] += gMx * invZ;
                gr.g[5] += gMy * invZ;
                gr.g[8] += gZ - (gMx * mx + gMy * my) * invZ;
            }
        }
    }
    return L;
}

static SMMat3 rotFromEuler(double a, double b, double c) {
    double ca = cos(a), sa = sin(a), cb = cos(b), sb = sin(b), cc = cos(c), s_c = sin(c);
    SMMat3 R;
    R.m00 = cc * cb; R.m01 = cc * sb * sa - s_c * ca; R.m02 = cc * sb * ca + s_c * sa;
    R.m10 = s_c * cb; R.m11 = s_c * sb * sa + cc * ca; R.m12 = s_c * sb * ca - cc * sa;
    R.m20 = -sb;      R.m21 = cb * sa;                 R.m22 = cb * ca;
    return R;
}

static int runCase(unsigned seed, int n, bool cull, bool background, double distWeight, bool normDepth, bool useTex) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> U(0, 1);
    Scene sc;
    Cam& c = sc.cam;
    c.width = 40; c.height = 36;
    c.fx = 38; c.fy = 40; c.cx = 19.3; c.cy = 17.6;
    c.nearZ = 0.05; c.farZ = 100;
    c.W = rotFromEuler(0.1, -0.2, 0.05);
    c.tw[0] = 0.1; c.tw[1] = -0.05; c.tw[2] = 0.2;
    auto toWorld = [&](double x, double y, double z, double* out) {
        double t0 = x - c.tw[0], t1 = y - c.tw[1], t2 = z - c.tw[2];
        out[0] = c.W.m00 * t0 + c.W.m10 * t1 + c.W.m20 * t2;
        out[1] = c.W.m01 * t0 + c.W.m11 * t1 + c.W.m21 * t2;
        out[2] = c.W.m02 * t0 + c.W.m12 * t1 + c.W.m22 * t2;
    };
    for (int i = 0; i < n; ++i) {
        Gauss g;
        double z = 1.0 + 2.0 * U(rng);
        double x = (U(rng) - 0.5) * 0.9 * z, y = (U(rng) - 0.5) * 0.9 * z;
        toWorld(x, y, z, g.v);
        double baseScale = 0.04 + 0.09 * U(rng);
        for (int k = 0; k < 3; ++k) g.v[3 + k] = log(baseScale * (0.5 + U(rng)));
        for (int k = 0; k < 4; ++k) g.v[6 + k] = U(rng) * 2 - 1;
        g.v[10] = -1.2 + 2.6 * U(rng);
        for (int k = 0; k < 3; ++k) g.v[11 + k] = 0.2 + 0.6 * U(rng);
        for (int k = 0; k < 48; ++k) g.tex[k] = useTex ? (U(rng) * 0.6 - 0.3) : 0.0;
        sc.g.push_back(g);
    }
    int np = c.width * c.height;
    sc.wc.resize(np * 3); sc.wd.resize(np);
    for (auto& w : sc.wc) w = U(rng) * 2 - 1;
    for (auto& w : sc.wd) w = (U(rng) * 2 - 1) * 0.3;
    if (background) for (auto& b : sc.bg) b = U(rng);
    sc.distWeight = distWeight;
    sc.normDepth = normDepth;
    sc.useTex = useTex;
    if (normDepth) { sc.td.resize(np); for (auto& d : sc.td) d = 1.0 + 2.0 * U(rng); }
    if (cull) {
        int numTiles = ((c.width + 15) / 16) * ((c.height + 15) / 16);
        sc.tileMax.resize(numTiles);
        for (auto& t : sc.tileMax) t = U(rng) < 0.25 ? 1e30 : (0.9 + 2.0 * U(rng));
    }

    std::vector<GradH> gH;
    renderLoss(sc, &gH);
    int bad = 0, checked = 0;
    double worst = 0;
    for (int i = 0; i < n; ++i) {
        const float* v = sc.g[i].v;
        const GradH& q = gH[i];
        SMGaussGrad a = sm_surfel_backward(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10],
                                           c.W, c.tw[0], c.tw[1], c.tw[2], c.fx, c.fy, c.cx, c.cy,
                                           q.g[0], q.g[1], q.g[2], q.g[3], q.g[4], q.g[5], q.g[6], q.g[7], q.g[8],
                                           q.g[9], q.g[10], q.g[11], q.g[12]);
        double an[14] = {a.dpx, a.dpy, a.dpz, a.dlsx, a.dlsy, a.dlsz, a.dqw, a.dqx, a.dqy, a.dqz,
                         a.dOpacityLogit, a.dr, a.dg, a.db};
        for (int k = 0; k < 14; ++k) {
            auto fdAt = [&](double eps) {
                Scene sp = sc, sm = sc;
                sp.g[i].v[k] += eps; sm.g[i].v[k] -= eps;
                return (renderLoss(sp, nullptr) - renderLoss(sm, nullptr)) / (2 * eps);
            };
            double fd = fdAt(1e-6);
            double err = fabs(fd - an[k]) / std::max(1e-7, fabs(fd) + fabs(an[k]));
            if (err > 1e-4 && fabs(fd - an[k]) > 1e-8) {
                // Retry at 1e-8 in case +-1e-6 straddled a hard cut (sort swap / T<1e-4 / alpha 1/255)
                double fd2 = fdAt(1e-8);
                double err2 = fabs(fd2 - an[k]) / std::max(1e-7, fabs(fd2) + fabs(an[k]));
                if (err2 < err) { fd = fd2; err = err2; }
            }
            ++checked;
            if (fabs(fd) + fabs(an[k]) < 1e-9) continue;
            worst = std::max(worst, err);
            if (err > 1e-4 && fabs(fd - an[k]) > 1e-8) {
                ++bad;
                if (bad <= 8) printf("  seed %u g%-2d %-3s analytic % .8e  fd % .8e  rel %.2e\n", seed, i, kNames[k], an[k], fd, err);
            }
        }
        if (useTex && i < 4) {
            for (int t = 0; t < 48; ++t) {
                const double eps = 1e-6;
                Scene sp = sc, sm = sc;
                sp.g[i].tex[t] += eps; sm.g[i].tex[t] -= eps;
                double fd = (renderLoss(sp, nullptr) - renderLoss(sm, nullptr)) / (2 * eps);
                double err = fabs(fd - q.tex[t]) / std::max(1e-7, fabs(fd) + fabs(q.tex[t]));
                ++checked;
                if (fabs(fd) + fabs(q.tex[t]) < 1e-9) continue;
                worst = std::max(worst, err);
                if (err > 1e-4 && fabs(fd - q.tex[t]) > 1e-8) {
                    ++bad;
                    if (bad <= 8) printf("  seed %u g%-2d tex[%d] analytic % .8e  fd % .8e  rel %.2e\n", seed, i, t, q.tex[t], fd, err);
                }
            }
        }
    }
    if (seed == 4) {
        double anP[6] = {0};
        for (int i = 0; i < n; ++i) {
            const float* v = sc.g[i].v;
            const GradH& q = gH[i];
            SMGaussGrad a = sm_surfel_backward(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10],
                                               c.W, c.tw[0], c.tw[1], c.tw[2], c.fx, c.fy, c.cx, c.cy,
                                               q.g[0], q.g[1], q.g[2], q.g[3], q.g[4], q.g[5], q.g[6], q.g[7], q.g[8],
                                               q.g[9], q.g[10], q.g[11], q.g[12]);
            anP[0] += a.poseWx; anP[1] += a.poseWy; anP[2] += a.poseWz;
            anP[3] += a.poseVx; anP[4] += a.poseVy; anP[5] += a.poseVz;
        }
        double worstPose = 0;
        for (int k = 0; k < 6; ++k) {
            const double eps = 1e-6;
            auto perturb = [&](double s) {
                Scene sc2 = sc;
                if (k >= 3) { sc2.cam.tw[k - 3] += s; }
                else {
                    double w[3] = {0, 0, 0}; w[k] = s;
                    double R[9] = {1, -w[2], w[1], w[2], 1, -w[0], -w[1], w[0], 1};
                    SMMat3 W0 = sc.cam.W, Wn;
                    double t0[3] = {sc.cam.tw[0], sc.cam.tw[1], sc.cam.tw[2]};
                    double Wm[9] = {W0.m00,W0.m01,W0.m02, W0.m10,W0.m11,W0.m12, W0.m20,W0.m21,W0.m22};
                    double Wr[9] = {};
                    for (int r = 0; r < 3; ++r) for (int co = 0; co < 3; ++co)
                        for (int m = 0; m < 3; ++m) Wr[r * 3 + co] += R[r * 3 + m] * Wm[m * 3 + co];
                    Wn = {Wr[0],Wr[1],Wr[2], Wr[3],Wr[4],Wr[5], Wr[6],Wr[7],Wr[8]};
                    sc2.cam.W = Wn;
                    for (int r = 0; r < 3; ++r) sc2.cam.tw[r] = R[r * 3 + 0] * t0[0] + R[r * 3 + 1] * t0[1] + R[r * 3 + 2] * t0[2];
                }
                return renderLoss(sc2, nullptr);
            };
            double fd = (perturb(eps) - perturb(-eps)) / (2 * eps);
            double err = fabs(fd - anP[k]) / std::max(1e-7, fabs(fd) + fabs(anP[k]));
            worstPose = std::max(worstPose, err);
            if (err > 1e-4) { ++bad; printf("  pose[%d] analytic %.8e fd %.8e rel %.2e\n", k, anP[k], fd, err); }
        }
        printf("  exact 2DGS 6-DoF pose gradient check: worst rel err %.3e\n", worstPose);
    }
    printf("case seed=%u n=%d cull=%d dist=%.2f normD=%d tex=%d: %d params checked, %d mismatches, worst rel err %.3e\n",
           seed, n, (int)cull, distWeight, (int)normDepth, (int)useTex, checked, bad, worst);
    return bad;
}

static int runCoplanarTest() {
    Scene sc;
    Cam& c = sc.cam;
    c.width = 32; c.height = 32; c.fx = 32; c.fy = 32; c.cx = 15.5; c.cy = 15.5;
    c.nearZ = 0.05; c.farZ = 100;
    c.W = {1,0,0, 0,1,0, 0,0,1}; c.tw[0] = c.tw[1] = c.tw[2] = 0;
    int np = c.width * c.height;
    sc.wc.assign(np * 3, 0.0); sc.wd.assign(np, 0.0);
    sc.distWeight = 1.0;

    double ang = 3.14159265358979323846 / 6.0;
    double qw = cos(0.5 * ang), qy = sin(0.5 * ang);
    double tx = cos(ang), tz = -sin(ang);
    auto makeS = [&](double sOff) {
        Gauss g{};
        g.v[0] = sOff * tx; g.v[1] = 0.0; g.v[2] = 1.3 + sOff * tz;
        g.v[3] = log(0.2); g.v[4] = log(0.2); g.v[5] = log(0.03);
        g.v[6] = qw; g.v[7] = 0; g.v[8] = qy; g.v[9] = 0;
        g.v[10] = 0.0; g.v[11] = g.v[12] = g.v[13] = 0.5;
        return g;
    };
    sc.g.push_back(makeS(-0.12));
    sc.g.push_back(makeS(+0.12));
    std::vector<GradH> gH;
    double L = renderLoss(sc, &gH);
    double maxG = 0;
    for (int i = 0; i < 2; ++i) for (int k = 0; k < 13; ++k) maxG = std::max(maxG, fabs(gH[i].g[k]));
    printf("coplanar tilted plane distortion test: L=%.3e max|grad|=%.3e (must be 0)\n", L, maxG);
    return (L < 1e-12 && maxG < 1e-12) ? 0 : 1;
}

int main() {
    int bad = 0;
    bad += runCase(1, 24, false, false, 0.0, false, false);
    bad += runCase(2, 35, true,  true,  0.0, false, false);
    bad += runCase(3, 35, false, true,  0.5, false, false);
    bad += runCase(4, 40, true,  true,  0.5, true,  true);
    bad += runCase(5, 45, true,  true,  0.8, true,  true);
    bad += runCoplanarTest();
    printf(bad == 0 ? "GRADCHECK PASSED\n" : "GRADCHECK: %d mismatches (see above)\n", bad);
    return bad == 0 ? 0 : 1;
}
