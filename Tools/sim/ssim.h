// D-SSIM helpers shared by the simulator and Tools/gradcheck/ssimcheck.cpp. Mirrors the Metal kernels
// ssim_forward / ssim_backward in Optimize.metal:
//   one channel, 11x11 Gaussian window (sigma 1.5), zero padding outside the image (as in the 3DGS
//   reference implementation), C1 = 0.01^2, C2 = 0.03^2.
// forwardBackward() returns the mean SSIM over the image and, if dX != nullptr, d(mean SSIM)/dX.
//
//   mx = G*X, my = G*Y, mxx = G*X^2, myy = G*Y^2, mxy = G*XY
//   A1 = 2 mx my + C1, A2 = 2 (mxy - mx my) + C2, B1 = mx^2 + my^2 + C1, B2 = mxx - mx^2 + myy - my^2 + C2
//   S  = A1 A2 / (B1 B2)
//   dS/dmx  = 2 my (A2 - A1) / (B1 B2) - S (2 mx / B1 - 2 mx / B2)
//   dS/dmxx = -S / B2
//   dS/dmxy = 2 A1 / (B1 B2)
//   d mean(S) / dX_p = (1/N) [ G*(dS/dmx) + 2 X_p G*(dS/dmxx) + Y_p G*(dS/dmxy) ](p)    (G symmetric)
#pragma once
#include <cmath>
#include <vector>

namespace ssim {

static const int kRadius = 5;
static const double kC1 = 0.01 * 0.01, kC2 = 0.03 * 0.03;

inline const float* window() {
    static float k[11];
    static bool init = false;
    if (!init) {
        float s = 0;
        for (int i = 0; i < 11; ++i) { k[i] = std::exp(-0.5f * float((i - 5) * (i - 5)) / (1.5f * 1.5f)); s += k[i]; }
        for (float& v : k) v /= s;
        init = true;
    }
    return k;
}

// zero-padded separable blur
template <typename T>
inline void blur(const T* src, T* dst, int W, int H) {
    const float* k = window();
    std::vector<T> tmp(size_t(W) * H);
#pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            T a = 0;
            for (int t = -kRadius; t <= kRadius; ++t) {
                int xx = x + t;
                if (xx >= 0 && xx < W) a += T(k[t + kRadius]) * src[size_t(y) * W + xx];
            }
            tmp[size_t(y) * W + x] = a;
        }
#pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            T a = 0;
            for (int t = -kRadius; t <= kRadius; ++t) {
                int yy = y + t;
                if (yy >= 0 && yy < H) a += T(k[t + kRadius]) * tmp[size_t(yy) * W + x];
            }
            dst[size_t(y) * W + x] = a;
        }
}

template <typename T>
inline double forwardBackward(const T* X, const T* Y, int W, int H, T* dX) {
    size_t n = size_t(W) * H;
    std::vector<T> XX(n), YY(n), XY(n), mx(n), my(n), mxx(n), myy(n), mxy(n);
    for (size_t i = 0; i < n; ++i) { XX[i] = X[i] * X[i]; YY[i] = Y[i] * Y[i]; XY[i] = X[i] * Y[i]; }
    blur(X, mx.data(), W, H);
    blur(Y, my.data(), W, H);
    blur(XX.data(), mxx.data(), W, H);
    blur(YY.data(), myy.data(), W, H);
    blur(XY.data(), mxy.data(), W, H);
    std::vector<T> dmx(n), dmxx(n), dmxy(n);
    double sum = 0;
    for (size_t i = 0; i < n; ++i) {
        double ux = mx[i], uy = my[i];
        double A1 = 2 * ux * uy + kC1, A2 = 2 * (double(mxy[i]) - ux * uy) + kC2;
        double B1 = ux * ux + uy * uy + kC1, B2 = (double(mxx[i]) - ux * ux) + (double(myy[i]) - uy * uy) + kC2;
        double S = (A1 * A2) / (B1 * B2);
        sum += S;
        dmx[i] = T(2 * uy * (A2 - A1) / (B1 * B2) - S * (2 * ux / B1 - 2 * ux / B2));
        dmxx[i] = T(-S / B2);
        dmxy[i] = T(2 * A1 / (B1 * B2));
    }
    if (dX) {
        std::vector<T> gx(n), gxx(n), gxy(n);
        blur(dmx.data(), gx.data(), W, H);
        blur(dmxx.data(), gxx.data(), W, H);
        blur(dmxy.data(), gxy.data(), W, H);
        T inv = T(1) / T(n);
        for (size_t i = 0; i < n; ++i) dX[i] = (gx[i] + 2 * X[i] * gxx[i] + Y[i] * gxy[i]) * inv;
    }
    return sum / double(n);
}

}  // namespace ssim
