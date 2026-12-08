// SplatMath.h — 2D Gaussian Surfel Splatting (2DGS + GStex) math shared by the Metal kernels
// and the CPU finite-difference gradient check in Tools/gradcheck.
#ifndef SPLAT_MATH_H
#define SPLAT_MATH_H

#define SM_INLINE static inline

#ifndef SP_LP_INV_VAR
#define SP_LP_INV_VAR 2.0f
#endif

struct SMMat3 { float m00, m01, m02, m10, m11, m12, m20, m21, m22; };   // row major

struct SMSurfel2D {
    float h00, h01, h02;   // row 0 of H = K * [u_c, v_c, t]
    float h10, h11, h12;   // row 1 of H
    float h20, h21, h22;   // row 2 of H (h22 = center camera z)
    float mx, my;          // projected center (h02 / h22, h12 / h22)
    float depth;           // center camera z (= h22)
    float zFront;          // conservative front-most depth for tile occlusion culling
    float xMin, xMax;      // screen-space pixel AABB covering k*sigma ellipse and low-pass circle
    float yMin, yMax;
    float k2;              // 2 * log(255 * opacity)
    float opacity;
    float valid;           // 1 if visible
};

struct SMGaussGrad {
    float dpx, dpy, dpz;       // world position
    float dlsx, dlsy, dlsz;    // log scale (dlsz = 0 for 2D surfel)
    float dqw, dqx, dqy, dqz;  // raw (unnormalised) quaternion
    float dOpacityLogit;
    float dr, dg, db;          // base colour
    float poseVx, poseVy, poseVz;
    float poseWx, poseWy, poseWz;
};

SM_INLINE float sm_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

SM_INLINE float sm_quat_norm(float qw, float qx, float qy, float qz) {
    return sqrt(max(qw * qw + qx * qx + qy * qy + qz * qz, 1e-24f));
}

SM_INLINE SMMat3 sm_quat_to_rot(float r, float x, float y, float z) {
    SMMat3 R;
    R.m00 = 1.0f - 2.0f * (y * y + z * z);
    R.m01 = 2.0f * (x * y - r * z);
    R.m02 = 2.0f * (x * z + r * y);
    R.m10 = 2.0f * (x * y + r * z);
    R.m11 = 1.0f - 2.0f * (x * x + z * z);
    R.m12 = 2.0f * (y * z - r * x);
    R.m20 = 2.0f * (x * z - r * y);
    R.m21 = 2.0f * (y * z + r * x);
    R.m22 = 1.0f - 2.0f * (x * x + y * y);
    return R;
}

// Forward preprocess of one 2DGS surfel: computes homography H = K [u_c, v_c, t] and exact screen AABB.
SM_INLINE SMSurfel2D sm_preprocess_surfel(float px, float py, float pz,
                                          float lsx, float lsy, float lsz,
                                          float qw, float qx, float qy, float qz,
                                          float opacityLogit,
                                          SMMat3 W, float twx, float twy, float twz,
                                          float fx, float fy, float cx, float cy,
                                          float nearZ, float farZ) {
    SMSurfel2D o;
    o.valid = 0.0f;
    o.h00 = 0.0f; o.h01 = 0.0f; o.h02 = 0.0f;
    o.h10 = 0.0f; o.h11 = 0.0f; o.h12 = 0.0f;
    o.h20 = 0.0f; o.h21 = 0.0f; o.h22 = 0.0f;
    o.mx = 0.0f; o.my = 0.0f; o.depth = 0.0f; o.zFront = 0.0f;
    o.xMin = 0.0f; o.xMax = 0.0f; o.yMin = 0.0f; o.yMax = 0.0f;
    o.k2 = 0.0f; o.opacity = 0.0f;
    (void)lsz;

    float tx = W.m00 * px + W.m01 * py + W.m02 * pz + twx;
    float ty = W.m10 * px + W.m11 * py + W.m12 * pz + twy;
    float tz = W.m20 * px + W.m21 * py + W.m22 * pz + twz;
    if (!(tz > nearZ) || !(tz < farZ)) return o;

    float opacity = sm_sigmoid(opacityLogit);
    if (!(opacity >= (1.0f / 255.0f))) return o;
    float k2 = max(2.0f * log(255.0f * opacity), 0.0f);
    float k = sqrt(k2);

    float su = exp(lsx), sv = exp(lsy);
    float qn = sm_quat_norm(qw, qx, qy, qz);
    SMMat3 R = sm_quat_to_rot(qw / qn, qx / qn, qy / qn, qz / qn);

    float ucx = su * (W.m00 * R.m00 + W.m01 * R.m10 + W.m02 * R.m20);
    float ucy = su * (W.m10 * R.m00 + W.m11 * R.m10 + W.m12 * R.m20);
    float ucz = su * (W.m20 * R.m00 + W.m21 * R.m10 + W.m22 * R.m20);

    float vcx = sv * (W.m00 * R.m01 + W.m01 * R.m11 + W.m02 * R.m21);
    float vcy = sv * (W.m10 * R.m01 + W.m11 * R.m11 + W.m12 * R.m21);
    float vcz = sv * (W.m20 * R.m01 + W.m21 * R.m11 + W.m22 * R.m21);

    float h00 = fx * ucx + cx * ucz;
    float h01 = fx * vcx + cx * vcz;
    float h02 = fx * tx  + cx * tz;
    float h10 = fy * ucy + cy * ucz;
    float h11 = fy * vcy + cy * vcz;
    float h12 = fy * ty  + cy * tz;
    float h20 = ucz;
    float h21 = vcz;
    float h22 = tz;

    float invz = 1.0f / tz;
    float mx = h02 * invz;
    float my = h12 * invz;
    if (!(fabs(mx) < 1.0e6f) || !(fabs(my) < 1.0e6f)) return o;

    float zSpan = k * sqrt(h20 * h20 + h21 * h21);
    float rLP = sqrt(k2 / SP_LP_INV_VAR);
    float xMin = mx - rLP, xMax = mx + rLP;
    float yMin = my - rLP, yMax = my + rLP;

    if (tz - zSpan > 0.5f * nearZ) {
        float q22 = k2 * (h20 * h20 + h21 * h21) - h22 * h22;
        float invNegQ22 = -1.0f / q22;
        float q02 = k2 * (h00 * h20 + h01 * h21) - h02 * h22;
        float q00 = k2 * (h00 * h00 + h01 * h01) - h02 * h02;
        float cxB = -q02 * invNegQ22;
        float rxB = min(sqrt(max(0.0f, q02 * q02 - q00 * q22)) * invNegQ22, 4096.0f);

        float q12 = k2 * (h10 * h20 + h11 * h21) - h12 * h22;
        float q11 = k2 * (h10 * h10 + h11 * h11) - h12 * h12;
        float cyB = -q12 * invNegQ22;
        float ryB = min(sqrt(max(0.0f, q12 * q12 - q11 * q22)) * invNegQ22, 4096.0f);

        xMin = min(xMin, cxB - rxB);
        xMax = max(xMax, cxB + rxB);
        yMin = min(yMin, cyB - ryB);
        yMax = max(yMax, cyB + ryB);
    } else {
        const float cs[8] = { 1.0f, 0.70710678f, 0.0f, -0.70710678f, -1.0f, -0.70710678f, 0.0f, 0.70710678f };
        const float sn[8] = { 0.0f, 0.70710678f, 1.0f,  0.70710678f,  0.0f, -0.70710678f, -1.0f, -0.70710678f };
        float zFloor = max(0.5f * nearZ, 0.02f);
        for (int m = 0; m < 8; ++m) {
            float uu = k * cs[m], vv = k * sn[m];
            float zp = max(h20 * uu + h21 * vv + h22, zFloor);
            float xp = (h00 * uu + h01 * vv + h02) / zp;
            float yp = (h10 * uu + h11 * vv + h12) / zp;
            float xC = min(max(xp, mx - 4096.0f), mx + 4096.0f);
            float yC = min(max(yp, my - 4096.0f), my + 4096.0f);
            xMin = min(xMin, xC);
            xMax = max(xMax, xC);
            yMin = min(yMin, yC);
            yMax = max(yMax, yC);
        }
    }

    if (!(xMax > xMin) || !(yMax > yMin)) return o;

    o.h00 = h00; o.h01 = h01; o.h02 = h02;
    o.h10 = h10; o.h11 = h11; o.h12 = h12;
    o.h20 = h20; o.h21 = h21; o.h22 = h22;
    o.mx = mx; o.my = my;
    o.depth = tz;
    o.zFront = tz - zSpan;
    o.xMin = xMin; o.xMax = xMax;
    o.yMin = yMin; o.yMax = yMax;
    o.k2 = k2;
    o.opacity = opacity;
    o.valid = 1.0f;
    return o;
}

// Exact backward chain rule from per-surfel homography & colour gradients (dH0, dH1, dH2, dOpacity, dRGB).
SM_INLINE SMGaussGrad sm_surfel_backward(float px, float py, float pz,
                                         float lsx, float lsy, float lsz,
                                         float qw, float qx, float qy, float qz,
                                         float opacityLogit,
                                         SMMat3 W, float twx, float twy, float twz,
                                         float fx, float fy, float cx, float cy,
                                         float dH00, float dH01, float dH02,
                                         float dH10, float dH11, float dH12,
                                         float dH20, float dH21, float dH22,
                                         float dOpacity, float dR, float dG, float dBl) {
    (void)lsz;
    float tx = W.m00 * px + W.m01 * py + W.m02 * pz + twx;
    float ty = W.m10 * px + W.m11 * py + W.m12 * pz + twy;
    float tz = W.m20 * px + W.m21 * py + W.m22 * pz + twz;

    float su = exp(lsx), sv = exp(lsy);
    float qn = sm_quat_norm(qw, qx, qy, qz);
    float r = qw / qn, x = qx / qn, y = qy / qn, z = qz / qn;
    SMMat3 R = sm_quat_to_rot(r, x, y, z);

    float ucx = su * (W.m00 * R.m00 + W.m01 * R.m10 + W.m02 * R.m20);
    float ucy = su * (W.m10 * R.m00 + W.m11 * R.m10 + W.m12 * R.m20);
    float ucz = su * (W.m20 * R.m00 + W.m21 * R.m10 + W.m22 * R.m20);
    float vcx = sv * (W.m00 * R.m01 + W.m01 * R.m11 + W.m02 * R.m21);
    float vcy = sv * (W.m10 * R.m01 + W.m11 * R.m11 + W.m12 * R.m21);
    float vcz = sv * (W.m20 * R.m01 + W.m21 * R.m11 + W.m22 * R.m21);

    float gucx = fx * dH00;
    float gucy = fy * dH10;
    float gucz = cx * dH00 + cy * dH10 + dH20;

    float gvcx = fx * dH01;
    float gvcy = fy * dH11;
    float gvcz = cx * dH01 + cy * dH11 + dH21;

    float gtx  = fx * dH02;
    float gty  = fy * dH12;
    float gtz  = cx * dH02 + cy * dH12 + dH22;

    SMGaussGrad g;
    g.dpx = W.m00 * gtx + W.m10 * gty + W.m20 * gtz;
    g.dpy = W.m01 * gtx + W.m11 * gty + W.m21 * gtz;
    g.dpz = W.m02 * gtx + W.m12 * gty + W.m22 * gtz;

    float guwx = W.m00 * gucx + W.m10 * gucy + W.m20 * gucz;
    float guwy = W.m01 * gucx + W.m11 * gucy + W.m21 * gucz;
    float guwz = W.m02 * gucx + W.m12 * gucy + W.m22 * gucz;

    float gvwx = W.m00 * gvcx + W.m10 * gvcy + W.m20 * gvcz;
    float gvwy = W.m01 * gvcx + W.m11 * gvcy + W.m21 * gvcz;
    float gvwz = W.m02 * gvcx + W.m12 * gvcy + W.m22 * gvcz;

    g.dlsx = su * (guwx * R.m00 + guwy * R.m10 + guwz * R.m20);
    g.dlsy = sv * (gvwx * R.m01 + gvwy * R.m11 + gvwz * R.m21);
    g.dlsz = 0.0f;

    float g00 = su * guwx, g10 = su * guwy, g20 = su * guwz;
    float g01 = sv * gvwx, g11 = sv * gvwy, g21 = sv * gvwz;
    float dqwU = 2.0f * (-z * g01 + z * g10 - y * g20 + x * g21);
    float dqxU = 2.0f * ( y * g01 + y * g10 - 2.0f * x * g11 + z * g20 + r * g21);
    float dqyU = 2.0f * (-2.0f * y * g00 + x * g01 + x * g10 - r * g20 + z * g21);
    float dqzU = 2.0f * (-2.0f * z * g00 - r * g01 + r * g10 - 2.0f * z * g11 + x * g20 + y * g21);

    float dotqd = r * dqwU + x * dqxU + y * dqyU + z * dqzU;
    float invn = 1.0f / qn;
    g.dqw = (dqwU - r * dotqd) * invn;
    g.dqx = (dqxU - x * dotqd) * invn;
    g.dqy = (dqyU - y * dotqd) * invn;
    g.dqz = (dqzU - z * dotqd) * invn;

    float o = sm_sigmoid(opacityLogit);
    g.dOpacityLogit = dOpacity * o * (1.0f - o);
    g.dr = dR;
    g.dg = dG;
    g.db = dBl;

    g.poseVx = gtx;
    g.poseVy = gty;
    g.poseVz = gtz;
    g.poseWx = (ty * gtz - tz * gty) + (ucy * gucz - ucz * gucy) + (vcy * gvcz - vcz * gvcy);
    g.poseWy = (tz * gtx - tx * gtz) + (ucz * gucx - ucx * gucz) + (vcz * gvcx - vcx * gvcz);
    g.poseWz = (tx * gty - ty * gtx) + (ucx * gucy - ucy * gucx) + (vcx * gvcy - vcy * gvcx);
    return g;
}


#if !defined(__METAL_VERSION__) || defined(SP_LIVE_EWA)
// The v4 elliptical covariance projection is shared by the live display LOD and CPU baselines.
struct SMSym3 { float xx, xy, xz, yy, yz, zz; };
struct SMProj {
    float T00, T01, T02, T10, T11, T12;
    float u, v, clampX, clampY, a, b, c;
};
struct SMSplat2D {
    float mx, my, depth, A, B, C, a, b, c, opacity, valid;
};
struct SMProjGrad { SMSym3 dS; float dtx, dty, dtz; };
struct SMCovGrad  { float dsx, dsy, dsz, dqw, dqx, dqy, dqz; };

SM_INLINE SMSym3 sm_cov3d(float sx, float sy, float sz, SMMat3 R) {
    float s0 = sx * sx, s1 = sy * sy, s2 = sz * sz;
    SMSym3 c;
    c.xx = R.m00 * R.m00 * s0 + R.m01 * R.m01 * s1 + R.m02 * R.m02 * s2;
    c.xy = R.m00 * R.m10 * s0 + R.m01 * R.m11 * s1 + R.m02 * R.m12 * s2;
    c.xz = R.m00 * R.m20 * s0 + R.m01 * R.m21 * s1 + R.m02 * R.m22 * s2;
    c.yy = R.m10 * R.m10 * s0 + R.m11 * R.m11 * s1 + R.m12 * R.m12 * s2;
    c.yz = R.m10 * R.m20 * s0 + R.m11 * R.m21 * s1 + R.m12 * R.m22 * s2;
    c.zz = R.m20 * R.m20 * s0 + R.m21 * R.m21 * s1 + R.m22 * R.m22 * s2;
    return c;
}
SM_INLINE SMProj sm_project_cov(SMSym3 S, float tx, float ty, float tz, SMMat3 W,
                                float fx, float fy, float limX, float limY) {
    SMProj p;
    float invz = 1.0f / tz, u = tx * invz, v = ty * invz;
    p.clampX = (u < -limX || u > limX) ? 1.0f : 0.0f;
    p.clampY = (v < -limY || v > limY) ? 1.0f : 0.0f;
    u = min(limX, max(-limX, u)); v = min(limY, max(-limY, v));
    p.u = u; p.v = v;
    float J00 = fx * invz, J02 = -fx * u * invz, J11 = fy * invz, J12 = -fy * v * invz;
    p.T00 = J00 * W.m00 + J02 * W.m20; p.T01 = J00 * W.m01 + J02 * W.m21; p.T02 = J00 * W.m02 + J02 * W.m22;
    p.T10 = J11 * W.m10 + J12 * W.m20; p.T11 = J11 * W.m11 + J12 * W.m21; p.T12 = J11 * W.m12 + J12 * W.m22;
    float st0x = S.xx * p.T00 + S.xy * p.T01 + S.xz * p.T02;
    float st0y = S.xy * p.T00 + S.yy * p.T01 + S.yz * p.T02;
    float st0z = S.xz * p.T00 + S.yz * p.T01 + S.zz * p.T02;
    float st1x = S.xx * p.T10 + S.xy * p.T11 + S.xz * p.T12;
    float st1y = S.xy * p.T10 + S.yy * p.T11 + S.yz * p.T12;
    float st1z = S.xz * p.T10 + S.yz * p.T11 + S.zz * p.T12;
    p.a = p.T00 * st0x + p.T01 * st0y + p.T02 * st0z + 0.3f;
    p.b = p.T10 * st0x + p.T11 * st0y + p.T12 * st0z;
    p.c = p.T10 * st1x + p.T11 * st1y + p.T12 * st1z + 0.3f;
    return p;
}
SM_INLINE SMSplat2D sm_preprocess(float px, float py, float pz, float lsx, float lsy, float lsz,
                                  float qw, float qx, float qy, float qz, float opacityLogit,
                                  SMMat3 W, float twx, float twy, float twz,
                                  float fx, float fy, float cx, float cy,
                                  float limX, float limY, float nearZ, float farZ) {
    SMSplat2D o = {0,0,0,0,0,0,0,0,0,0,0};
    float tx = W.m00 * px + W.m01 * py + W.m02 * pz + twx;
    float ty = W.m10 * px + W.m11 * py + W.m12 * pz + twy;
    float tz = W.m20 * px + W.m21 * py + W.m22 * pz + twz;
    if (!(tz > nearZ) || !(tz < farZ)) return o;
    float qn = sm_quat_norm(qw, qx, qy, qz);
    SMMat3 R = sm_quat_to_rot(qw / qn, qx / qn, qy / qn, qz / qn);
    SMSym3 S = sm_cov3d(exp(lsx), exp(lsy), exp(lsz), R);
    SMProj p = sm_project_cov(S, tx, ty, tz, W, fx, fy, limX, limY);
    float det = p.a * p.c - p.b * p.b;
    if (!(det > 0.0f)) return o;
    float invDet = 1.0f / det;
    o.A = p.c * invDet; o.B = -p.b * invDet; o.C = p.a * invDet;
    o.a = p.a; o.b = p.b; o.c = p.c;
    float invz = 1.0f / tz;
    o.mx = fx * tx * invz + cx; o.my = fy * ty * invz + cy; o.depth = tz;
    o.opacity = sm_sigmoid(opacityLogit); o.valid = 1.0f;
    return o;
}
#endif

#ifndef __METAL_VERSION__
// The historical EWA training derivatives are used only by the simulator.

SM_INLINE SMProjGrad sm_project_cov_backward(SMSym3 S, float tz, SMMat3 W, float fx, float fy,
                                             SMProj p, float da, float db, float dc) {
    SMProjGrad g;
    float hb = 0.5f * db;
    g.dS.xx = da * p.T00 * p.T00 + db * p.T00 * p.T10 + dc * p.T10 * p.T10;
    g.dS.xy = da * p.T00 * p.T01 + hb * (p.T00 * p.T11 + p.T10 * p.T01) + dc * p.T10 * p.T11;
    g.dS.xz = da * p.T00 * p.T02 + hb * (p.T00 * p.T12 + p.T10 * p.T02) + dc * p.T10 * p.T12;
    g.dS.yy = da * p.T01 * p.T01 + db * p.T01 * p.T11 + dc * p.T11 * p.T11;
    g.dS.yz = da * p.T01 * p.T02 + hb * (p.T01 * p.T12 + p.T11 * p.T02) + dc * p.T11 * p.T12;
    g.dS.zz = da * p.T02 * p.T02 + db * p.T02 * p.T12 + dc * p.T12 * p.T12;
    float st0x = S.xx * p.T00 + S.xy * p.T01 + S.xz * p.T02;
    float st0y = S.xy * p.T00 + S.yy * p.T01 + S.yz * p.T02;
    float st0z = S.xz * p.T00 + S.yz * p.T01 + S.zz * p.T02;
    float st1x = S.xx * p.T10 + S.xy * p.T11 + S.xz * p.T12;
    float st1y = S.xy * p.T10 + S.yy * p.T11 + S.yz * p.T12;
    float st1z = S.xz * p.T10 + S.yz * p.T11 + S.zz * p.T12;
    float dT00 = 2.0f * da * st0x + db * st1x, dT01 = 2.0f * da * st0y + db * st1y, dT02 = 2.0f * da * st0z + db * st1z;
    float dT10 = db * st0x + 2.0f * dc * st1x, dT11 = db * st0y + 2.0f * dc * st1y, dT12 = db * st0z + 2.0f * dc * st1z;
    float dJ00 = dT00 * W.m00 + dT01 * W.m01 + dT02 * W.m02, dJ02 = dT00 * W.m20 + dT01 * W.m21 + dT02 * W.m22;
    float dJ11 = dT10 * W.m10 + dT11 * W.m11 + dT12 * W.m12, dJ12 = dT10 * W.m20 + dT11 * W.m21 + dT12 * W.m22;
    float invz = 1.0f / tz, invz2 = invz * invz;
    g.dtx = (1.0f - p.clampX) * (-fx * invz2 * dJ02);
    g.dty = (1.0f - p.clampY) * (-fy * invz2 * dJ12);
    g.dtz = -fx * invz2 * dJ00 - fy * invz2 * dJ11
          + fx * p.u * invz2 * (2.0f - p.clampX) * dJ02
          + fy * p.v * invz2 * (2.0f - p.clampY) * dJ12;
    return g;
}
SM_INLINE SMCovGrad sm_cov3d_backward(float sx, float sy, float sz, float r, float x, float y, float z, SMMat3 R, SMSym3 G) {
    float M00 = R.m00 * sx, M01 = R.m01 * sy, M02 = R.m02 * sz;
    float M10 = R.m10 * sx, M11 = R.m11 * sy, M12 = R.m12 * sz;
    float M20 = R.m20 * sx, M21 = R.m21 * sy, M22 = R.m22 * sz;
    float dM00 = 2.0f * (G.xx * M00 + G.xy * M10 + G.xz * M20);
    float dM01 = 2.0f * (G.xx * M01 + G.xy * M11 + G.xz * M21);
    float dM02 = 2.0f * (G.xx * M02 + G.xy * M12 + G.xz * M22);
    float dM10 = 2.0f * (G.xy * M00 + G.yy * M10 + G.yz * M20);
    float dM11 = 2.0f * (G.xy * M01 + G.yy * M11 + G.yz * M21);
    float dM12 = 2.0f * (G.xy * M02 + G.yy * M12 + G.yz * M22);
    float dM20 = 2.0f * (G.xz * M00 + G.yz * M10 + G.zz * M20);
    float dM21 = 2.0f * (G.xz * M01 + G.yz * M11 + G.zz * M21);
    float dM22 = 2.0f * (G.xz * M02 + G.yz * M12 + G.zz * M22);
    SMCovGrad o;
    o.dsx = dM00 * R.m00 + dM10 * R.m10 + dM20 * R.m20;
    o.dsy = dM01 * R.m01 + dM11 * R.m11 + dM21 * R.m21;
    o.dsz = dM02 * R.m02 + dM12 * R.m12 + dM22 * R.m22;
    float g00 = dM00 * sx, g01 = dM01 * sy, g02 = dM02 * sz;
    float g10 = dM10 * sx, g11 = dM11 * sy, g12 = dM12 * sz;
    float g20 = dM20 * sx, g21 = dM21 * sy, g22 = dM22 * sz;
    o.dqw = 2.0f * (-z * g01 + y * g02 + z * g10 - x * g12 - y * g20 + x * g21);
    o.dqx = 2.0f * (y * g01 + z * g02 + y * g10 - 2.0f * x * g11 - r * g12 + z * g20 + r * g21 - 2.0f * x * g22);
    o.dqy = 2.0f * (-2.0f * y * g00 + x * g01 + r * g02 + x * g10 + z * g12 - r * g20 + z * g21 - 2.0f * y * g22);
    o.dqz = 2.0f * (-2.0f * z * g00 - r * g01 + x * g02 + r * g10 - 2.0f * z * g11 + y * g12 + x * g20 + y * g21);
    return o;
}
SM_INLINE SMGaussGrad sm_gaussian_backward(float px, float py, float pz, float lsx, float lsy, float lsz,
                                           float qw, float qx, float qy, float qz, float opacityLogit,
                                           SMMat3 W, float twx, float twy, float twz,
                                           float fx, float fy, float limX, float limY,
                                           float dMx, float dMy, float dA, float dB, float dC,
                                           float dOpacity, float dR, float dG, float dBl, float dDepth) {
    float tx = W.m00 * px + W.m01 * py + W.m02 * pz + twx;
    float ty = W.m10 * px + W.m11 * py + W.m12 * pz + twy;
    float tz = W.m20 * px + W.m21 * py + W.m22 * pz + twz;
    float sx = exp(lsx), sy = exp(lsy), sz = exp(lsz);
    float qn = sm_quat_norm(qw, qx, qy, qz);
    float r = qw / qn, x = qx / qn, y = qy / qn, z = qz / qn;
    SMMat3 R = sm_quat_to_rot(r, x, y, z);
    SMSym3 S = sm_cov3d(sx, sy, sz, R);
    SMProj p = sm_project_cov(S, tx, ty, tz, W, fx, fy, limX, limY);
    float a = p.a, b = p.b, c = p.c, det = a * c - b * b, inv2 = 1.0f / (det * det);
    float da = (-c * c * dA + b * c * dB - b * b * dC) * inv2;
    float dc = (-b * b * dA + a * b * dB - a * a * dC) * inv2;
    float db = (2.0f * b * c * dA - (a * c + b * b) * dB + 2.0f * a * b * dC) * inv2;
    SMProjGrad pg = sm_project_cov_backward(S, tz, W, fx, fy, p, da, db, dc);
    float invz = 1.0f / tz;
    float dtx = pg.dtx + dMx * fx * invz, dty = pg.dty + dMy * fy * invz;
    float dtz = pg.dtz - (dMx * fx * tx + dMy * fy * ty) * invz * invz + dDepth;
    SMGaussGrad g = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
    g.dpx = W.m00 * dtx + W.m10 * dty + W.m20 * dtz;
    g.dpy = W.m01 * dtx + W.m11 * dty + W.m21 * dtz;
    g.dpz = W.m02 * dtx + W.m12 * dty + W.m22 * dtz;
    SMCovGrad cg = sm_cov3d_backward(sx, sy, sz, r, x, y, z, R, pg.dS);
    g.dlsx = cg.dsx * sx; g.dlsy = cg.dsy * sy; g.dlsz = cg.dsz * sz;
    float dotqd = r * cg.dqw + x * cg.dqx + y * cg.dqy + z * cg.dqz, invn = 1.0f / qn;
    g.dqw = (cg.dqw - r * dotqd) * invn; g.dqx = (cg.dqx - x * dotqd) * invn;
    g.dqy = (cg.dqy - y * dotqd) * invn; g.dqz = (cg.dqz - z * dotqd) * invn;
    float o = sm_sigmoid(opacityLogit);
    g.dOpacityLogit = dOpacity * o * (1.0f - o);
    g.dr = dR; g.dg = dG; g.db = dBl;
    return g;
}
#endif

#endif /* SPLAT_MATH_H */
