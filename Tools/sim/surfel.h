// surfel.h — experiments C/D/E of the seeding study (included by splatsim.cpp after the densification code).
//
// Real-time design (what the Metal port would do per LiDAR frame / keyframe):
//   per frame   : 49k LiDAR points -> depth-map normal -> cell key (2 cm voxel + dominant normal axis) ->
//                 atomic adds of ~14 floats into the cell (weight, sum p, sum p p^T, sum n) + view bookkeeping
//   per keyframe: only the cells this frame touched: closed-form 3x3 PCA, verification, one Gaussian per
//                 verified cell (append, like densify_from_depth)
//   every 100 it: split / clone pass over the Gaussians (O(N), like prune)
// No per-observation lists, no CPU-side fitting, no global optimisation while scanning.

// Streaming sufficient statistics per cell (~20 floats on the GPU).
struct SurfelCell {
    float n = 0;
    double s[3] = {0, 0, 0};
    double ss[6] = {0, 0, 0, 0, 0, 0};    // xx xy xz yy yz zz
    float ns[3] = {0, 0, 0};
    float cam[3] = {0, 0, 0};             // camera centre of the last counted view
    int views = 0;                        // independent views (camera moved >= surfelBaseline in between)
    int lastFrame = -1;
    bool spawned = false;
};
struct SurfelGrid {
    std::unordered_map<uint64_t, SurfelCell> cells;
    static uint64_t key(int x, int y, int z, int axis) {
        return (uint64_t(uint32_t(x + (1 << 19)) & 0xFFFFF) << 40) | (uint64_t(uint32_t(y + (1 << 19)) & 0xFFFFF) << 20) |
               uint64_t(uint32_t(z + (1 << 19)) & 0xFFFFF) | (uint64_t(axis) << 60);
    }
};

// symmetric 3x3 eigen decomposition (Jacobi), eigenvalues descending, eigenvectors in the columns of V
static void eig3(const double A[6], double lam[3], double V[9]) {
    double a[3][3] = {{A[0], A[1], A[2]}, {A[1], A[3], A[4]}, {A[2], A[4], A[5]}};
    double v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int sweep = 0; sweep < 20; ++sweep) {
        double off = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
        if (off < 1e-30) break;
        for (int p = 0; p < 2; ++p)
            for (int q = p + 1; q < 3; ++q) {
                if (fabs(a[p][q]) < 1e-300) continue;
                double th = (a[q][q] - a[p][p]) / (2 * a[p][q]);
                double t = (th >= 0 ? 1.0 : -1.0) / (fabs(th) + sqrt(th * th + 1));
                double c = 1 / sqrt(t * t + 1), sn = t * c;
                for (int k = 0; k < 3; ++k) { double akp = a[k][p], akq = a[k][q]; a[k][p] = c * akp - sn * akq; a[k][q] = sn * akp + c * akq; }
                for (int k = 0; k < 3; ++k) { double apk = a[p][k], aqk = a[q][k]; a[p][k] = c * apk - sn * aqk; a[q][k] = sn * apk + c * aqk; }
                for (int k = 0; k < 3; ++k) { double vkp = v[k][p], vkq = v[k][q]; v[k][p] = c * vkp - sn * vkq; v[k][q] = sn * vkp + c * vkq; }
            }
    }
    int idx[3] = {0, 1, 2};
    std::sort(idx, idx + 3, [&](int x, int y) { return a[x][x] > a[y][y]; });
    for (int j = 0; j < 3; ++j) {
        lam[j] = a[idx[j]][idx[j]];
        for (int k = 0; k < 3; ++k) V[k * 3 + j] = v[k][idx[j]];
    }
}

// rotation matrix (row-major, columns = local x, y, z) -> quaternion (w, x, y, z)
static void quatFromBasis(const double R[9], float q[4]) {
    double m00 = R[0], m01 = R[1], m02 = R[2], m10 = R[3], m11 = R[4], m12 = R[5], m20 = R[6], m21 = R[7], m22 = R[8];
    double tr = m00 + m11 + m22, w, x, y, z;
    if (tr > 0) { double S = sqrt(tr + 1.0) * 2; w = 0.25 * S; x = (m21 - m12) / S; y = (m02 - m20) / S; z = (m10 - m01) / S; }
    else if (m00 > m11 && m00 > m22) { double S = sqrt(1.0 + m00 - m11 - m22) * 2; w = (m21 - m12) / S; x = 0.25 * S; y = (m01 + m10) / S; z = (m02 + m20) / S; }
    else if (m11 > m22) { double S = sqrt(1.0 + m11 - m00 - m22) * 2; w = (m02 - m20) / S; x = (m01 + m10) / S; y = 0.25 * S; z = (m12 + m21) / S; }
    else { double S = sqrt(1.0 + m22 - m00 - m11) * 2; w = (m10 - m01) / S; x = (m02 + m20) / S; y = (m12 + m21) / S; z = 0.25 * S; }
    double l = sqrt(w * w + x * x + y * y + z * z);
    q[0] = float(w / l); q[1] = float(x / l); q[2] = float(y / l); q[3] = float(z / l);
}

static void rotateByQuat(const Gauss& g, const float v[3], float out[3]) {
    float w = g.qw, x = g.qx, y = g.qy, z = g.qz, l = sqrt(w * w + x * x + y * y + z * z);
    w /= l; x /= l; y /= l; z /= l;
    float R[9] = {1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                  2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                  2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)};
    for (int k = 0; k < 3; ++k) out[k] = R[k * 3] * v[0] + R[k * 3 + 1] * v[1] + R[k * 3 + 2] * v[2];
}

// per LiDAR frame: prefiltered points (same edge / confidence filter as the TSDF) with their depth-map normal
// go into their cell; once a cell has 8 points, points far from its current plane are skipped (streaming
// outlier gate); a frame counts as a new independent view of a cell if its camera is >= surfelBaseline from
// the camera that counted last
static void surfelAggregate(const Settings& cfg, SurfelGrid& S, const std::vector<float>& D, const std::vector<uint8_t>& C,
                            int dw, int dh, const Intr& Kd, const Mat4& c2w, int frameId, std::vector<uint64_t>& touched) {
    std::vector<float> wgt = tsdfPrefilter(cfg, D, C, dw, dh);
    float Kdv[4] = {Kd.fx, Kd.fy, Kd.cx, Kd.cy};
    float camC[3] = {float(c2w.m[3]), float(c2w.m[7]), float(c2w.m[11])};
    for (int y = 1; y < dh - 1; ++y)
        for (int x = 1; x < dw - 1; ++x) {
            float w = wgt[y * dw + x];
            if (!(w > 0)) continue;
            float d = D[y * dw + x], nc[3];
            if (!depthNormal(D, dw, dh, x, y, 2, d, Kdv, nc)) continue;      // 5x5 span: per-pixel normals are noisy
            float pc[3], pw[3], nw[3];
            unproject(float(x), float(y), d, Kdv, pc);
            for (int k = 0; k < 3; ++k) {
                pw[k] = float(c2w.m[k * 4] * pc[0] + c2w.m[k * 4 + 1] * pc[1] + c2w.m[k * 4 + 2] * pc[2] + c2w.m[k * 4 + 3]);
                nw[k] = float(c2w.m[k * 4] * nc[0] + c2w.m[k * 4 + 1] * nc[1] + c2w.m[k * 4 + 2] * nc[2]);
            }
            int ax = fabs(nw[0]) > fabs(nw[1]) ? (fabs(nw[0]) > fabs(nw[2]) ? 0 : 2) : (fabs(nw[1]) > fabs(nw[2]) ? 1 : 2);
            int axis = ax * 2 + (nw[ax] < 0 ? 1 : 0);
            uint64_t key = SurfelGrid::key(int(floor(pw[0] / cfg.surfelCell)), int(floor(pw[1] / cfg.surfelCell)),
                                           int(floor(pw[2] / cfg.surfelCell)), axis);
            SurfelCell& c = S.cells[key];
            if (c.n >= 8) {
                double mu[3] = {c.s[0] / c.n, c.s[1] / c.n, c.s[2] / c.n};
                double nl = sqrt(double(c.ns[0]) * c.ns[0] + double(c.ns[1]) * c.ns[1] + double(c.ns[2]) * c.ns[2]);
                if (nl > 1e-9) {
                    double nh[3] = {c.ns[0] / nl, c.ns[1] / nl, c.ns[2] / nl};
                    double cxx = c.ss[0] / c.n - mu[0] * mu[0], cxy = c.ss[1] / c.n - mu[0] * mu[1], cxz = c.ss[2] / c.n - mu[0] * mu[2];
                    double cyy = c.ss[3] / c.n - mu[1] * mu[1], cyz = c.ss[4] / c.n - mu[1] * mu[2], czz = c.ss[5] / c.n - mu[2] * mu[2];
                    double vn = nh[0] * nh[0] * cxx + nh[1] * nh[1] * cyy + nh[2] * nh[2] * czz +
                                2 * (nh[0] * nh[1] * cxy + nh[0] * nh[2] * cxz + nh[1] * nh[2] * cyz);
                    double dist = fabs((pw[0] - mu[0]) * nh[0] + (pw[1] - mu[1]) * nh[1] + (pw[2] - mu[2]) * nh[2]);
                    if (dist > std::max(3.0 * sqrt(std::max(vn, 0.0)), 0.01)) continue;
                }
            }
            c.n += w;
            for (int k = 0; k < 3; ++k) { c.s[k] += w * pw[k]; c.ns[k] += w * nw[k]; }
            c.ss[0] += w * pw[0] * pw[0]; c.ss[1] += w * pw[0] * pw[1]; c.ss[2] += w * pw[0] * pw[2];
            c.ss[3] += w * pw[1] * pw[1]; c.ss[4] += w * pw[1] * pw[2]; c.ss[5] += w * pw[2] * pw[2];
            if (c.lastFrame != frameId) {
                float dx = camC[0] - c.cam[0], dy = camC[1] - c.cam[1], dz = camC[2] - c.cam[2];
                if (c.views == 0 || dx * dx + dy * dy + dz * dz >= cfg.surfelBaseline * cfg.surfelBaseline) {
                    c.views++;
                    c.cam[0] = camC[0]; c.cam[1] = camC[1]; c.cam[2] = camC[2];
                }
                c.lastFrame = frameId;
                touched.push_back(key);
            }
        }
}

// per keyframe: each verified, not yet spawned cell this frame touched spawns one Gaussian: centre = robust mean,
// rotation = PCA frame, tangent sigmas from the point spread (bounded by the cell), normal sigma from the fit
// residual. Colour from the keyframe image around the projected centre.
static long gSpawnFail[6] = {0, 0, 0, 0, 0, 0};   // views, points, normals disagree, too thick, tangent, outside
static int surfelSpawn(const Settings& cfg, SurfelGrid& S, const std::vector<uint64_t>& touched, const Dataset& ds,
                       const std::vector<uint8_t>& camColor, const Keyframe& kf, std::vector<Gauss>& G,
                       std::vector<Gauss>& M, std::vector<Gauss>& V, std::vector<uint16_t>& stab, std::vector<uint8_t>& tag) {
    int added = 0;
    float o = clampf(cfg.initOpacity, 0.02f, 0.98f), opLogit = log(o / (1 - o));
    float cell = cfg.surfelCell;
    int lvl = clampi(int(floor(log2(max(cell / cfg.voxelMin, 1.0f)))), 0, 5);
    for (uint64_t key : touched) {
        if (int(G.size()) >= cfg.capacity) break;
        SurfelCell& c = S.cells[key];
        if (c.spawned) continue;
        if (c.views < cfg.surfelMinViews) { gSpawnFail[0]++; continue; }
        if (c.n < float(cfg.surfelMinPoints)) { gSpawnFail[1]++; continue; }
        double mu[3] = {c.s[0] / c.n, c.s[1] / c.n, c.s[2] / c.n};
        double A[6] = {c.ss[0] / c.n - mu[0] * mu[0], c.ss[1] / c.n - mu[0] * mu[1], c.ss[2] / c.n - mu[0] * mu[2],
                       c.ss[3] / c.n - mu[1] * mu[1], c.ss[4] / c.n - mu[1] * mu[2], c.ss[5] / c.n - mu[2] * mu[2]};
        // normal: mean of the points' depth-map normals (robust with few points; the PCA normal of a 2 cm cell is
        // dominated by the ~7 mm frame-to-frame depth noise); they must agree (else two surfaces / an edge)
        double nl = sqrt(double(c.ns[0]) * c.ns[0] + double(c.ns[1]) * c.ns[1] + double(c.ns[2]) * c.ns[2]);
        if (!(nl > cfg.surfelPlanar * c.n)) { gSpawnFail[2]++; continue; }   // surfelPlanar: min |mean normal|
        double n[3] = {c.ns[0] / nl, c.ns[1] / nl, c.ns[2] / nl};
        double vn = n[0] * n[0] * A[0] + n[1] * n[1] * A[3] + n[2] * n[2] * A[5] +
                    2 * (n[0] * n[1] * A[1] + n[0] * n[2] * A[2] + n[1] * n[2] * A[4]);
        if (vn > double(cfg.surfelMaxResidual) * cfg.surfelMaxResidual) { gSpawnFail[3]++; continue; }   // too thick
        // tangent axes: eigenvectors of the covariance projected onto the tangent plane
        double P[9] = {1 - n[0] * n[0], -n[0] * n[1], -n[0] * n[2], -n[1] * n[0], 1 - n[1] * n[1], -n[1] * n[2],
                       -n[2] * n[0], -n[2] * n[1], 1 - n[2] * n[2]};
        double Cm[9] = {A[0], A[1], A[2], A[1], A[3], A[4], A[2], A[4], A[5]}, T1[9], T2[9];
        for (int r = 0; r < 3; ++r)
            for (int k = 0; k < 3; ++k) {
                T1[r * 3 + k] = 0;
                for (int j = 0; j < 3; ++j) T1[r * 3 + k] += P[r * 3 + j] * Cm[j * 3 + k];
            }
        for (int r = 0; r < 3; ++r)
            for (int k = 0; k < 3; ++k) {
                T2[r * 3 + k] = 0;
                for (int j = 0; j < 3; ++j) T2[r * 3 + k] += T1[r * 3 + j] * P[j * 3 + k];
            }
        double At[6] = {T2[0], T2[1], T2[2], T2[4], T2[5], T2[8]};
        double lam[3], E[9];
        eig3(At, lam, E);
        for (double& l : lam) l = std::max(l, 0.0);
        lam[2] = std::max(vn, 0.0);
        double e1[3] = {E[0], E[3], E[6]};
        double d1 = e1[0] * n[0] + e1[1] * n[1] + e1[2] * n[2];
        for (int k = 0; k < 3; ++k) e1[k] -= d1 * n[k];
        double l1 = sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]);
        if (!(l1 > 1e-9)) continue;
        for (double& v : e1) v /= l1;
        double e2[3] = {n[1] * e1[2] - n[2] * e1[1], n[2] * e1[0] - n[0] * e1[2], n[0] * e1[1] - n[1] * e1[0]};
        double R[9] = {e1[0], e2[0], n[0], e1[1], e2[1], n[1], e1[2], e2[2], n[2]};
        float q[4];
        quatFromBasis(R, q);
        float su = clampf(float(1.6 * sqrt(lam[0])), 0.25f * cell, 0.75f * cell);
        float sv = clampf(float(1.6 * sqrt(lam[1])), 0.25f * cell, 0.75f * cell);
        float sn = clampf(float(sqrt(lam[2])), 0.0005f, 0.25f * cell);
        float pcam[3];
        for (int k = 0; k < 3; ++k)
            pcam[k] = float(kf.w2c.m[k * 4] * mu[0] + kf.w2c.m[k * 4 + 1] * mu[1] + kf.w2c.m[k * 4 + 2] * mu[2] + kf.w2c.m[k * 4 + 3]);
        if (pcam[2] < 0.05f) continue;
        float u = kf.K.fx * pcam[0] / pcam[2] + kf.K.cx, v = kf.K.fy * pcam[1] / pcam[2] + kf.K.cy;
        float nx = (u + 0.5f) / float(kf.K.w), ny = (v + 0.5f) / float(kf.K.h);
        if (nx < 0 || ny < 0 || nx > 1 || ny > 1) continue;
        float offX = max(su * kf.K.fx / (pcam[2] * float(kf.K.w)), 0.33f / float(kf.K.w));
        float offY = max(sv * kf.K.fy / (pcam[2] * float(kf.K.h)), 0.33f / float(kf.K.h));
        float cacc[3] = {0, 0, 0};
        for (int oy = -1; oy <= 1; ++oy)
            for (int ox = -1; ox <= 1; ++ox) {
                float c3[3];
                sampleRGB(camColor.data(), ds.cw, ds.ch, nx + ox * offX, ny + oy * offY, c3);
                cacc[0] += c3[0]; cacc[1] += c3[1]; cacc[2] += c3[2];
            }
        Gauss g{};
        g.px = float(mu[0]); g.py = float(mu[1]); g.pz = float(mu[2]); g.op = opLogit;
        g.lsx = log(su); g.lsy = log(sv); g.lsz = log(sn); g.own = float((kf.id << 3) + lvl);
        g.qw = q[0]; g.qx = q[1]; g.qy = q[2]; g.qz = q[3];
        g.r = clampf(cacc[0] / 9, 0, 1); g.g = clampf(cacc[1] / 9, 0, 1); g.b = clampf(cacc[2] / 9, 0, 1);
        G.push_back(g); M.push_back(Gauss{}); V.push_back(Gauss{}); stab.push_back(0); tag.push_back(TAG_UNOBS);
        c.spawned = true;
        added++;
    }
    return added;
}

// experiment E: split / clone where the mean screen-space gradient stays high (3DGS adaptive density control),
// averaged over >= adcMinCount renders so a single noisy peak does not add Gaussians
static int adcStep(const Settings& cfg, std::vector<Gauss>& G, std::vector<Gauss>& M, std::vector<Gauss>& V,
                   std::vector<uint16_t>& stab, std::vector<uint8_t>& tag, const std::vector<float>& ga,
                   const std::vector<uint16_t>& gc, int W, int* splits) {
    float thr = cfg.adcGrad * 2.0f / float(W);
    size_t n0 = G.size();
    std::vector<std::pair<float, int>> cand;
    for (size_t i = 0; i < n0 && i < ga.size(); ++i)
        if (gc[i] >= cfg.adcMinCount && ga[i] / gc[i] > thr) cand.push_back({ga[i] / gc[i], int(i)});
    std::sort(cand.begin(), cand.end(),
              [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; });
    size_t maxNew = std::min(size_t(std::max(1.0f, cfg.adcMaxGrowth * float(n0))), size_t(std::max(0, cfg.capacity - int(n0))));
    if (cand.size() > maxNew) cand.resize(maxNew);
    *splits = 0;
    for (const auto& c : cand) {
        int i = c.second;
        Gauss g = G[i];
        float ls[3] = {g.lsx, g.lsy, g.lsz};
        int a = ls[0] >= ls[1] ? (ls[0] >= ls[2] ? 0 : 2) : (ls[1] >= ls[2] ? 1 : 2);
        if (exp(ls[a]) > cfg.adcSplitSize) {
            // split: two children +-0.5 sigma along the longest axis, all sigmas / 1.6 (3DGS)
            float loc[3] = {0, 0, 0}, off[3];
            loc[a] = 0.5f * exp(ls[a]);
            rotateByQuat(g, loc, off);
            Gauss c1 = g, c2 = g;
            c1.px += off[0]; c1.py += off[1]; c1.pz += off[2];
            c2.px -= off[0]; c2.py -= off[1]; c2.pz -= off[2];
            float d = log(1.6f);
            c1.lsx -= d; c1.lsy -= d; c1.lsz -= d;
            c2.lsx -= d; c2.lsy -= d; c2.lsz -= d;
            G[i] = c1; M[i] = Gauss{}; V[i] = Gauss{};
            G.push_back(c2);
            (*splits)++;
        } else {
            G.push_back(g);                       // clone: the next gradient steps separate the two
        }
        M.push_back(Gauss{}); V.push_back(Gauss{}); stab.push_back(0); tag.push_back(tag[i]);
    }
    return int(cand.size());
}

// reference point cloud for map accuracy (simulator only): high-confidence, non-edge LiDAR points of every
// frame, one per 5 mm cell, bucketed in 2.5 cm cells for nearest-neighbour queries up to 5 cm
struct RefPoints {
    std::unordered_map<uint64_t, std::vector<float>> cells;      // 2.5 cm cell -> xyz triples
    std::unordered_set<uint64_t> taken;                          // 5 mm cells already holding a point
    size_t count = 0;
    static constexpr float kCell = 0.025f, kFine = 0.005f;
    void add(const float p[3]) {
        uint64_t fk = VoxelSet::key(int(floor(p[0] / kFine)), int(floor(p[1] / kFine)), int(floor(p[2] / kFine)), 0);
        if (!taken.insert(fk).second) return;
        auto& v = cells[VoxelSet::key(int(floor(p[0] / kCell)), int(floor(p[1] / kCell)), int(floor(p[2] / kCell)), 0)];
        v.push_back(p[0]); v.push_back(p[1]); v.push_back(p[2]);
        count++;
    }
    // distance to the nearest point, capped at 5 cm (returns 0.05 when none is closer)
    float nearest(const float p[3]) const {
        int cx = int(floor(p[0] / kCell)), cy = int(floor(p[1] / kCell)), cz = int(floor(p[2] / kCell));
        float best2 = 1e9f;
        for (int r = 1; r <= 2; ++r) {
            for (int dz = -r; dz <= r; ++dz)
                for (int dy = -r; dy <= r; ++dy)
                    for (int dx = -r; dx <= r; ++dx) {
                        if (r == 2 && std::max(std::max(abs(dx), abs(dy)), abs(dz)) < 2) continue;   // inner shell done
                        auto it = cells.find(VoxelSet::key(cx + dx, cy + dy, cz + dz, 0));
                        if (it == cells.end()) continue;
                        const std::vector<float>& v = it->second;
                        for (size_t k = 0; k + 2 < v.size(); k += 3) {
                            float ex = v[k] - p[0], ey = v[k + 1] - p[1], ez = v[k + 2] - p[2];
                            best2 = std::min(best2, ex * ex + ey * ey + ez * ez);
                        }
                    }
            // after the 3x3x3 shell every point within one cell size has been seen
            if (best2 <= kCell * kCell * float(r * r)) break;
        }
        return std::min(sqrt(best2), 0.05f);
    }
};

// map statistics (simulator only): three-axis scale percentiles, isolated Gaussians (no other centre within
// 1.5 cm), distance of the centres to a reference surface (TSDF of all frames) and normal error of flat ones
static void mapStats(const char* label, const std::vector<Gauss>& G, const std::vector<uint8_t>& tag, const TSDF& ref,
                     const RefPoints* pts = nullptr, const RefPoints* ptsAll = nullptr) {
    std::vector<float> smax, smid, smin, dist, nerr, acc, accAll;
    double accW = 0, accW2 = 0, accW5 = 0;
    long offFail = 0, offLowW = 0, srcN[2] = {0, 0}, src5[2] = {0, 0};
    std::vector<size_t> live;
    for (size_t i = 0; i < G.size(); ++i)                 // far-fill discs (fake 5.5 m depth) are not surface Gaussians
        if (sm_sigmoid(G[i].op) > 0.05f && (i >= tag.size() || (tag[i] & (3 << 2)) != TAG_SRC_FAR)) live.push_back(i);
    long offBand = 0;
    for (size_t i : live) {
        const Gauss& g = G[i];
        float e[3] = {float(exp(g.lsx)), float(exp(g.lsy)), float(exp(g.lsz))};
        int imin = e[0] <= e[1] ? (e[0] <= e[2] ? 0 : 2) : (e[1] <= e[2] ? 1 : 2);
        float sorted[3] = {e[0], e[1], e[2]};
        std::sort(sorted, sorted + 3);
        smin.push_back(sorted[0]); smid.push_back(sorted[1]); smax.push_back(sorted[2]);
        float p[3] = {g.px, g.py, g.pz}, t, w;
        if (pts && pts->count) {
            float d = pts->nearest(p), a = sm_sigmoid(g.op);
            acc.push_back(d);
            int s = (i < tag.size() && (tag[i] & (3 << 2)) == TAG_SRC_FALLBACK) ? 1 : 0;
            srcN[s]++;
            if (d >= 0.05f) src5[s]++;
            if (ptsAll && ptsAll->count) accAll.push_back(ptsAll->nearest(p));
            accW += a;
            if (d > 0.02f) accW2 += a;
            if (d >= 0.05f) accW5 += a;
        }
        bool sampled = ref.sample(p, t, w);
        if (!sampled) offFail++;
        else if (w < 2.0f) offLowW++;
        if (sampled && w >= 2.0f) {
            // Euclidean distance ~ |t| / |grad t| (a projective TSDF overstates |t| on oblique surfaces)
            float h = 0.5f * ref.voxel, gl = 0;
            bool okg = true;
            for (int a = 0; a < 3 && okg; ++a) {
                float q1[3] = {p[0], p[1], p[2]}, q0[3] = {p[0], p[1], p[2]}, t1, t0, w1, w0;
                q1[a] += h; q0[a] -= h;
                okg = ref.sample(q1, t1, w1) && ref.sample(q0, t0, w0);
                if (okg) gl += ((t1 - t0) / ref.voxel) * ((t1 - t0) / ref.voxel);
            }
            float dE = okg && gl > 1e-6f ? fabs(t) / sqrt(gl) : fabs(t) * ref.trunc;
            dist.push_back(min(dE, ref.trunc));
            float nr[3];
            if (sorted[0] < 0.3f * sorted[1] && ref.normal(p, nr)) {
                float loc[3] = {0, 0, 0}, ng[3];
                loc[imin] = 1;
                rotateByQuat(g, loc, ng);
                float dt = fabs(ng[0] * nr[0] + ng[1] * nr[1] + ng[2] * nr[2]);
                nerr.push_back(acos(clampf(dt, 0, 1)) * 57.2958f);
            }
        } else offBand++;
    }
    // isolated: no other centre within max(1.5 cm, 2.5 sigma_max) (capped at the 3.5 cm grid cell)
    const float r = 0.035f;
    std::unordered_map<uint64_t, std::vector<int>> grid;
    for (size_t k = 0; k < live.size(); ++k) {
        const Gauss& g = G[live[k]];
        grid[VoxelSet::key(int(floor(g.px / r)), int(floor(g.py / r)), int(floor(g.pz / r)), 0)].push_back(int(k));
    }
    long isolated = 0;
    for (size_t k = 0; k < live.size(); ++k) {
        const Gauss& g = G[live[k]];
        int cx = int(floor(g.px / r)), cy = int(floor(g.py / r)), cz = int(floor(g.pz / r));
        float rad = clampf(2.5f * smax[k], 0.015f, r);
        bool found = false;
        for (int dz = -1; dz <= 1 && !found; ++dz)
            for (int dy = -1; dy <= 1 && !found; ++dy)
                for (int dx = -1; dx <= 1 && !found; ++dx) {
                    auto it = grid.find(VoxelSet::key(cx + dx, cy + dy, cz + dz, 0));
                    if (it == grid.end()) continue;
                    for (int o : it->second) {
                        if (size_t(o) == k) continue;
                        const Gauss& h = G[live[o]];
                        float ddx = h.px - g.px, ddy = h.py - g.py, ddz = h.pz - g.pz;
                        if (ddx * ddx + ddy * ddy + ddz * ddz < rad * rad) { found = true; break; }
                    }
                }
        if (!found) isolated++;
    }
    auto pct = [](std::vector<float> v, double q) {
        if (v.empty()) return 0.0f;
        std::sort(v.begin(), v.end());
        return v[size_t(q * double(v.size() - 1))];
    };
    long far2 = 0;
    for (float d : dist) if (d > 0.02f) far2++;
    if (!acc.empty()) {
        long a1 = 0, a2 = 0, a5 = 0;
        for (float d : acc) { if (d > 0.01f) a1++; if (d > 0.02f) a2++; if (d >= 0.05f) a5++; }
        printf("ACCURACY %-8s nearest LiDAR point (medium+high confidence, %zu ref points): p50 %.1f p90 %.1f mm | >1cm %.1f%% >2cm %.1f%% >=5cm %.1f%% | "
               "opacity-weighted >2cm %.1f%% >=5cm %.1f%% | >=5cm by source: lidar %.1f%% of %ld, fallback %.1f%% of %ld | "
               "vs high-confidence points only: p50 %.1f mm >=5cm %.1f%% | TSDF band miss %.1f%% (unobserved %.1f%%, weight<2 %.1f%%)\n",
               label, pts->count, pct(acc, 0.5) * 1e3, pct(acc, 0.9) * 1e3, 100.0 * a1 / acc.size(), 100.0 * a2 / acc.size(),
               100.0 * a5 / acc.size(), 100.0 * accW2 / std::max(1e-9, accW), 100.0 * accW5 / std::max(1e-9, accW),
               100.0 * src5[0] / std::max(1L, srcN[0]), srcN[0], 100.0 * src5[1] / std::max(1L, srcN[1]), srcN[1],
               pct(accAll, 0.5) * 1e3, accAll.empty() ? 0.0 : 100.0 * std::count_if(accAll.begin(), accAll.end(), [](float d) { return d >= 0.05f; }) / accAll.size(),
               100.0 * offBand / std::max<size_t>(1, live.size()), 100.0 * offFail / std::max<size_t>(1, live.size()),
               100.0 * offLowW / std::max<size_t>(1, live.size()));
    }
    printf("MAPSTATS %-8s G %zu (opacity>0.05: %zu) | sigma mm max %.1f/%.1f/%.1f mid %.1f/%.1f/%.1f min %.2f/%.2f/%.2f (P10/50/90) | "
           "isolated %.1f%% | surface dist p50 %.1f p90 %.1f mm, >2cm %.1f%%, off-surface %.1f%% | normal err p50 %.1f deg (flat %zu)\n",
           label, G.size(), live.size(), pct(smax, 0.1) * 1e3, pct(smax, 0.5) * 1e3, pct(smax, 0.9) * 1e3,
           pct(smid, 0.1) * 1e3, pct(smid, 0.5) * 1e3, pct(smid, 0.9) * 1e3, pct(smin, 0.1) * 1e3, pct(smin, 0.5) * 1e3,
           pct(smin, 0.9) * 1e3, 100.0 * isolated / std::max<size_t>(1, live.size()), pct(dist, 0.5) * 1e3,
           pct(dist, 0.9) * 1e3, 100.0 * far2 / std::max<size_t>(1, dist.size()),
           100.0 * offBand / std::max<size_t>(1, live.size()), pct(nerr, 0.5), nerr.size());
    fflush(stdout);
}
