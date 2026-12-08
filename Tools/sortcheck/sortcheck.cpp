// CPU emulation of the GPU primitives in Scan.metal / RadixSort.metal, thread-group by
// thread-group and SIMD-group by SIMD-group (32 lanes, 8 SIMD-groups of a 256-thread group),
// to validate chunking, the ballot-based multi-split ranking and stability.
//
// Build & run:  c++ -O2 -std=c++17 sortcheck.cpp -o sortcheck && ./sortcheck
#include <cstdio>
#include <cstdint>
#include <vector>
#include <random>
#include <algorithm>

static const uint32_t GROUPS = 256, THREADS = 256, RADIX = 256, SIMD = 32;

// ---- exclusive scan (scan_reduce / scan_partials / scan_downsweep) ----
static void gpuScan(const std::vector<uint32_t>& in, std::vector<uint32_t>& out, uint32_t& total) {
    uint32_t n = (uint32_t)in.size();
    out.assign(n, 0);
    uint32_t chunk = (n + GROUPS - 1) / GROUPS;
    std::vector<uint32_t> partials(GROUPS, 0);
    for (uint32_t g = 0; g < GROUPS; ++g) {                       // scan_reduce
        uint32_t begin = g * chunk, end = std::min(begin + chunk, n);
        uint32_t s = 0;
        for (uint32_t i = begin; i < end; ++i) s += in[i];
        partials[g] = s;
    }
    uint32_t run = 0;                                             // scan_partials
    for (uint32_t g = 0; g < GROUPS; ++g) { uint32_t v = partials[g]; partials[g] = run; run += v; }
    total = run;
    for (uint32_t g = 0; g < GROUPS; ++g) {                       // scan_downsweep
        uint32_t begin = g * chunk, end = std::min(begin + chunk, n);
        uint32_t running = partials[g];
        for (uint32_t base = begin; base < end; base += THREADS) {
            uint32_t tileSum = 0;
            std::vector<uint32_t> excl(THREADS);
            for (uint32_t t = 0; t < THREADS; ++t) {
                uint32_t i = base + t;
                uint32_t v = i < end ? in[i] : 0;
                excl[t] = tileSum; tileSum += v;
            }
            for (uint32_t t = 0; t < THREADS; ++t) { uint32_t i = base + t; if (i < end) out[i] = running + excl[t]; }
            running += tileSum;
        }
    }
}

// ---- one radix pass (radix_histogram / radix_scan_hist / radix_scatter) ----
static void radixPass(const std::vector<uint32_t>& kin, const std::vector<uint32_t>& vin,
                      std::vector<uint32_t>& kout, std::vector<uint32_t>& vout, uint32_t n, uint32_t shift) {
    std::vector<uint32_t> hist(RADIX * GROUPS, 0);
    uint32_t chunk = (n + GROUPS - 1) / GROUPS;
    for (uint32_t g = 0; g < GROUPS; ++g) {
        uint32_t begin = g * chunk, end = std::min(begin + chunk, n);
        for (uint32_t i = begin; i < end; ++i) hist[((kin[i] >> shift) & 0xFF) * GROUPS + g]++;
    }
    // radix_scan_hist: 256 threads x 256 entries each, exclusive over the whole digit-major array
    uint32_t run = 0;
    for (uint32_t i = 0; i < RADIX * GROUPS; ++i) { uint32_t v = hist[i]; hist[i] = run; run += v; }
    for (uint32_t g = 0; g < GROUPS; ++g) {
        uint32_t digitOffset[RADIX];
        for (uint32_t d = 0; d < RADIX; ++d) digitOffset[d] = hist[d * GROUPS + g];
        uint32_t begin = g * chunk, end = std::min(begin + chunk, n);
        for (uint32_t base = begin; base < end; base += THREADS) {
            uint32_t key[THREADS], val[THREADS], dig[THREADS]; bool valid[THREADS];
            for (uint32_t t = 0; t < THREADS; ++t) {
                uint32_t i = base + t; valid[t] = i < end;
                key[t] = valid[t] ? kin[i] : 0; val[t] = valid[t] ? vin[i] : 0;
                dig[t] = (key[t] >> shift) & 0xFF;
            }
            uint32_t sgCounts[8][RADIX] = {};
            uint32_t rank[THREADS], peersMask[THREADS];
            for (uint32_t sg = 0; sg < 8; ++sg) {
                // emulate simd_ballot for each lane
                auto ballot = [&](auto pred) { uint32_t m = 0; for (uint32_t l = 0; l < SIMD; ++l) if (pred(sg * SIMD + l)) m |= 1u << l; return m; };
                uint32_t validMask = ballot([&](uint32_t t) { return valid[t]; });
                uint32_t bitVotes[8];
                for (uint32_t b = 0; b < 8; ++b) bitVotes[b] = ballot([&](uint32_t t) { return ((dig[t] >> b) & 1u) != 0; });
                for (uint32_t l = 0; l < SIMD; ++l) {
                    uint32_t t = sg * SIMD + l;
                    uint32_t peers = validMask;
                    for (uint32_t b = 0; b < 8; ++b) { bool bit = ((dig[t] >> b) & 1u) != 0; peers &= bit ? bitVotes[b] : ~bitVotes[b]; }
                    uint32_t lt = (l == 0) ? 0u : ((1u << l) - 1u);
                    rank[t] = (uint32_t)__builtin_popcount(peers & lt);
                    peersMask[t] = peers;
                    if (valid[t] && rank[t] == 0) sgCounts[sg][dig[t]] = (uint32_t)__builtin_popcount(peers);
                }
            }
            uint32_t tileTotals[RADIX];
            for (uint32_t d = 0; d < RADIX; ++d) {
                uint32_t running = 0;
                for (uint32_t s = 0; s < 8; ++s) { uint32_t c = sgCounts[s][d]; sgCounts[s][d] = running; running += c; }
                tileTotals[d] = running;
            }
            for (uint32_t t = 0; t < THREADS; ++t) if (valid[t]) {
                uint32_t dst = digitOffset[dig[t]] + sgCounts[t / SIMD][dig[t]] + rank[t];
                kout[dst] = key[t]; vout[dst] = val[t];
            }
            for (uint32_t d = 0; d < RADIX; ++d) digitOffset[d] += tileTotals[d];
        }
    }
}

int main() {
    std::mt19937 rng(7);
    int failures = 0;
    for (uint32_t n : {0u, 1u, 5u, 255u, 256u, 257u, 1000u, 65537u, 300001u, 1234567u}) {
        // scan
        std::vector<uint32_t> in(n), out; uint32_t total = 0;
        for (auto& v : in) v = rng() % 9;
        gpuScan(in, out, total);
        uint32_t run = 0; bool okScan = true;
        for (uint32_t i = 0; i < n; ++i) { if (out[i] != run) okScan = false; run += in[i]; }
        okScan = okScan && total == run;
        // sort (keys with many duplicates to test stability)
        std::vector<uint32_t> k(n), v(n), k2(n), v2(n);
        for (uint32_t i = 0; i < n; ++i) { k[i] = (rng() % 4000u) << 20 | (rng() % 3u); v[i] = i; }
        std::vector<std::pair<uint32_t, uint32_t>> ref(n);
        for (uint32_t i = 0; i < n; ++i) ref[i] = {k[i], v[i]};
        std::stable_sort(ref.begin(), ref.end(), [](auto& a, auto& b) { return a.first < b.first; });
        for (uint32_t pass = 0; pass < 4; ++pass) { radixPass(k, v, k2, v2, n, pass * 8); std::swap(k, k2); std::swap(v, v2); }
        bool okSort = true;
        for (uint32_t i = 0; i < n; ++i) if (k[i] != ref[i].first || v[i] != ref[i].second) { okSort = false; break; }
        printf("n=%8u  scan %s  sort %s\n", n, okScan ? "ok" : "FAIL", okSort ? "ok (stable)" : "FAIL");
        failures += !okScan + !okSort;
    }
    printf(failures ? "SORTCHECK FAILED\n" : "SORTCHECK PASSED\n");
    return failures ? 1 : 0;
}
