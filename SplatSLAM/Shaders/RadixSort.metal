// RadixSort.metal — stable LSD radix sort of (uint key, uint value) pairs, 8 bits per pass.
// Reduce-then-scan structure with a fixed grid of SP_GROUPS x SP_THREADS threads; the element
// count is read from a buffer (device address space) so the sort can follow GPU-generated work
// without CPU sync.
// Ranking inside a 256-element tile uses SIMD ballots (multi-split), see Tools/sortcheck for a
// lane-accurate CPU emulation of this exact algorithm.
#include "MetalCommon.h"

kernel void radix_histogram(device const uint* keys   [[buffer(0)]],
                            device uint* hist         [[buffer(1)]],   // [SP_RADIX * SP_GROUPS], digit major
                            device const uint* countPtr [[buffer(2)]],
                            constant uint& shift      [[buffer(3)]],
                            uint gid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint localHist[SP_RADIX];
    atomic_store_explicit(&localHist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n = countPtr[0];
    uint chunk = (n + SP_GROUPS - 1u) / SP_GROUPS;
    uint begin = gid * chunk;
    uint end = min(begin + chunk, n);
    for (uint i = begin + tid; i < end; i += SP_THREADS) {
        uint d = (keys[i] >> shift) & 0xFFu;
        atomic_fetch_add_explicit(&localHist[d], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    hist[tid * SP_GROUPS + gid] = atomic_load_explicit(&localHist[tid], memory_order_relaxed);
}

// Single threadgroup: exclusive scan over the whole digit-major histogram (65,536 entries).
kernel void radix_scan_hist(device uint* hist [[buffer(0)]],
                            uint tid  [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint scratch[9];
    const uint PER = (SP_RADIX * SP_GROUPS) / SP_THREADS;
    uint base = tid * PER;
    uint s = 0u;
    for (uint k = 0u; k < PER; ++k) s += hist[base + k];
    uint total = 0u;
    uint running = sp_tg_exclusive_scan_256(s, lane, sg, scratch, total);
    for (uint k = 0u; k < PER; ++k) {
        uint v = hist[base + k];
        hist[base + k] = running;
        running += v;
    }
}

kernel void radix_scatter(device const uint* keysIn  [[buffer(0)]],
                          device const uint* valsIn  [[buffer(1)]],
                          device uint* keysOut       [[buffer(2)]],
                          device uint* valsOut       [[buffer(3)]],
                          device const uint* hist    [[buffer(4)]],
                          device const uint* countPtr [[buffer(5)]],
                          constant uint& shift       [[buffer(6)]],
                          uint gid  [[threadgroup_position_in_grid]],
                          uint tid  [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint digitOffset[SP_RADIX];
    threadgroup uint sgCounts[8 * SP_RADIX];
    threadgroup uint tileTotals[SP_RADIX];

    digitOffset[tid] = hist[tid * SP_GROUPS + gid];
    uint n = countPtr[0];
    uint chunk = (n + SP_GROUPS - 1u) / SP_GROUPS;
    uint begin = gid * chunk;
    uint end = min(begin + chunk, n);
    uint laneMaskLt = (lane == 0u) ? 0u : ((1u << lane) - 1u);

    for (uint base = begin; base < end; base += SP_THREADS) {   // uniform loop
        uint i = base + tid;
        bool valid = i < end;
        uint key = 0u;
        uint val = 0u;
        if (valid) {
            key = keysIn[i];
            val = valsIn[i];
        }
        uint d = (key >> shift) & 0xFFu;

        for (uint s = 0u; s < 8u; ++s) sgCounts[s * SP_RADIX + tid] = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // lanes of this SIMD-group holding the same digit
        uint peers = uint(static_cast<ulong>(simd_ballot(valid)));
        for (uint b = 0u; b < 8u; ++b) {
            bool bit = ((d >> b) & 1u) != 0u;
            uint vote = uint(static_cast<ulong>(simd_ballot(bit)));
            peers &= bit ? vote : ~vote;
        }
        uint rank = popcount(peers & laneMaskLt);
        if (valid && rank == 0u) sgCounts[sg * SP_RADIX + d] = popcount(peers);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // per digit (thread tid owns digit tid): exclusive prefix over the 8 SIMD-groups
        uint run = 0u;
        for (uint s = 0u; s < 8u; ++s) {
            uint c = sgCounts[s * SP_RADIX + tid];
            sgCounts[s * SP_RADIX + tid] = run;
            run += c;
        }
        tileTotals[tid] = run;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid) {
            uint dst = digitOffset[d] + sgCounts[sg * SP_RADIX + d] + rank;
            keysOut[dst] = key;
            valsOut[dst] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        digitOffset[tid] += tileTotals[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
