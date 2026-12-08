// Scan.metal — utility fill and a reduce-then-scan exclusive prefix sum.
// The scan always uses SP_GROUPS threadgroups of SP_THREADS threads; each group owns a
// contiguous chunk. Element counts are read through `device` memory (never `constant`):
// counts produced by an earlier dispatch must not be eligible for constant-buffer preloading.
#include "MetalCommon.h"

kernel void fill_uint(device uint* buffer       [[buffer(0)]],
                      constant uint& value      [[buffer(1)]],
                      constant uint& count      [[buffer(2)]],
                      uint i [[thread_position_in_grid]])
{
    if (i < count) buffer[i] = value;
}

kernel void scan_reduce(device const uint* input   [[buffer(0)]],
                        device uint* partials      [[buffer(1)]],
                        device const uint* countPtr [[buffer(2)]],
                        uint gid  [[threadgroup_position_in_grid]],
                        uint tid  [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint scratch[8];
    uint n = countPtr[0];
    uint chunk = (n + SP_GROUPS - 1u) / SP_GROUPS;
    uint begin = gid * chunk;
    uint end = min(begin + chunk, n);
    uint s = 0u;
    for (uint i = begin + tid; i < end; i += SP_THREADS) s += input[i];
    s = simd_sum(s);
    if (lane == 0u) scratch[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint t = 0u;
        for (uint k = 0u; k < 8u; ++k) t += scratch[k];
        partials[gid] = t;
    }
}

// One threadgroup: exclusive scan of the SP_GROUPS partial sums. Writes the total into
// counts[totalSlot] and min(total, clampMax) into counts[clampSlot].
kernel void scan_partials(device uint* partials      [[buffer(0)]],
                          device uint* counts        [[buffer(1)]],
                          constant uint& totalSlot   [[buffer(2)]],
                          constant uint& clampSlot   [[buffer(3)]],
                          constant uint& clampMax    [[buffer(4)]],
                          uint tid  [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint scratch[9];
    uint v = partials[tid];
    uint total = 0u;
    uint ex = sp_tg_exclusive_scan_256(v, lane, sg, scratch, total);
    partials[tid] = ex;
    if (tid == 0u) {
        counts[totalSlot] = total;
        counts[clampSlot] = min(total, clampMax);
    }
}

kernel void scan_downsweep(device const uint* input    [[buffer(0)]],
                           device uint* output         [[buffer(1)]],
                           device const uint* partials [[buffer(2)]],
                           device const uint* countPtr [[buffer(3)]],
                           uint gid  [[threadgroup_position_in_grid]],
                           uint tid  [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint scratch[9];
    uint n = countPtr[0];
    uint chunk = (n + SP_GROUPS - 1u) / SP_GROUPS;
    uint begin = gid * chunk;
    uint end = min(begin + chunk, n);
    uint running = partials[gid];
    // `base` and `end` are identical for every thread of the group -> uniform loop
    for (uint base = begin; base < end; base += SP_THREADS) {
        uint i = base + tid;
        uint v = 0u;
        if (i < end) v = input[i];
        uint tileTotal = 0u;
        uint ex = sp_tg_exclusive_scan_256(v, lane, sg, scratch, tileTotal);
        if (i < end) output[i] = running + ex;
        running += tileTotal;
    }
}
