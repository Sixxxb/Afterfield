import Foundation
import Metal

/// Exclusive prefix sum (reduce-then-scan, fixed grid of SP_GROUPS threadgroups).
final class GPUScan {
    private let ctx: MetalContext
    private let partials: MTLBuffer
    private let countScratch: MTLBuffer
    private let reducePSO: MTLComputePipelineState
    private let partialsPSO: MTLComputePipelineState
    private let downsweepPSO: MTLComputePipelineState

    init(ctx: MetalContext) {
        self.ctx = ctx
        partials = ctx.makeBuffer(length: Int(SP_GROUPS) * 4, label: "scan.partials")
        countScratch = ctx.makeBuffer(length: 16, label: "scan.count")
        reducePSO = ctx.pipeline("scan_reduce")
        partialsPSO = ctx.pipeline("scan_partials")
        downsweepPSO = ctx.pipeline("scan_downsweep")
    }

    /// output[i] = sum(input[0..<i]); counts[totalSlot] = total; counts[clampSlot] = min(total, clampMax)
    func encode(_ enc: MTLComputeCommandEncoder, input: MTLBuffer, output: MTLBuffer, count: CountSource,
                counts: MTLBuffer, totalSlot: UInt32, clampSlot: UInt32, clampMax: UInt32) {
        let groups = Int(SP_GROUPS), threads = Int(SP_THREADS)
        let (countBuf, countOff) = ctx.resolveCount(enc, count, scratch: countScratch)

        enc.setBuffer(input, offset: 0, index: 0)
        enc.setBuffer(partials, offset: 0, index: 1)
        enc.setBuffer(countBuf, offset: countOff, index: 2)
        enc.dispatchGroups(reducePSO, groups: groups, threads: threads)

        enc.setBuffer(partials, offset: 0, index: 0)
        enc.setBuffer(counts, offset: 0, index: 1)
        enc.setValue(totalSlot, index: 2)
        enc.setValue(clampSlot, index: 3)
        enc.setValue(clampMax, index: 4)
        enc.dispatchGroups(partialsPSO, groups: 1, threads: threads)

        enc.setBuffer(input, offset: 0, index: 0)
        enc.setBuffer(output, offset: 0, index: 1)
        enc.setBuffer(partials, offset: 0, index: 2)
        enc.setBuffer(countBuf, offset: countOff, index: 3)
        enc.dispatchGroups(downsweepPSO, groups: groups, threads: threads)
    }
}

/// Stable LSD radix sort of (key, value) pairs, 8 bits per pass. Returns the buffers holding
/// the sorted result (the temporaries after an odd number of passes).
final class GPURadixSort {
    private let ctx: MetalContext
    private let hist: MTLBuffer
    private let countScratch: MTLBuffer
    private let histPSO: MTLComputePipelineState
    private let scanPSO: MTLComputePipelineState
    private let scatterPSO: MTLComputePipelineState

    init(ctx: MetalContext) {
        self.ctx = ctx
        hist = ctx.makeBuffer(length: Int(SP_RADIX) * Int(SP_GROUPS) * 4, label: "radix.hist")
        countScratch = ctx.makeBuffer(length: 16, label: "radix.count")
        histPSO = ctx.pipeline("radix_histogram")
        scanPSO = ctx.pipeline("radix_scan_hist")
        scatterPSO = ctx.pipeline("radix_scatter")
    }

    @discardableResult
    func encode(_ enc: MTLComputeCommandEncoder, keys: MTLBuffer, values: MTLBuffer,
                tmpKeys: MTLBuffer, tmpValues: MTLBuffer, count: CountSource,
                passes: Int) -> (keys: MTLBuffer, values: MTLBuffer) {
        let groups = Int(SP_GROUPS), threads = Int(SP_THREADS)
        let (countBuf, countOff) = ctx.resolveCount(enc, count, scratch: countScratch)
        var srcK = keys, srcV = values, dstK = tmpKeys, dstV = tmpValues
        for pass in 0..<passes {
            let shift = UInt32(pass * 8)
            enc.setBuffer(srcK, offset: 0, index: 0)
            enc.setBuffer(hist, offset: 0, index: 1)
            enc.setBuffer(countBuf, offset: countOff, index: 2)
            enc.setValue(shift, index: 3)
            enc.dispatchGroups(histPSO, groups: groups, threads: threads)

            enc.setBuffer(hist, offset: 0, index: 0)
            enc.dispatchGroups(scanPSO, groups: 1, threads: threads)

            enc.setBuffer(srcK, offset: 0, index: 0)
            enc.setBuffer(srcV, offset: 0, index: 1)
            enc.setBuffer(dstK, offset: 0, index: 2)
            enc.setBuffer(dstV, offset: 0, index: 3)
            enc.setBuffer(hist, offset: 0, index: 4)
            enc.setBuffer(countBuf, offset: countOff, index: 5)
            enc.setValue(shift, index: 6)
            enc.dispatchGroups(scatterPSO, groups: groups, threads: threads)

            swap(&srcK, &dstK)
            swap(&srcV, &dstV)
        }
        return (srcK, srcV)
    }
}
