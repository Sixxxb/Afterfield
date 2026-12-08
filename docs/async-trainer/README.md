# v8.1 去掉训练线程的同步等待（MapTrainer 流水线化）

状态：第一版，**还没在 Xcode 里编译，也没上真机**。Metal 部分用 `Tools/metalcheck/check.sh` 过了语法检查；Swift 部分只做了人工审阅（这台云端机器没有 Swift/Metal 工具链）。

改动文件：`Engine/MapTrainer.swift`、`Engine/Settings.swift`、`Shaders/MapOps.metal`、`Shaders/ShaderTypes.h`。完整 diff 见 `v8.1-async-trainer.patch`。

## 之前的问题

在线建图的热路径上，训练线程有 6 处 CPU 阻塞等 GPU：

| 位置 | v8.0 行为 |
|---|---|
| `ingest` 开头 | `waitForInflight()`，先把训练流水线排空 |
| `ingest` 末尾 | `waitUntilCompleted()`，等关键帧 command buffer 跑完 |
| `ingest` 内 | `validDepthFraction`：CPU 锁住 LiDAR buffer，逐像素循环 49k 次 |
| `prune` | `waitForInflight()` 之后，tsdfCarve、carveFloaters、prune 三个 command buffer **各自** `waitUntilCompleted` |
| `applyAnchorUpdates` | 先 `waitForInflight()`，再 `waitUntilCompleted()` |
| live 训练 | 同时只允许 1 个训练 command buffer 在飞：GPU 跑完一个，CPU 才开始编码下一个，中间有空泡 |

## 新的设计

1. **GPU 时间线（`MTLSharedEvent`）**。训练线程提交的每个 command buffer 在开头 `encodeWaitForEvent(上一个的值)`，在结尾 `encodeSignalEvent(新值)`（`makeChainedCB` / `commitChained`）。Gaussian 参数 buffer 是 untracked 的（显示线程要无锁读），以前靠 CPU 等待来保证顺序，现在顺序由 GPU 自己保证，CPU 不用等。command buffer 出错时可能走不到 signal，所以出错时由 completion handler 在 CPU 侧把 event 推进，避免后面的 buffer 永远卡住。
2. **待解析结果（`PendingResolve`）**。ingest 和 prune 的结果需要 CPU 读回（追加了多少高斯、prune 留下多少个），读回要等 GPU 跑完。现在不阻塞等，而是登记一个 pending，`step()` 每一轮用 `cb.status` 轮询，跑完了再在训练线程上执行后半段（`finishIngest` / `finishPrune`）。同一时间最多一个 pending。需要的计数在 command buffer 末尾用一个 blit 拷到 `resolveCounts`，所以后面排着的 buffer 复用同一计数槽也不会冲掉结果。
3. **ingest**：不再排空流水线，也不再等待。关键帧在 GPU 上跑的时候训练照常进行，只在前 `n` 个高斯上训练；densify 只往 `n` 之后追加，不会冲突。新关键帧等解析完才进入 `keyframes`。
4. **prune**：TSDF carve、floater carve、prune flags、scan、compaction 合进**一个** command buffer，阶段之间用 `memoryBarrier(scope: .buffers)`（以前是 4 个 buffer、3 次 CPU 等待）。buffer swap 在解析时做；prune 在飞的时候不编码训练（`blocksTraining`），因为 swap 之后旧参数集上的更新会丢。
5. **anchor 修正**：不再等待，靠时间线保证排在已排队的 Adam step 之后、下一个 step 之前。前提是 `map.count` 准确，所以有关键帧、prune 或 detail 追加在飞的时候，修正留在队列里，下一轮再做。
6. **validDepthFraction → GPU**：新 kernel `lidar_valid_count`（MapOps.metal），每个 SIMD-group 用 `simd_sum` 汇总后做一次原子加，写入新的计数槽 `SP_COUNT_LIDAR_VALID = 11`，和关键帧在同一个 command buffer 里。CPU 上的循环删掉了。
7. **关键帧纹理池（`KeyframeTexturePool`，在 Settings.swift 里）**：被驱逐的关键帧，以及离开 HR ring 的 HR 副本，它们的纹理会回收复用。新纹理先从一个 `MTLHeap` 分配，再从 device 分配。HR ring 填满以后，每来一个关键帧就会释放一对约 1 MB 的 HR 纹理、再分配一对，这是最主要的抖动来源。heap 按 HR ring 加 2 份的大小建，上限 64 份（约 64 MB）。
8. **live 允许 2 个 command buffer 在飞**：新设置 `liveMaxInflight = 2`，设成 1 就回到 v8.0 的行为。用时间线算在飞数量（`timelineValue - signaledValue`）。因为前面排着一个 buffer，wall time 会被多算，所以 `wallMsPerIter` 改为只算“上一个 buffer 结束到这个 buffer 结束”的时间，不然 `LiveTrainingBudget` 会把速率减半。

在线路径上已经没有 `waitUntilCompleted` 了。剩下的都在 reset、导出、编辑暂停、自检、benchmark、profile 这些地方，它们本来就要一个静止的地图。

## 我拿不准的地方（需要你确认或真机验证）

- **猜测 1：live 2 个在飞会不会抢显示的 GPU 时间。** v8.0 的注释说 live 只放 1 个，是为了能及时接到下一个关键帧。现在关键帧用轮询，这个理由不成立了。但如果 v8.0 也是为了让显示帧更稳，2 个在飞可能让显示更容易掉帧。验证方法：真机扫同一个房间，`liveMaxInflight` 设 1 和 2 各跑一次，比较 `Demo/live-scan-*.jsonl` 里的 it/s 和显示帧间隔。
- **猜测 2：prune 合并成一个 buffer 之后，`tsdfCarveMs` 现在是整个 prune pass 的 GPU 时间**，不再只是 TSDF carve 本身。HUD 上这个数会变大。要分开的话，可以加 GPU 计数器采样或 timestamp。
- **猜测 3：`memoryBarrier(scope: .buffers)` 足够保证同一个 encoder 里，carve 写 untracked 参数之后 prune_flags 能读到新值。** 按 Metal 文档是这样，但这是唯一一处我没法在 Linux 上验证的同步语义。
- **猜测 4：MTLHeap 的收益不大。** 真正起作用的是空闲列表复用。heap 主要是让 HR ring 内存连续、预先分配。如果 heap 预占的内存（HR ring 240 帧时约 64 MB）在 6 GB 机型上太多，可以把上限调小，或者只保留空闲列表。
- 关键帧现在要晚一两个训练 iteration（约 10–20 ms）才进入 `keyframes`，对采样没有实际影响。

## 怎么验证

1. Xcode 编译（还没做）。
2. 带 `-mapping-diagnostics` 启动跑自检：自检本身没改，用来确认 kernel 都能加载，包括新的 `lidar_valid_count`。
3. 真机扫一遍，和 `Demo/live-scan-final.jsonl` 对比 it/s、keyframeGpuMs、lidarValid（数值应该和 v8.0 基本一样）、prune 前后的高斯数。
4. Instruments → Metal System Trace：训练队列上 command buffer 之间应该没有 CPU 造成的空隙；Time Profiler 里 `SplatSLAM.trainer` 线程不应再停在 `waitUntilCompleted`。
