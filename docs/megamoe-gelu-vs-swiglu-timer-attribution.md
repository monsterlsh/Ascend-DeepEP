# MegaMoE GELU vs SwiGLU 打点归因报告

> 目的：把 EP16 / EP32 上 GELU 与 SwiGLU 的真实 timer 数据、代码路径差异和归因结论固化下来，让后续接手的人或 AI 能直接判断“哪些差异是激活函数本身，哪些是 early-weighting / prefetch 路径，哪些是共核反压”，避免把组合效应误记到 GELU 头上。

---

## 0. EP16 W4A8 归因摘要

1. **激活与量化**。GELU early 每个 epilogue tile 为 51.92 µs，SwiGLU late 为 5.93 µs。这个 span 包含 GM 读、激活、MX 量化、写回和同步。首窗两臂每个 tile 分别处理 256 和 128 个逻辑输出列。
2. **GMM1 输入就绪**。GELU 的 `AIC_GMM1_WAIT` 每核累计 1176.9 µs。AIC 等待 Dispatch 发布当前 M 组所需的全部行。AIV0 的 `AIV_GMM1_PROLOGUE` 同时覆盖 W4 权重展开和缓冲等待，这两个时长可能沿同一依赖链增长。
3. **Dispatch**。历史实现的 early 路径在每行载荷中附带对齐后的 Top-K 权重，并在写 metadata 前提取选中的权重。分析 17.16 µs 对 7.28 µs 的差异，需要区分每行处理成本、每次 span 覆盖的行数与相邻 span 的调度间隔。
4. **比较口径**。GELU early 和 SwiGLU late 同时改变加权位置、投影形状、小窗 gate/up 融合、wave 预算及 AIV1 调度。下表记录原始对照实验，修复后的收益需要单独测量。
5. **端到端**：EP16 L01 W4A8，GELU 1.640 M token/s vs SwiGLU 3.246 M token/s；首窗掩盖率 Total **54.55% vs 63.53%（-8.97 pp）**。EP32 诊断值 **50.21% vs 55.11%（-4.90 pp）**，但非正式验收（两节点 build 不一致）。

---

## 1. 数据来源与可复现性

| 项 | 值 |
|---|---|
| 用例 | L01，BS=39280/卡，E=800，EP=16，topK=25，GMM1 为 GELU 4096×1536 / SwiGLU 4096×3072，GMM2 为 1536×4096 |
| 量化 | W4A8（`fp8xfp4`） |
| 拓扑 | 单机 16 卡，`backend=mte` |
| GELU arm | `gelu/perf-w4a8`，`run_id=071cd34d-1a3b-4ab7-85a2-aa8bb8d5d7d9`，`topk_weights_type=1` |
| SwiGLU arm | `swiglu/perf-w4a8`，`topk_weights_type=0` |
| timer ranks | `[0, 4, 8, 12]` |
| window | `window_tokens=256`，`windows_per_forward=154`，`iters=3` |

---

## 2. 测量口径（必须先读）

1. **单核中位数，不是跨核总和**。本文“每核耗时”指：对 28 个 AIV/AIC 核，各自累加该事件时长，再取中位数；“每核次数”同理。跨核总和会被核数放大，不能直接当延迟看。
2. **WAIT 的生产者**。`AIC_GMM1_WAIT` 测量 AIC 等待 Dispatch 行计数达标的时间。`AIV_SWIGLU_WAIT` 测量显式等待 GMM1 输出 tile 的时间。
3. **span 的边界**。显式 tile WAIT 结束后，timer 会重设 tile 的起点。其余流水同步、访存与计算仍可进入执行 span。
4. **首窗**。掩盖率只统计第一个 physical window（token `[0,256)`），不是全 batch；`Total` 是 Dispatch 与 Combine 的并集。
5. **有效输出元素**。两臂的激活输出宽都是 1536。256-token 窗下 SwiGLU 走小 batch gate/up 融合，每个逻辑 tile 输出 128 列，GELU 输出 256 列。跨臂比较时按实际有效行数 × 列数归一化。
6. **就绪探测**。独立 AIV1 调度在启动 tile timer 前探测标志。未就绪时可先做其他工作，这种探测不会产生 `AIV_SWIGLU_WAIT`。

---

## 3. 真实数据

### 3.1 首窗阶段分解（timer_breakdown，rank 0）

| 指标 | GELU | SwiGLU | 比值 |
|---|---:|---:|---:|
| head（到 dispatch） | 239.3 µs | 48.0 µs | 4.99× |
| launch（dispatch→首个 GMM） | 42.0 µs | 35.3 µs | 1.19× |
| **GMM window** | **1805.8 µs** | **1077.3 µs** | **1.68×** |
| tail | 345.5 µs | 85.8 µs | 4.03× |
| **visible span** | **2432.6 µs** | **1246.4 µs** | **1.95×** |
| GMM1 spans | 168.5 µs | 378.6 µs | 0.45× |
| GMM2 spans | 233.6 µs | 175.8 µs | 1.33× |
| **GMM uncovered** | **1403.7 µs** | **522.8 µs** | **2.68×** |
| input sync max | 191.9 µs | — | — |

> GMM uncovered 从全核首末 GMM 边界中扣除最后完成的 AIC 的 GMM spans。它包括这个核的启动偏移及未记录的间隙，无法直接换算为可回收的时间。

### 3.2 每核事件统计（rank 0，28 核中位数）

| 事件 | GELU 每核总耗时 | GELU 每核次数 | GELU 单次 | SwiGLU 每核总耗时 | SwiGLU 每核次数 | SwiGLU 单次 | 总耗时比 | 单次比 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `AIV_GMM1_PROLOGUE` | **1344.7 µs** | 50 | **26.89 µs** | 408.8 µs | 50 | 8.18 µs | **3.29×** | **3.29×** |
| `AIV_DISPATCH` | **857.8 µs** | 50 | **17.16 µs** | 334.7 µs | 46 | 7.28 µs | **2.56×** | **2.36×** |
| `AIV_SWIGLU` | **571.1 µs** | 11 | **51.92 µs** | 124.6 µs | 21 | 5.93 µs | **4.58×** | **8.75×** |
| `AIV_SWIGLU_WAIT` | — | 0 | — | 93.1 µs | 21 | 4.43 µs | — | — |
| `AIC_GMM1` | 153.7 µs | 11 | 13.97 µs | 371.3 µs | 21 | 17.68 µs | 0.41× | 0.79× |
| `AIC_GMM1_WAIT` | **1176.9 µs** | 11 | **106.99 µs** | 42.1 µs | 21 | 2.00 µs | **27.9×** | **53.5×** |
| `AIV_COMBINE` | 553.9 µs | 50 | 11.08 µs | 376.9 µs | 50 | 7.54 µs | 1.47× | 1.47× |
| `AIV_COMBINE_WAIT` | — | 0 | — | 22.0 µs | 50 | 0.44 µs | — | — |
| `AIC_GMM2` | 229.8 µs | 29 | 7.92 µs | 180.4 µs | 29 | 6.22 µs | 1.27× | 1.27× |
| `AIC_GMM2_WAIT` | 211.6 µs | 29 | 7.30 µs | 125.0 µs | 29 | 4.31 µs | 1.69× | 1.69× |
| `AIV_GMM2_PROLOGUE` | 461.2 µs | 50 | 9.22 µs | 306.4 µs | 50 | 6.13 µs | 1.51× | 1.51× |

> 每核 50 次 prologue 是外层 expert slice 次数。每个 slice 分到的实际 tile、有效行数和内部等待都可不同。Dispatch span 也可能一次覆盖多个专家。

### 3.3 跨核总和（aggregate_events，rank 0）

| 事件 | GELU sum_us | SwiGLU sum_us |
|---|---:|---:|
| `AIV_GMM1_PROLOGUE` | 37299.6 | 11467.0 |
| `AIC_GMM1_WAIT` | 33040.0 | 1167.9 |
| `AIV_DISPATCH` | 24106.1 | 9352.8 |
| `AIV_SWIGLU` | 15567.5 | 3489.7 |
| `AIV_COMBINE` | 15325.4 | 10539.7 |
| `AIV_GMM2_PROLOGUE` | 12884.0 | 8568.9 |
| `AIC_GMM2_WAIT` | 6357.7 | 3386.0 |
| `AIC_GMM2` | 6321.4 | 5039.9 |
| `AIC_GMM1` | 4354.5 | 10443.1 |

> 注意：这是 28 核求和，只用于看“总工作量/总占用”，不要当单核延迟。

### 3.4 EP16 首窗掩盖率（`native-overlap.json`）

| 阶段 | GELU | SwiGLU | 差值 |
|---|---:|---:|---:|
| Dispatch | 57.58% | 64.83% | -7.24 pp |
| Combine | 55.80% | 64.03% | -8.23 pp |
| **Total** | **54.55%** | **63.53%** | **-8.97 pp** |
| 通信 envelope（Total） | 8307.5 µs | 4559.6 µs | +82% |
| 计算 envelope（Total） | 4532.0 µs | 2896.6 µs | +56% |
| 端到端吞吐 | 1,640,233 token/s | 3,245,661 token/s | -49% |

### 3.5 EP32 诊断掩盖率（非正式）

| 阶段 | GELU | SwiGLU | 差值 |
|---|---:|---:|---:|
| Dispatch | 68.13% | 62.50% | +5.64 pp |
| Combine | 38.18% | 54.94% | -16.76 pp |
| **Total** | **50.21%** | **55.11%** | **-4.90 pp** |
| 分节点 Total | node0 -2.69 pp / node1 -7.10 pp | | |

> EP32 的 Dispatch 方向与 EP16 相反（GELU 更好），但 Combine 大幅变差，Total 仍不达标。因两节点 wheel/source SHA 不一致，该结果**不是正式验收值**，只用于定位方向。

---

## 4. W4A8 调用链

### 4.1 激活与 LUT

`RunReadyGmm1ActivationTileA8W4` 或顺序调度的 AIV1 消费 GMM1 的 GM 输出。early 额外读取路由权重。随后 `BlockEpilogueActivationMxQuant::operator()` 执行激活、MX 量化、输出与 scale 写回。查表和向量 erf 只替换其中的 GELU factor 计算。旧版 MTE forward 重建 tiling 时会丢失准备好的 `geluLutWords`。历史 trace 未记录设备实际采用的 GELU 实现。[W4A8 激活](../experiments/megamoe/csrc/kernels/mega_moe_common/stage/mega_moe_gmm1_activation.hpp) · [epilogue](../experiments/megamoe/csrc/kernels/mega_moe/epilogue/block_epilogue_activation_mx_quant.hpp) · [host plan](../experiments/megamoe/csrc/forward.cpp)

### 4.2 Dispatch 输入与 AIV0 权重展开

`PublishGmm1TileReady` 在行数据可见后更新 `flagDispatchToGmm1Ptr`。`WaitForGmm1InputReady` 等待当前 M 组的行数达标，记录为 `AIC_GMM1_WAIT`。另一个并行任务由 AIV0 执行，调用链为 `Gmm1ExecA8W4 → RunGmm1CatlassTiles → Gmm1Aiv0PrologueA8W4 → Dequantize`。权重展开可在复用 L1 B 槽时等待 AIC，slice 结束还要收回缓冲。Dispatch 供数延迟可以同时拉长两个核的 span。[Dispatch 发布](../experiments/megamoe/csrc/kernels/mega_moe/stage/mega_moe_token_dispatch.hpp) · [GMM1 消费](../experiments/megamoe/csrc/kernels/mega_moe_common/stage/mega_moe_gmm1_activation.hpp) · [AIV0 缓冲归还](../experiments/megamoe/csrc/kernels/mega_moe/catlass_gmm/mega_moe_grouped_matmul.hpp)

### 4.3 Dispatch 搬运与调度

原 EP16 MTE early 路径按行搬运对齐后的整个权重列表，K=25 时增加 128 B。消费端需等待 MTE2 并提取所选权重。AIV1 也负责任务调度，ready 的激活或 Combine 可以推迟下一次 Dispatch。常规 slice 的 `AIV_DISPATCH` 从恢复专家 prefix 后开始；环形 workspace 路径将首个 wave 合并为一个 Dispatch span。两种调度的 50 和 46 次记录不能直接按相同工作量比较。[权重载荷](../experiments/megamoe/csrc/forward.cpp) · [Dispatch 与 AIV1 调度](../experiments/megamoe/csrc/kernels/mega_moe/mega_moe_wave_a8w4.hpp)

## 5. 验证优先级

在进程创建 MTE plan 之前设置 `DEEPEP_MEGAMOE_MTE_GELU_IMPL`。默认 `auto` 在本次窗口的 UB 布局允许时使用已校准的查表，`erf` 走向量 erf，`lut` 要求查表可用。分别在两次独立运行中使用 `lut`、`erf`，可以固定 GELU early 的权重、路由和 tile 形状。主窗和尾窗各自保有查表，临时 workspace 可继续共享。运行结束后，`resources.json` 中的 `mte_gelu_lut_words` 和有尾窗时的 `mte_tail_gelu_lut_words` 给出各自实际传给内核的表长，0 表示使用 erf。

EP16 early Dispatch 现在保留源行的完整 stride，单次 DMA 截止在所选 slot 所在的 32 B 块末尾。K=25 时，slot 0–7、8–15、16–23、24 分别少读 96、64、32、0 B。按各 slot 等频计算得到平均 61.44 B/路由行。MTE 在等待标量提取权重前提交 token 和 scale 写出，metadata 写出仍依赖选中权重就绪。节省的读取字节数由布局推得，流水重叠和端到端收益待测。

`timer_breakdown.json` 的 `dispatch_input_wait_by_rows` 按 expert 和输入行段汇总 AIC 等待。首个消费者观察到 ready 的时间以本 rank 第一段 Dispatch 开始为原点。未记录发布端最后一次行计数更新的精确时刻。对最后完成的 AIC 核组，可以结合 `wait_prologue_overlap_us`、`dispatch_span_mean_us` 与 `dispatch_gap_mean_us` 区分同时发生的等待和两次 Dispatch 之间的调度间隙。

| 实验 | 固定条件 | 观察指标 |
|---|---|---|
| GELU LUT / erf | 同一 EP16 GELU early、有效 M×N、输入、权重和路由 | 全窗及尾窗 golden，epilogue ns/有效输出元素，关闭 timer 的全 batch token/s |
| early Dispatch 优化前后 | 同一 EP16 GELU early、物理窗与路由行 | 每行搬运耗时、相邻 Dispatch 间隔、同 expert/M 组的输入等待、无 timer 的全 batch token/s |
| activation × weighting 四组 | 同一 build、EP16、W4A8、物理窗、路由及 seed；核对各 manifest | 比较完整路径，并记录实际 gate/up 融合、tile 宽度、wave 预算与 workspace 调度 |

按 L01 默认 balanced 路由，256-token 首窗内每个源 rank 给每个专家分配 8 行，16 个源合计 128 行。early 的 M128 子块一次即可处理这个专家。若改测更大的窗口或偏斜路由，先统计超过 128 行的 tile 占比，再评估 UB 容量、LUT 特化和 GMM2 ready 计数。[L01 路由](../experiments/megamoe/python/deep_ep_experimental/megamoe/benchmark.py)

## 6. 数据边界

1. 跨核 sum 表示累计占用；rank 的可见时长见 §3.1。
2. EP16 与 EP32 的 Dispatch 掩盖率变化方向相反。EP32 的两个节点使用了不同 build（`f55e4ce1` 与 `c5005053`），正式比较需要统一 wheel/source SHA，并汇总两节点采样 rank 的原始结果。
3. SwiGLU arm 的 `input_sync_max_us` 为 null，只表示该次 trace 没有记录该事件。

---
