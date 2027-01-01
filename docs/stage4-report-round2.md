# 阶段 4 报告（第二轮）：磁盘专家层提速 — VRAM/HOST 分层调优 + skipfill 实验

> 接续 [`stage3-report.md`](stage3-report.md)（磁盘流式专家层，5.6 tok/s 天花板）与
> [`stage4-report-round1.md`](stage4-report-round1.md)（第一轮：GSQ-RCO Q2_0 原生路径打通 + 63.6 tok/s）。
> 本轮由 DSH 手机端（Codex 子智能体）接手执行，时间 2027-01-01 深夜 ~ 2027-01-02 凌晨。

## 0. 背景速览

阶段 3B 之后换了模型量化：从 UD-IQ3_XXS（专家 47.5 GiB）换成 **GSQ-RCO Q2_0**（ggml type 42，
64 值/18 字节，专家总量约 34 GiB，24576 个路由专家 + PLE 表 28.8 GiB mmap）。第一轮
（round1）打通了 Q2_0 的 decode/prefill 内核（`qdot.cuh`、`moe_mma_iq.cuh` 等），并修了
一个关键 bug（`bias` 必须 `0x6401`，否则权重放大 ~1000 倍 → NaN 崩溃），随后做了：

- 加载期把 761 个稠密张量反量化→重编码为 Q8_0/F32，GPU 布置完后调用新增的
  `Gguf::release_converted()` 释放 3.82 GiB 不再需要的转换缓冲，为 pinned host 专家层腾出空间。
- 第一轮最佳：`HOST=22.2 VRAM=11.5`，稳态 **63.6 tok/s**（15.72 ms/token）。

第二轮目标：验证 HOST/VRAM 分层边界 + 探索源码级优化。

## 1. 分层调优实测（第二轮）

所有实验均为同一进程 3 个串行请求、每个生成 70 token；日志见 [`logs/`](../logs/)。

| 配置 | 请求 1（冷） | 请求 2 | 请求 3（稳态） | 备注 |
|---|---:|---:|---:|---|
| HOST=20, VRAM=9.4（基线） | 14.5 | 37.2 | 56.2 tok/s | 1741 个冷专家走 mmap 磁盘慢路径 |
| HOST=22, VRAM=9.4 | 14.3 | 33.8 | 55.1 | host 加大无收益 |
| HOST=22.2, VRAM=9.4 | 14.4 | 34.0 | 54.6 | 同上 |
| HOST=22.2, VRAM=11 | 16.6 | 55.8 | 63.5 | 显存槽↑开始生效 |
| HOST=22.2, **VRAM=11.5** | 12.9 | 57.1 | **63.6** | 8932 专家进 VRAM，余 505 MiB |
| HOST=22.2, VRAM=12 | — | — | OOM | warm verify `moe_down` OOM，不可用 |
| HOST=100, VRAM=11 | 12.3 | 56.5 | 63.5 | host 全 pin 无额外收益（页缓存已够） |

关键结论：
- **HOST 层 20→22.2 无收益**：释放转换内存后页缓存已能兜住长尾；
- **VRAM 槽 9.4→11.5 是主要提速来源**（56.2→63.6 tok/s，+13%）：更多专家免 PCIe 搬运；
- 显存红线在 11.5~12 之间，`VRAM=12` 时 warm 阶段就 OOM；
- 冷启动 14 tok/s 的元凶是非 pinned 冷专家的 mmap 磁盘读（~44 ms/token），host 全 pin 后消失。

## 2. skipfill 源码实验（第二轮中途产物）

第二轮 Codex 子代理在结束前完成了两处源码实验（备份 `.bak-0102` 可对照）：

1. `moe.cuh`：`k_moe_down` 类 kernel 里加 `if (r < rpb && row < w.nrows)` 行过滤——
   跳过无效 job 行，避免越界行做无用 DMA/计算；
2. `moe.cuh`：`DN_THREADS % nu` 分裂判定加 `&& TA != T_Q2_0`——Q2_0 的单元划分不整除时
   仍走 warp-a-row 路径（Q2_0 的 layout 下另一路径更快）；
3. `engine.cu`：相对 `.bak-0102` 有 ~28 行 diff（job 计划构造微调）；
4. 新增 `engine_parts.hpp`（从 engine_common.cu 拆出的模型无关声明头）。

**实测**（`logs/fnx-skipfill-0102.log`，HOST=22.2 VRAM=11.5，3×64 token）：

```
64.6 / 64.8 / 64.7 tok/s（15.4~15.5 ms/token），EXIT=0，语义正确
```

比第一轮 63.6 tok/s 略好（+1~2%），属于可保留改动。完整 diff 见
[`patches/basalt-1card-stage4-full-0102.patch`](../patches/basalt-1card-stage4-full-0102.patch)。

## 3. 第三轮验收（2027-01-02 00:56）

对当前源码重新构建后正式验收（`logs/fnx-accept3-0102.log`，HOST=22.2 VRAM=11.5，3×70 token）：

```
13.2 / 58.5 / 67.2 tok/s（第三请求 14.89 ms/token），EXIT=0，无 NaN
```

**稳态 67.2 tok/s 为项目最佳**，相比阶段 3B 的 5.6 tok/s 提升 **12 倍**，
相比第一轮 63.6 tok/s 提升 5.7%。

## 4. 剖析与剩余瓶颈

verbose 剖析（`logs/verb-before-11.5.log`、`logs/verb.log`）与 nsys 抓样
（`logs/fnx-nsys-run*.log`）显示剩余 14.9 ms/token 的大头：

1. **`disk_experts_fill()` 逐层串行**：每层把 plan/slot 表 D2H + `cudaStreamSynchronize`，
   然后逐专家提交 H2D——同步与串行占大头，改异步批量/双缓冲是下一步最大头；
2. **PLE 大表散行读**：28.8 GB `per_layer_token_embd` 每 token ~24 个 mmap 散行；
3. **Q2_0 GEMV**：仍是 `__byte_perm`+DP4A 单行路径，两行共享激活/LUT 化未做；
4. MTP/投机窗口未启用（`--draft none`）。

优化方向调研见 [`decode-speed-survey.md`](decode-speed-survey.md)（T-MAC/Vec-LUT 位平面、
Tideway 分段 CUDA Graph、MoE-SpeQ 预取等）。

## 5. 复现命令

```bash
# txd (RTX 2080 Ti 22G, 30GiB RAM)
cd ~/basalt-turing && make -C build-1card -j8 basalt-1card
pkill -9 -f '[b]in/basalt-1card' || true
HOST=22.2 VRAM=11.5 N=128 bash ~/run2.sh > ~/fnx-best.log 2>&1
```

环境变量：`HOST=` pinned host 专家层 GiB；`VRAM=` 显存专家槽 GiB；`N=` 每请求生成 token 数；
`VERB=1` 逐层 disk 统计；`KEEP=1` 保留转换张量（对照用）。

## 6. 状态

| 阶段 | 状态 |
|---|---|
| Q2_0 原生路径 + 转换内存释放 | ✅ 63.6 tok/s |
| HOST/VRAM 分层调优 | ✅ 63.6 tok/s（VRAM=11.5 最优）|
| skipfill 源码实验 | ✅ 64.8 tok/s |
| 第三轮验收 | ✅ **67.2 tok/s（当前最佳）** |
| disk_experts_fill 异步化 | ⏳ 下一步 |
| PLE 行缓存 / Q2_0 GEMV / MTP | ⏳ |
