# 阶段 3B 报告：磁盘流式专家层（单卡 2080 Ti 22G / 30GiB RAM）

## 1. 做了什么

阶段 1-2 确认了内存墙：原版引擎在加载时为全部 24576 个路由专家分配 pinned host 副本
（约 50 GiB），30 GiB RAM 的 txd 必 OOM。阶段 3B 的思路是**完全不分配 host 副本**：
专家权重留在 GGUF mmap 里，VRAM 只开一块专家槽位池（CLOCK 缓存），未命中时按需
从映射拷入。

改动（共 12 个文件，补丁见 `patches/basalt-1card-stage3.patch`，在 fork 的 `588bdc4` 之上）：

| 文件 | 改动 |
|---|---|
| `model.hpp` / `model.cpp` | `ExpertSrc`（每层 gate/up/down 三张专家张量在映射里的基址/矩阵步长/切片偏移）；`FNX_EXPERT_DISK=1` 时加载阶段跳过专家张量（不进 Stager、不做 host 副本），`ExpertCache` 的槽位填充改从映射按 `gate_off/gate_len` 等切片 `cudaMemcpy`；`FNX_EXPERT_VRAM_GIB` 指定槽位预算，按路由 profile 热度排名把最热的专家预填进槽位；`arena=false` |
| `engine.cu` / `engine.hpp` | decode 路径新增 `Engine::disk_experts_fill()`：router 选出计划后把清单和 `slot_of` 读回 host，对每个换入专家从映射 memcpy 出 gate/up/down 三段拼进 pinned staging 再 H2D 到槽位；eager 模式（`FNX_EAGER=1`）下禁止 decode graph capture |
| `prefill.cu` | 磁盘模式强制走 staging：`pf_stage_bytes()` 返回 `NEXP × max(gu_e_stride+down_e_stride)`（能放下一整层 512 个专家）；staging 的 `Pf::Copy` 源改为映射里的三段切片；不足即报错而不是退回 host 原地指针 |
| `engine_common.cu` | `FNX_EAGER=1` 时 `enqueue_batch` 走逐条 launch；warm verify 窗口在 eager 下跳过 graph 捕获/回放 |
| `kernels.cu` / `moe.cuh` / `prefill.cu` | 单卡（`FNX_NCARD==1`）适配：ring 计划/求和直接写回（单卡无跨卡求和）、`pf_ring_plan` 不再要求 ≥2 卡；`moe_down` 的 warp 级 down kernel 适配小 `ncols`（IQ4_NL 的列单位不整除时不再抛错） |

## 2. 实测（txd：RTX 2080 Ti 22G，8 核，30 GiB RAM，NVMe ~1.5 GB/s，模型 UD-IQ3_XXS 4 分片）

模型规模：路由专家总量 **47.50 GiB / 24576 个**（约 1.98 MB/个，48 层 × 512）；稠密权重约 7 GiB；PLE 词表 29.5 GB 读入 RAM。

| 配置 | 结果 |
|---|---|
| `FNX_EXPERT_VRAM_GIB=8` | 加载 165 s（权重放置 28 s），warm prefill 1100 tokens 69 s；GEN 8 tokens 完整跑通：**decode 3.5 tok/s**（2314.7 ms / 8 轮，289 ms/token）；槽位 4084 专家，decode 命中率约 51%（每 token 约 233 次未命中 ≈ 470 MB 拷贝） |
| `FNX_EXPERT_VRAM_GIB=12` | 加载成功，但 prefill 阶段分配 1300 MiB 暂存区 OOM（差约 1.1 GiB）→ 不可行 |
| `FNX_EXPERT_VRAM_GIB=10.5` + `FNX_PF_ROWS=4096 FNX_PF_PASS=4` | 加载 115.5 s（权重放置 39.6 s），warm prefill 1100 tokens 62 s，GEN 30 tokens 跑通（stop 提前结束）：**decode 5.6 tok/s**（5380.5 ms / 30 轮，179 ms/token）；槽位约 5400 专家（22%），结束时 VRAM 仅余 315 MiB |
| `FNX_EXPERT_VRAM_GIB=11` | 11G 时 4096×4 的 prefill 缓冲+暂存区也放不下（需 1107+2600 MiB，剩余约 3.1 GiB）→ 上限就是 10.5 GiB 左右 |

prefill 也极慢：5 token 的 prompt 花了 60 s，因为每个 chunk 要把整层未驻留专家
（约 38 GiB）从映射拷一遍，且页缓存放不下 47.5 GiB 专家表。

## 3. 为什么达不到 65 tok/s（天花板分析）

每生成一个 token 要经过 48 层 × TOPK 10 = 480 个专家，平均 1.98 MB/个：

- 路由 profile（`data/expert-routes.bin`）的静态覆盖率：4084 槽（8 GiB）61.9% → 6000 槽（11.6 GiB）74.5% → 7168 槽（13.9 GiB）80.2% → 8192 槽（15.8 GiB）84.2%。
- 22 GB VRAM 减去稠密权重（~7 GiB）、prefill 缓冲+暂存（~3.7 GiB）、KV/上下文余量后，专家槽位**上限约 10.5 GiB（~5400 专家，~70% 覆盖率）**。
- 以 70% 命中率、100% 命中拷贝全部隐藏、H2D 25 GB/s 计，每 token 至少 144 个专家 ≈ 285 MB ≈ 11 ms 纯拷贝，加上计算、逐层同步延迟和 eager launch 开销，理论极限约 30–40 tok/s；实测 179 ms/token（其中绝大部分是逐层同步 + 小段拷贝延迟，不是带宽）。即使把拷贝完全流水线化、异步重叠做到极限，也到不了 65 tok/s。

结论：**在 30 GiB RAM + 22 GB VRAM 的这张卡上，磁盘流式专家层路线无法达到 65 tok/s 目标。**
它能跑通、结果正确，但物理上限（专家表 47.5 GiB 放不进 VRAM，每 token 需要 ~1 GB 专家流量）决定了它只能到个位数 tok/s 量级。

## 4. 后续选项

1. **加内存（≥96 GiB）**：走原版 basalt 的 pinned host 专家层，不需要磁盘流式，单卡有望接近原引擎的速度（这是唯一可能超过 65 tok/s 的软件路线）。
2. **停止单卡 basalt 项目**：保持 strata 现役部署（65 tok/s）不变，把本仓库作为技术验证归档。
3. 若一定要在现有硬件上抠速度：只能回到 strata 侧做推理优化，而不是移植 basalt。

## 5. 复现

```bash
# txd 上
cd ~/basalt-turing
cmake -S . -B build-1card -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp -DBASALT_TP2=ON
cmake --build build-1card --target basalt-1card -j6
FNX_EXPERT_DISK=1 FNX_EAGER=1 FNX_EXPERT_VRAM_GIB=10.5 \
FNX_PF_ROWS=4096 FNX_PF_PASS=4 FNX_PF_TIMING=1 \
  ./bin/basalt-1card --serve --native <GGUF-00001-of-00004> --draft none --max-context 4096
# stdin: GEN 32 1,2,3,4,5
```
