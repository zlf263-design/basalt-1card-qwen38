# 阶段 0 侦察纪要

日期：2027-01-01 ｜ 机器：txd（8 核 / 30 GiB RAM + 8G swap / 2080 Ti 22G=22528MiB）

## 0.1 专家冷数据读取路径 —— ❌ 判 NO-GO（本机）

**结论：没有运行时磁盘层。全部专家的 pinned host 副本必须在加载时一次性分配。**

- `model.cpp` `Up::expert_buf()`：`cudaHostAlloc(&hp, bytes, cudaHostAllocMapped)`，对 `NL*NEXP` **全部专家**分配 page-locked host 内存（sliced per card）
- `expert_residency.hpp`：`resident` 掩码 = **1 表示进 VRAM 槽**（`expert_cache()` 里 `owner` 池），规划器把最冷的专家清零（放 RAM 侧），直到 `moved >= FNX_EXPERT_RAM_GIB`（默认 3 GiB）；VRAM 不够时 `ram_extra` 机制继续往 RAM 塞
- 非槽专家的 `ep_gu/ep_dn` 指针指向 host 副本（GPU 走 PCIe 直接读），**没有磁盘回退**
- `Stager`（gguf.cpp）只在加载期用（`pread` 在 gguf.cpp:564），运行期无 stag 调用
- 全仓库 FNX 环境变量列表里没有任何 disk/ssd/stream 旋钮

**精确内存账（用 GGUF 头解析实测本机文件）**

| 分片 | 文件 | 专家 (`_exps`) | 其他 |
|---|---|---|---|
| 00001-of-4 | 10.9MB | 0 | 0（纯元数据）|
| 00002-of-4 | 49.9GB | 45.4GB | 4.5GB |
| 00003-of-4 | 4.9GB | 4.9GB | 0 |
| 00004-of-4 | 28.8GB | 0 | 28.8GB（`per_layer_token_embd.weight`，IQ4_NL）|
| **合计** | **83.6GB** | **50.29GB** | **33.32GB** |

- **专家 50.29GB = 必须的 pinned host 副本量**（loading 时）
- VRAM 槽最多能吃掉 ~14-18GB（22528MiB 减去 dense/attn ~5GB、KV/arena）→ **host 侧仍需 ≥ 32-38GB**
- 机器总 RAM 30GiB（已用 22Gi，含 strata 服务）→ **装不下，加载期即 `cudaHostAlloc` 失败或 OOM**
- `per_layer_token_embd` 28.8GB 走 mmap 文件映射 + 页缓存（`memlock.hpp`："the tables are file mappings"）——**不占 pinned**，不是阻塞项
- 附带好消息：GGUF 用到的全部 ggml 类型（Q6_K/Q8_0/F32/BF16/IQ4_NL/IQ2_S/Q2_0(42)/IQ3_XXS/IQ4_XS）都在 basalt `gguf.hpp` 类型表里，格式兼容

**判定：as-is 在 30GB RAM 的 txd 上不可行。三条路：①加内存到 ≥64GB；②改造 host 层为磁盘流式（把 ExpertCache 非槽专家读取改成按需 pread/mmap → VRAM 槽，参考 strata mmap-experts，大改，多天）；③放弃。**

## 0.2 store.hpp 数组与 locations（n=1）

- `store.cpp:145`：`c.loc < 0 || c.loc >= 2 * NCARD` → locations = device 0 + host 1（n=1 时恰好 2 个），`store.hpp` 的 `next_[8]/end_[8]/base_[8]` 数组按 location 索引，n=1 只用 0/1，**无越界**
- 观察：数组按 8 定长，`NCARD_MAX=8` 时 2×8=16>8，n≥5 可能越界——与我们 n=1 无关，仅记录

## 0.3 P2P/peer 路径单卡退化点（进行中）

- `model.cpp:112 check_cards()`：循环 `for dev < NCARD` 只查卡 0；做 `require_card_arch(dev, ..., FNX_ARCH)` 校验（FNX_ARCH=75）；`FNX_HOSTRING=1` 时跳过 IOMMU/BAR1 检查（"no card writes into another"），`FNX_SKIP_BAR1_CHECK=1` 跳 BAR1
- 待查：`peer_probe.hpp`, `pf_ring_plan.hpp`, `pf_pick.hpp`, `pf_common.cuh` 的 NCARD 假设（下阶段做）

## 0.4 `--native` 多分片 GGUF 支持

- ✅ 支持：`gguf.cpp` 的 Stager 有 `g_.shard_path(s.shard)` / `g_.shard_size(s.shard)`，按 span 从多个 shard 读
- GGUF 类型全兼容（见 0.1 表）

## 0.5 `--serve` 协议

- 待细查（sfnx.cpp 头注释：`--serve --native ... --mtp ... --draft-vocab ...`，`--batch SLOTS` 多槽，输出 `BT <slot> <id> ... BDONE` 流式协议）

## 关键锚点速查

- 编译定义：`src/models/qwen4exp/qwen4exp.cmake:214`：`FNX_NCARD=2 FNX_ARCH=75 FNX_27B=0 FNX_Q4LITE=1 FNX_HOSTRING=0 FNX_PF_JOB=64 FNX_DF2=1 FNX_DIR=...`，`CUDA_ARCHITECTURES "75-real"`
- 主程序：`tools/sfnx.cpp`（1427 行）；`--spec K` 是窗口长，关 drafter 用 `--draft none` 或 `FNX_SPECULATE=0`
- 几何：`model.hpp` 默认分支 = Flash-Next（N=2560,NL=48,NEXP=512,TOPK=10,FF=640）
- 单卡化改动点：`card_split.hpp:13` `ncard_ok n>=2`→`>=1`；`split_check::all_sound()` 循环 n=2 起，需加 `sound(1)`
- 环境变量（节选）：FNX_EXPERT_RAM_GIB / FNX_ARENA / FNX_HOSTRING / FNX_SKIP_BAR1_CHECK / FNX_SPECULATE / FNX_DRAFT / FNX_KV_PAGES / FNX_KV_RESERVE_MIB / FNX_ARENA_RESERVE_MIB …
