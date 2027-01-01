# FNX Q2_0 解码提速项目 · 交接说明（HANDOFF）

最后更新：2027-01-01 22:30 GMT+8

## 1. 项目放在哪台设备

| 角色 | 位置 | 说明 |
|---|---|---|
| 开发工作区 | 本机 Windows：`C:\Users\Administrator\WorkBuddy\2026-12-31-22-59-11\` | 里面有 `srcwork/src/`（源码工作副本）、`tx.py`/`push.py`/`pull.py`（ssh/sftp 小工具）、`run2.sh`（远端运行脚本模板）、`research_decode_speed.md`（前沿调研笔记）、本文件 |
| 远端 GPU 服务器 | Linux `user@<GPU-HOST>`（局域网备用地址 `<GPU-HOST-LAN>`），SSH 密码见 `tx.py`/`push.py` 顶部 `PWD` | 单卡 RTX 2080 Ti 22G（sm_75，68 SM），31 GB 内存，CUDA 12.x |
| 远端代码 | `/home/user/basalt-turing/src/models/qwen4exp/tp2/src/` | `srcwork/src/` 里的改动通过 `push.py` 同步到这里 |
| 远端构建目录 | `/home/user/basalt-turing/build-1card/` | `make -C build-1card -j8 basalt-1card`，产物 `/home/user/basalt-turing/bin/basalt-1card` |
| 远端模型 | `/home/user/models-native/qwen3.8-gsq-q20/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-0000{1,2}-of-00002.gguf` | 共 66.4 GB：分片1 = 37.6 GB（202 个 Q2_0 张量 34 GB，主要是 24576 个路由专家；另有 bf16/q3_K/q5_K 等稠密张量 761 个在加载期转换）；分片2 = 28.8 GB（`per_layer_token_embd.weight`，IQ4_NL，PLE 表，mmap 按需读） |
| 远端辅助脚本 | `~/run2.sh`（支持 `HOST=` `VRAM=` `N=` `VERB=1` `KEEP=1` `PFROWS=` 环境变量）、`~/run_q20.sh`（旧版）、`~/vt.py`（GGUF 词表编解码：`python3 ~/vt.py ids <词>` / `dec <ids..>`）、`~/inp.txt`（测试 prompt） | |

## 2. 任务目标

让 basalt-turing（tp2 拆分引擎）支持并高速运行 Qwen3.8-Flash-Next 的 **GSQ-RCO Q2_0 GGUF**（ggml type 42，64 值/18 字节：f16 `d` + 16 字节 2-bit 码，值 = `(code-1)*d`），打通加载、prefill、decode；唯一 KPI：**通过技术手段把解码速度提上去**。

## 3. 已完成（本轮 & 之前）

### 3.1 功能打通（已验收）
- `qdot.cuh`：`qtraits<T_Q2_0>`、`vec_dot_q2_0_q8_1` 点积内核。
- `moe_mma_iq.cuh`：`MmTile<T_Q2_0>`（prefill 路径），修了两个 bug：① `d` 的读取地址应为块首 `b0`（原来 `u=1` 读到错位）；② `bias` 必须为 `0x6401`（`mm_bytes_h2` 给出 `1024+byte`，减 1025 才得 `code-1`；原来是 `0x3C00` 导致权重放大 ~1000 倍 → NaN 级联 → 越界写崩溃）。
- `moe.cuh`/`engine.cu`/`prefill.cu`：Q2_0 走通 decode 的 `k_moe_gu`/`k_moe_down` 与 prefill 的 `moe_gate_up_mma`/`moe_down_mma`；临时诊断代码已清干净。
- `tensor_convert.hpp`/`gguf.cpp`：加载期把稠密张量反量化→重编码为 Q8_0/F32（761 个），Q2_0 路由专家保持原生。
- 验收：生成语义正确、无 NaN、EXIT=0。

### 3.2 本轮新增：释放加载期转换张量的主机内存（关键解锁）
- `gguf.hpp`/`gguf.cpp` 新增 `Gguf::release_converted(keep)`：GPU 布置完稠密权重后，把 `owned_` 中 5.45 GB 转换张量里运行期不再读的 **3.82 GiB** 还给系统（只留 `token_embd.weight`、`output.weight` 共 1.26 GiB，且把保留的张量拷贝到独立缓冲再释放，已修掉第一版"保留指针但释放了 deque 缓冲"的悬空指针崩溃）。
- `model.cpp`：在 `host tier` pinned 分配**之前**调用 `release_converted({"token_embd.weight","output.weight"})`（可用 `FNX_KEEP_CONVERTED=1` 关掉对比）。
- 效果：为 pinned 主机专家层腾出 ~4 GB，允许把 `FNX_EXPERT_HOST_GIB` 提到 20 GiB（覆盖 15534/24576 专家）而不触发 OOM/swap 崩。

### 3.3 速度实测（单卡，`--draft none`，`--max-context 4096`，prompt 8 tokens）
| 配置 | 速度 | 备注 |
|---|---|---|
| 改动前基线（`VN RAM_H=14`，verbose 统计） | ~14.5–19 tok/s（~69 ms/token） | `disk_experts_fill` copy 3069 ms + sync 888 ms / 70 token，占 ~65%；其中 2663/5008 次是非 host-tier 的"disk"路径（mmap 页缓存/磁盘，1.4 MB 走了 ~1.15 ms/次） |
| 修复后 `FNX_EXPERT_HOST_GIB=20`（旧版未释放内存、KEEP=1） | **64.0 tok/s（15.63 ms/token，16 token/250 ms）** | 仅覆盖住热专家：15534 host + 7301 VRAM = 22835/24576；剩余 1741 专家靠页缓存 |
| 修复后 `HOST=20`（已释放 3.82 GiB，含 verbose 统计） | 14.2 tok/s（70.3 ms/token，64 token） | 见下方：2582 次“disk”路径拷贝仍是元凶（copy 3822 ms + sync 1443 ms），说明这 1741 个未 pinned 的冷专家不在页缓存里、每次都在读盘（~1 GB/s）。下一步：**HOST=22.2 把 17275 个非显存槽专家全部 pin 进主机内存**（释放后内存刚好够：pinned 23.8 GB + keep 1.35 GB + ~1 GB ≈ 26 GB < 31.4 GB），预期 disk 拷贝归零 |
| 旧版 `HOST=20 KEEP=1` 短跑（16 token） | 64.0 tok/s（15.63 ms/token） | 只是短窗口/热专家，不代表持续速度，注意用 ≥64 token 评估 |

关键洞察：decode 480 次专家激活/token 中 ~85% 命中 VRAM 槽；剩下 ~71.5 次/token 需要从主机搬，其中 ~38 次来自非 pinned 的 mmap 页（慢路径）——这 3% 的激活吃掉 ~44 ms/token。把非 VRAM 专家全部纳入 pinned host tier（或页缓存常驻）后，copy 变成纯 DMA，速度跃升 4 倍。

## 4. 如何编译 / 运行（远端）

```bash
# 编译（增量；改 gguf.hpp/moe.cuh 等公共头会重编 kernels ≈ 2–4 分钟，其余约 20–40 秒）
cd /home/user/basalt-turing && make -C build-1card -j8 basalt-1card

# 运行（3 个 GEN 请求，N 个新 token/请求；HOST/VRAM 以 GiB 计；VERB=1 打开逐层 disk 统计）
HOST=20 VRAM=9.4 N=128 bash ~/run2.sh > ~/run2.log 2>&1
```

从本机操作时用 `python tx.py "<命令>"`（SSH 执行）和 `python push.py <本地文件> <远端路径>`。
测试前记得 `pkill -9 -f '[b]in/basalt-1card'` 并确认 `nvidia-smi` 显存空闲（残留进程会占 ~20 GB 显存导致 `cudaMalloc out of memory`；SSH 偶发超时重发可能重复启动，脚本用 `flock` 保护）。

## 5. 下一步（按 `research_decode_speed.md` 的 P0→P1→P2）

1. **P0 提速继续**：
   - 用 `VRAM=` 试探把显存槽从 9.4 GiB 提高到 11–13 GiB（weights 后空 7 GB，引擎自动缩 `FNX_PF_ROWS`），把更多专家直接放进显存（免 PCIe 搬运）；注意别把 pf 缓冲压没。
   - `HOST=` 试探 20 → 22（已释放 3.82 GB 后空闲 ~5 GB，可能触发 swap 需实测）。
   - 用 `nsys`/事件分解剩余 15.6 ms/token（GPU 计算 vs 每层 `cudaStreamSynchronize` vs H2D DMA），针对最大项：
     - 逐层 `disk_experts_fill` 的 D2H 读回+synchronize 串行化；可改为异步/批量、或 host-tier 直接 DMA 重叠；
     - 预取/重叠：`k_moe_*` 消费专家前用单层前瞻（router 预测，`probe_*` 骨架已存在）把下一层专家 H2D 与当前层 GPU 计算重叠；
   - PLE 表 28.8 GB 每 token 读 ~24 个散行（mmap 缺页，可能几 ms/token）→ 行缓存/预取。
2. **P1**：Q2_0 GEMV 优化（两行共享激活、去 LUT/byte_perm 重排）、`gu_sd_launch`/G=32 限制、MmTile 优化、ring_sum 融合。
3. **P2**：缓存替换策略（CLOCK→LRU/学习器）、多流并行（共享专家/路由专家）、专家槽双缓冲等。

关键文件（本地 `srcwork/src/` ↔ 远端 `basalt-turing/src/models/qwen4exp/tp2/src/`）：`qdot.cuh`、`moe_mma_iq.cuh`、`moe_mma.cuh`、`moe.cuh`、`engine.cu`、`engine_common.cu`、`prefill.cu`、`model.cpp/.hpp`、`gguf.cpp/.hpp`、`tensor_convert.hpp`。

## 6. 怎么交给手机上的 dsh

手机 dsh 不需要"接管"这台 Windows，只要拿到：
1. **交接文档**（本文件）+ 工作区里的 `tx.py`/`push.py`/`pull.py`/`run2.sh`/`research_decode_speed.md`/`srcwork/src/`（可通过微信/网盘/git 发到手机）。
2. **能连到远端的通道**（三选一）：
   - **SSH（推荐，最直接）**：手机装 Termux/SSH 客户端，或让 dsh 能执行 `ssh user@<GPU-HOST>`（需和服务器同一局域网，或先连 VPN/内网穿透到 <VPN-SUBNET>）；密码见 `tx.py` 第 7 行（建议之后给手机配个 SSH 公钥，并把脚本里的密码换成 key）。手机 dsh 直接按第 4 节命令编译/运行/看日志即可，工作流和本机完全等价。
   - **向日葵远程控制**（本环境已连接 awesun 连接器）：手机用向日葵 App 远控服务器桌面或 Windows 桌面，在那个环境里让 dsh 操作终端。
   - **Git/网盘中转**：把 `srcwork/src` 推到私有仓库（或网盘），远端 `git pull` 后编译；结果日志回传。适合手机无法直连内网时。
3. **云端交互**：也可以把本 `HANDOFF.md` 原文粘给手机 dsh 当上下文，它照着就能续做——里面已含全部路径、环境变量、构建命令、已知坑（残留进程占显存、`flush/flock`、tensor 转换内存释放等）和指标基线。

（安全提醒：`tx.py`/`push.py` 含明文密码，转发前可改成密钥认证或暂时改密。）
## 7. 本轮进展（2027-01-01，手机 Ubuntu proot 接手完成）

- 已按第 5 节复现长基线：`HOST=20 VRAM=9.4 N=128`，3 个请求各生成 70 token，decode 原始为 14.5 / 37.2 / 56.2 tok/s。
- 已实测 HOST=22、22.2；host tier 从约 20 GiB 增到 22.2 GiB 没有提速，第三请求分别 55.1 / 54.6 tok/s。
- 已实测 VRAM=11、11.5、12。`VRAM=11` 第三请求 63.5 tok/s；`VRAM=11.5` 第三请求 63.6 tok/s，为本轮最佳；`VRAM=12` 在 warm verify 的 `moe_down` 阶段 OOM，不能采用。
- 最佳配置：`HOST=22.2 VRAM=11.5 N=128 bash ~/run2.sh`；原始三次 decode 为 12.9 / 57.1 / 63.6 tok/s，每次 70 token；第三次 prefill 5472 ms（8 token，约 1.46 tok/s）。
- 已确认 GPU 测试进程全部释放，最终 `nvidia-smi` 为 18 MiB / 22528 MiB。
- 当前远端工作树源码差异已导出到 `/home/user/fnx-decode-best-20270101.patch`，本机副本为 `/root/workspace/fnx-decode/best.patch`；详细报告在 `/root/workspace/fnx-decode/REPORT.md`。
- 本轮没有新增源码改动，下一阶段应优先做 `disk_experts_fill()` 的异步/批量/双缓冲，再单变量尝试 Q2_0 GEMV 的两行共享激活与 LUT 化。
