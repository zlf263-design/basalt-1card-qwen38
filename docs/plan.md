# Basalt-Turing 单卡化改造规划书（v2 · 已审查修订）
## 目标：编译一个支持 RTX 2080 Ti 22G **单卡**的 basalt/sfnx 解码器，跑 Qwen3.8-Flash-Next

> v2 修订说明：v1 经源码复核后有 5 处修正（入口/输入格式/关 drafter 方式/检查函数行为/断言覆盖）+ 2 处补充（编译定义全量、batch 并发）。修正点以【修订】标出。

---

## 1. 关键结论

1. **TP2 引擎的默认几何就是 Flash-Next**。`model.hpp` 顶部注释即 "fnx: Flash-Next (qwen4exp) split across the cards"；默认 `#else` 分支 = Flash-Next：`N=2560, HC=4, NL=48, NEXP=512, TOPK=10, FF=640, FF_SH=640, NKH=16, NVH=48, HS=128, NQH=24, NKVH=2, HD=256, NROT=64, LR=320`。Qwen4-35B-A3B（q4lite）是 opt-in 分支。
2. **引擎的输入是原生 GGUF，不是 .basalt 包**【修订】。入口 `src/models/qwen4exp/tp2/tools/sfnx.cpp`（1427 行，`basalt-tp2` 的主程序）：
   ```
   sfnx --serve --native MODEL.gguf --mtp RT_DIR --draft-vocab VOCAB.bin
        [--max-context N] [--spec K] [--lookup K]
        [--conversation-cache-mib M] [--batch SLOTS] [--draft mtp|dflash2|none]
   ```
   它吃的 `--native MODEL.gguf` + `--mtp RT_DIR` + `--draft-vocab` 与 strata 现役部署的参数体系同源（这个 target 本就是 strata sFNX split engine 的移植）。**本机 `~/models-native/qwen3.8-ud-iq3xxs/` 已有同款 UD-IQ3_XXS GGUF 4 分片（77.9GB）与 MTP 目录，可直接复用**——不用下 87.6GB 的 .basalt 包。注意阶段 0 要验证 `--native` 对**多分片** GGUF 的支持（若只收单文件，再考虑下载 `jesdga/Qwen3.8-Flash-Next-Basalt` 的 `Qwen3.8-FN-UD-IQ3_XXS.basalt`=87.6GB，另注意该仓库还有 UD-IQ1_S 70.4GB / UD-IQ2_XS 79.9GB 可选）。
3. 切分数学参数化：`card_split.hpp:13` `ncard_ok(n)` 在 n=1 时自然成立（24%1==0, 48%1==0, 20≥1）。
4. 专家分层缓存已有：`expert_residency.hpp`（冷/热专家驻留规划）、`store.cpp`（holder/worker 内存架构）、`gguf.cpp:564` 有 `pread` 按需读文件的迹象。
5. 模型注册表已含 Flash-Next：`registry_table.cpp:20` → `{"Qwen3.8-Flash-Next", "qwen4exp", "qwen4exp", 48, 2560, 512}`。

## 2. 显存与内存账

- GGUF 分片 UD-IQ3_XXS = 77.9GB；basalt 包 UD-IQ3_XXS = 87.6GB【修订：原写 78GB 是把 GGUF 数字安到 basalt 包上了】。
- 单卡 22G VRAM + 30G RAM：不可能全量驻留，必须靠"热专家驻 VRAM + 冷专家 host/盘"。**核心风险仍是 host 层**：`store.hpp` 的 host 是 page-locked pinned memory（CUDA VMM，非 mmap 文件）；若 loader 要求全量专家先驻 host RAM，30G 装不下 77.9GB，需要 mmap/pread 流式兜底。
- 单卡 FF slice：`FF_CARD_MAX = 640`（`model.hpp:78` 公式），双卡版每卡 320，per-card buffer 翻倍——阶段 3 实测显存峰值。

---

## 3. 阶段 0：侦察确认（半天，只读）

| # | 待确认 | 位置 |
|---|---|---|
| 0.1 | **专家冷数据的读取路径**：loader 一次性 pread 进 host pinned，还是运行期按需从文件读？ | `gguf.cpp`（564 行 pread 的调用方）、`Up::expert_cache`、`tools/fnx_hold.cpp` |
| 0.2 | `store.hpp` 的 `next_[8]/end_[8]/base_[8]` 与 locations（`store.cpp:145`：`loc >= 2*NCARD`）在 n=1 下的行为 | `store.cpp` 全文 |
| 0.3 | P2P/peer 路径单卡退化点：`peer_probe.hpp`、`pf_ring_plan.hpp`、`pf_pick.hpp`、`pf_common.cuh`、`model.cpp:112 check_cards()` | 逐读，列全部隐含假设 |
| 0.4 | **`--native` 是否支持多分片 GGUF**（决定复用本地 shards 还是另下包）；`--mtp` 目录/mtp rt 的格式是否与 strata 现役产物兼容 | `gguf.cpp` 加载部分、`session.cpp`；对比 `~/.local/share/strata/install/strata-unsloth-ud-iq3_xxs.json` 里 mtp 路径 |
| 0.5 | sfnx.cpp 的 `--serve` 协议（raw socket? HTTP? 怎样对接客户端）——决定阶段 3 用什么脚本打请求 | `sfnx.cpp` 头注释与 serve 循环 |

**产出**：`~/basalt-turing/notes-stage0.md`，特别写清 0.1 结论——它决定阶段 1 是否追加"host mmap 兜底"子任务。

---

## 4. 阶段 1：单卡化改造（1 天）

原则：最小 diff；新增独立 target `basalt-1card`，**原 `basalt-tp2` target 不动**（回退零成本）。

### 4.1 编译定义（`src/models/qwen4exp/qwen4exp.cmake:214`）【修订：补全量】

原：`target_compile_definitions(basalt-tp2 PRIVATE FNX_NCARD=2 FNX_ARCH=75 FNX_27B=0 FNX_Q4LITE=1 FNX_HOSTRING=0 FNX_PF_JOB=64 FNX_DF2=1 FNX_DIR="${_tp2}")`
新 `basalt-1card`：`FNX_NCARD=1 FNX_ARCH=75 FNX_27B=0 FNX_Q4LITE=0 ...`

- **`FNX_Q4LITE` 必须 0**（原 target 是 1 = Qwen4-35B 几何；改 Flash-Next 几何）
- 目标属性 `CUDA_ARCHITECTURES "75-real"`（原 target 即如此）
- `FNX_HOSTRING=1` 值得试：`check_cards()`（model.cpp:112 起）里 `FNX_HOSTRING=1` 会跳过 identity-IOMMU 和 BAR1 检查（"no card writes into another"）；单卡本来就无跨卡写，语义自洽。若改装卡 BAR1 检查不过，可设 `FNX_SKIP_BAR1_CHECK=1` 或 `FNX_HOSTRING=1` 绕过。
- 源文件清单（`_tp2_engine`，行 184-189）：gguf/model/store/moe_mma/engine/engine_common/prefill/df2_bridge/session/batch + `tools/sfnx.cpp`（主程序），kernel 按 FNX_KPART 0..8 分片编译。
- `FNX_DF2=1` 是 DFlash2 drafter 开关；跑纯 MTP 可保持 1 再 `--draft mtp`。

### 4.2 卡数断言（`card_split.hpp`）

- 第 13 行：`n >= 2` → `n >= 1`
- 第 87 行那条断言（`ncard_ok(2/3/4/6/8) && !ncard_ok(5/7/9)`）**不动也过**（n≥2 的判定结果不变：48 不被 5/7/9 整除）
- `split_check::all_sound()`（第 77-82 行）循环从 `n=2` 起 —— **【补充】n=1 不在覆盖范围，加一条 `static_assert(split_check::sound(1))`** 验证单卡 split 自洽（vhead_card(1,v)=0 全部、khead_first(1,0)=0、khead_count(1,0)=16、ff 0..640）
- 第 94 行 `static_assert(all_sound())` 保持

### 4.3 model 层（`model.hpp` / `model.cpp`）

- `model.hpp:74` `static_assert(ncard_ok(NCARD))` 放宽后自动过
- `model.hpp:78` `FF_CARD_MAX` n=1 得 640、`SH_MAXF=max(FF_CARD_MAX,256)=640`——确认各 buffer 静态尺寸不爆
- `check_cards()` 的循环 `for dev < NCARD`：n=1 只查卡 0，做 `FNX_ARCH=75` 校验；另有 IOMMU/BAR1 检查（见 4.1 的绕过项）——**它不做 peer 连接检查**（至少此段代码没有），但 peer_probe 可能有——0.3 确认

### 4.4 P2P/ring 路径退化

`peer_probe.hpp`、`pf_ring_plan.hpp`、`pf_pick.hpp`、`pf_common.cuh`：`NCARD==1` 时编译期短路（constexpr 分支优先）；每层"两次跨卡 reduce"（model.hpp 顶部注释）退化为本地 sum。

### 4.5 store/内存层

- locations = 2×NCARD 的语义下 n=1 → device loc 0 + host loc 1，按 0.2 结论改/不动
- 若 0.1 结论是"专家需全量驻 host pinned"：追加子任务——host 层改 mmap(pack 文件) 或运行期 pread 流式（参考 strata mmap-experts；**这是本项目最大的一块新增工作，可能 +1 天**）

### 4.6 launcher / CLI【修订】

直接用 sfnx 现成 CLI，不用新写：`--serve --native <gguf> --mtp <rt_dir> --draft-vocab <vocab>`。
**关 drafter 的正确方式**：
- 首选 `--draft none`（`sfnx.cpp:120`：`--draft` 只接受 `mtp|dflash2|none`）
- 或环境变量 `FNX_SPECULATE=0`（`session.cpp:144`："0: one row a window, no drafts (the reference a speculative run must equal; tests)"）
- 【勘误】`--spec K` 是**草稿窗口长**（K），不是关开关；v1 里写的"`--spec 0`"是错的
- 另注意 `sfnx.cpp:128`：serve 路径下 `--native` 和 `--mtp` 两参数都要求非空——即使 `--draft none` 也可能要占位传值，实测时留意
- 其他能力：`--batch SLOTS`（多槽并发，阶段 5 可复测双路）、`--max-context`、`--conversation-cache-mib`、`--grammar on/off`、`--vision`、`--lookup K`

**阶段 1 验收**：`basalt-1card` 编译通过、static_assert 全过、`--help`/参数解析可用、能完成单卡设备探测（check_cards 过）。

---

## 5. 阶段 2：编译与冒烟（半天）

```bash
cd ~/basalt-turing
cmake -B build-1card -DBASALT_TP2=ON -DCMAKE_CUDA_ARCHITECTURES=75   # 具体开关以 0.4 勘察为准
cmake --build build-1card -j$(nproc)
./build-1card/bin/basalt-1card ... 或 basalt_1card 产物名以 cmake 为准（原 target 经 basalt_ship_to_bin 发布）
# 先跑 selftest（src/selftest.cu 已有自带测试）再上模型
```

---

## 6. 阶段 3：模型加载与无 drafter 实测（1 天）

1. **复用本机 GGUF**：`~/models-native/qwen3.8-ud-iq3xxs/`（4 分片 77.9GB，sha256 已校验过）+ 现有 mtp/rt 产物 + draft vocab；若 0.4 发现 `--native` 不收分片，再下载 `jesdga/Qwen3.8-Flash-Next-Basalt` 的 `Qwen3.8-FN-UD-IQ3_XXS.basalt`（87.6GB，ModelScope 有镜像优先直连，HF 备选走代理）
2. 启动：`sfnx --serve --native <gguf> --mtp <rt> --draft-vocab <vocab> --draft none`（FNX_SPECULATE=0 双保险）
3. 观察显存峰值（`nvidia-smi -l 1`，留意 FF 640 的 expert buffer 与热专家池）+ 30G RAM 水位（free -g）
4. 请求协议按 0.5 结论写冒烟脚本（先 1 个请求 300 token，验证中文输出连贯、比对 strata 同 prompt 输出）

**验收**：连续生成 300 token 无崩、无 OOM/NaN；记录显存/内存/盘 IO 峰值。

---

## 7. 阶段 4：drafter 接入与调优（1-2 天）

1. 开 `--draft mtp --spec K`（从 K=2~3 起步），读 session.hpp 的 `drafts_accepted/offered` 统计看接受率
2. 调优：热专家池、`--lookup K`、`--batch`、`--conversation-cache-mib`——双卡上的老调参单卡要重找
3. tile 适配问题（hidden 2560 vs q4lite 2048）在 `qsa.cuh`/`dense.cuh`/`moe_*.cuh` 内 localized 修

---

## 8. 阶段 5：正式 benchmark（同口径对比 strata 基线）

基线（strata 0.2.48+0.1.97 同卡同模型同量化，2027-01-01 实测）：

| 场景 | strata 基线 |
|---|---|
| 单路 decode 300 tok 稳态 | 61-67.5 tok/s |
| 单路 99K 全新 prefill | 492 tok/s |
| 双路 decode 合计 | ~120-135 tok/s |
| 混合（99K prefill + decode） | 446 / 50.7 tok/s |

口径沿用 `~/q38_bench3.py` 思路：全新随机前缀文本防 conversation-cache 命中；单路 decode 3×300 取稳态两轮；99K 全新 prefill ×2；条件允许时用 `--batch 2` 复测双路并发。**成功线：decode ≥ 65 tok/s**；低于则如实记录瓶颈分析（专家 IO / 算力 / 接受率），不魔改内核凑数。

---

## 9. 环境与纪律（执行者必读）

- 目标机 txd（内网主机，地址略）为单张 RTX 2080 Ti 22G；SSH 助手为 paramiko 封装（多主机重试）——**重试会把同一命令跑两遍：启动类命令必须自带防重（flock 或 `ps|grep [x]`）**。
- 访问 GitHub/HF 需内网代理（地址略）；ModelScope 直连。
- GPU 仅 1 张 2080 Ti 22G（sm_75），CUDA 13，驱动 580。
- **纪律（强制）**：① 删除任何文件先列清单报批；② 改配置先备份 `.bak-日期`；③ strata 是现役生产（8080），**跑 basalt 前先与老朱确认 strata 停不停**，编译不抢卡；④ 每阶段写一行纪要，失败如实记。
- 磁盘：包 78-88GB 级，先 `df -h`。

## 10. 风险清单（按杀伤力）

| 风险 | 影响 | 缓解 |
|---|---|---|
| 专家全量驻 host pinned 装不下（30G RAM < 77.9G） | **go/no-go** | 阶段 0.1 先确认；需时做 mmap/pread 流式兜底（+1 天） |
| `--native` 不收多分片 GGUF | 必须另下 87.6GB basalt 包 | 阶段 0.4 先验；备选包 IQ1_S 70.4G/IQ2_XS 79.9G |
| hidden 2560 的 tile 假设（q4lite 是 2048） | static_assert 或算错 | 各 `*.cuh` constexpr 尺寸逐一核对 |
| FF 640 per-card buffer 翻倍 | VRAM 峰值超 22G | 阶段 3 实测，必要时减热专家池 |
| 单卡 MAXT=16 窗口算力吃紧 | decode 不升反降 | 先 `--draft none` 建纯解码基线，再逐档加 |
| 改装卡 BAR1/IOMMU 检查不过 | 起不来 | `FNX_SKIP_BAR1_CHECK=1` 或 `FNX_HOSTRING=1` |
| 性能不及 strata | 项目价值打折 | 如实报告；strata 仍是生产默认 |
