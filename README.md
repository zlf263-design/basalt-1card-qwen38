# basalt-1card-qwen38

**目标**：把 [hicaonmb/basalt-turing](https://github.com/hicaonmb/basalt-turing)（原本为双卡 TP2 写的 Turing sm_75 引擎）改造成**单卡版**，在单张 RTX 2080 Ti 22G（sm_75，30 GiB RAM）上跑 **Qwen3.8-Flash-Next**，把解码速度做到并超过 65 tok/s 的现役部署基线。

## 状态

| 阶段 | 内容 | 状态 |
|---|---|---|
| 规划 | 勘察源码 + 评审修订 | ✅ 完成 → [`docs/plan.md`](docs/plan.md) |
| 阶段 0 | 侦察确认：判定 30GiB RAM 装不下 50.29GB pinned host → 见 `docs/stage0-notes.md` | ✅ 完成（NO-GO 内存墙）|
| 阶段 1 | 单卡化改造（NCARD=1） | ✅ 完成 → `docs/stage1-2-report.md` |
| 阶段 2 | 编译 + 冒烟 | ✅ 编译出 `bin/basalt-1card`；加载实测被 OOM 杀（内存墙复现）|
| 阶段 3 | 加载 + 无 drafter 实测 | ⚠️ 磁盘流式专家层跑通（3.5→5.6 tok/s），受带宽/容量上限约束达不到 65 tok/s → `docs/stage3-report.md` |
| 阶段 4a | 换 GSQ-RCO Q2_0 量化 + Q2_0 内核 + 转换内存释放 | ✅ 63.6 tok/s → [`docs/stage4-report-round1.md`](docs/stage4-report-round1.md) |
| 阶段 4b | VRAM/HOST 分层调优 + skipfill + 验收 | ✅ **67.2 tok/s（当前最佳）** → [`docs/stage4-report-round2.md`](docs/stage4-report-round2.md) |
| 阶段 4c | disk_experts_fill 异步化 / PLE 行缓存 / Q2_0 GEMV / MTP | ⏳ 下一步 |
| 阶段 5 | 正式 benchmark（同口径对比 strata） | ⏳ |

## 当前最佳成绩

| 配置 | decode（稳态） | prefill |
|---|---|---|
| 阶段 3B（UD-IQ3_XXS 磁盘流式） | 5.6 tok/s | ~0.1 tok/s |
| **阶段 4（GSQ-RCO Q2_0 + 分层调优）** | **67.2 tok/s（14.89 ms/token）** | 8 token / 2508 ms ≈ 3.2 tok/s（冷） |

最佳配置：`HOST=22.2 VRAM=11.5 N=128 bash bench/run2.sh`（详见 [stage4-report-round2.md](docs/stage4-report-round2.md)）。

## 关键发现（详见 docs/plan.md）

- **basalt-turing 的 TP2 引擎默认几何就是 Flash-Next**（N=2560, 48 层, 512 专家, TOPK=10），Qwen4-35B-A3B 只是 opt-in 分支 —— 无需模型移植，只做单卡化
- 引擎入口 `sfnx` 吃**原生 GGUF**（`--serve --native MODEL.gguf --mtp RT --draft-vocab ...`），与 strata 现役部署同源，本地 4 分片 UD-IQ3_XXS GGUF 可直接复用，不必下载 87.6GB 的 `.basalt` 包
- 关 drafter 用 `--draft none` / `FNX_SPECULATE=0`；`--spec K` 是草稿窗口长度
- 最大风险：专家 host 层是 pinned RAM 而非 mmap，77.9GB 权重对 30G RAM 是 go/no-go 判定点（阶段 0 确认）

## 目录

```
docs/plan.md      Basalt 单卡化改造规划书（v2，已审查修订）
docs/stage0-notes.md  阶段 0 侦察纪要
docs/stage3-report.md 阶段 3B 磁盘流式专家层报告（实测 + 天花板分析）
docs/stage4-report-round1.md  阶段 4 第一轮：Q2_0 路径打通 + 63.6 tok/s
docs/stage4-report-round2.md  阶段 4 第二轮：分层调优 + skipfill + 67.2 tok/s
docs/decode-speed-survey.md    解码提速前沿调研（T-MAC / Tideway / MoE-SpeQ 等）
docs/handoff-original.md       原始交接文档（完整上下文）
patches/            各阶段源码补丁
logs/               全部原始 benchmark 日志（可复核每个数字）
bench/q38_bench3.py    单路/双路 prefill+decode benchmark（防 cache 命中版）
bench/q38_bench4.py    含单路对照 + 多 seed 的全套 benchmark
bench/run2.sh          当前测试运行脚本（HOST/VRAM/N/VERB 可调）
```

## 基线参考（strata 0.2.48 + 引擎 0.1.97，同卡同模型）

| 场景 | 数值 |
|---|---|
| 单路 decode 300 tok 稳态 | 61–67.5 tok/s |
| 单路 99K 全新 prefill | 492 tok/s |
| 双路 decode 合计 | ~120–135 tok/s |
| 混合（99K prefill + decode） | 446 / 50.7 tok/s |

**本项目的成功线：decode ≥ 65 tok/s。**

## 说明

- 公开仓库：文档中的内网地址、SSH 用户、服务端点均已脱敏；bench 脚本的 API key 改为读环境变量 `STRATA_API_KEY`。
- 执行纪律（本项目内部流程）：改配置前备份；删除文件须报批；测试避开生产服务的 GPU。
