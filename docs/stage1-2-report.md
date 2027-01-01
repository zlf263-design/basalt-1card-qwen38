# 阶段 1-2 报告：单卡化改造 + 编译（2027-01-01）

## 结论

✅ **basalt-1card 编译成功**（`bin/basalt-1card`，31.6MB，`[100%] Built target basalt-1card`）
✅ 二进制可运行：参数解析正常（`--serve` / `--native` 校验 / `--draft none`）
⚠️ 首次加载实测：**推进到权重加载阶段后被系统 OOM 杀死**（见下）——与阶段 0 的内存瓶颈判定一致

## 改动清单（6 个文件，见 patches/basalt-1card-stage1.patch）

| 文件 | 改动 |
|---|---|
| `src/models/qwen4exp/tp2/src/card_split.hpp` | `ncard_ok(n)`: `n >= 2` → `n >= 1`；新增 `static_assert(split_check::sound(1))` |
| `src/models/qwen4exp/qwen4exp.cmake` | 新增 `basalt-1card` target：`FNX_NCARD=1 FNX_Q4LITE=0 FNX_ARCH=75 FNX_DF2=1 ...`，`CUDA_ARCHITECTURES "75-real"` |
| `src/models/qwen4exp/tp2/src/prefill.cu` | `k_hcb_prep`（hyper-connection read）支持 N=2560：`PASS` 改上界 + `i4 < N4` 边界保护（原写死 `N % (512*4)==0`，q4lite=2048 恰好 1 pass） |
| `src/models/qwen4exp/tp2/src/attn_prompt_i8.cuh` | `k_pf_attn_union_hmma` 的 `static_assert(AI_G == 8 ...)` 放宽为 `AI_G <= 16`（运行时仍由 `AI_G == 8` 守卫，Flash-Next 的 AI_G=12 走通用 `k_pf_attn_i8`） |
| `src/models/qwen4exp/tp2/src/model.cpp` | `check_cards()`：`NCARD > 1` 时才做 identity-IOMMU / BAR1 检查（单卡无跨卡 ring 写，本机 IOMMU 组是 DMA-FQ 会误拒） |
| `cmake/requirements.cmake` | CUDA 版本检查加 `BASALT_ALLOW_OLD_CUDA` 环境变量开关（本机只有 CUDA 12.4，repo 要求 13.0+） |

## 构建命令（txd 复现）

```bash
cd ~/basalt-turing
# 注意：CUDA 12.4 需 BASALT_ALLOW_OLD_CUDA=1；BASALT_PYTHON_ENV=OFF 跳过 uv 下载（会卡住）
BASALT_ALLOW_OLD_CUDA=1 cmake -S . -B build-1card -DCMAKE_BUILD_TYPE=Release \
  -DBASALT_MODELS=qwen4exp -DBASALT_TP2=ON -DBASALT_PYTHON_ENV=OFF
cmake --build build-1card --target basalt-1card -j8
```

## 加载实测（--draft none，本地 4 分片 UD-IQ3_XXS GGUF）

进展（输出摘录）：

```
gguf: 253 dense/small tensors converted to Q8_0/F32 at load (...)
Split engine: 18.6 of its 27.5 GiB of word tables are locked in RAM (...)
fnx: token_embd.weight and per_layer_token_embd.weight (29.5 GB) read in RAM in 16.6 s
fnx: 1503 of 24576 routed experts (3.0 GiB) in RAM, ranked by .../data/expert-routes.bin
[OOM killed]
```

内核日志：`Out of memory: Killed process ... (basalt-1card) total-vm:108114636kB, anon-rss:1247208kB, file-rss:19426596kB, shmem-rss:1209760kB`

**解读**：单卡路径全通（check_cards 过、GGUF 解析过、驻留规划器跑过、29.5GB embd/PLE 读入），死在专家权重加载的 pinned host 分配上——阶段 0 判定的 50.29GB pinned host 内存墙被实测确认。

## 下一步（等决策）

- 方案 A：txd 加内存到 ≥64GB → 内存墙解除，直接继续阶段 3
- 方案 B：改造 ExpertCache host 层为磁盘流式（大改）
- 现状：strata 生产已恢复（8080 监听，显存 21.2G）；basalt-1card 二进制留在 ~/basalt-turing/bin/basalt-1card
