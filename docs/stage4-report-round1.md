# FNX Q2_0 解码提速本轮报告

日期：2027-01-01（远端 txd，RTX 2080 Ti 22,528 MiB）

## 结论

本轮最佳可复现实测配置：

```bash
HOST=22.2 VRAM=11.5 N=128 bash ~/run2.sh > ~/fnx-best.log 2>&1
```

同一进程内 3 个串行请求、每个持续生成 70 token 的原始结果：

```text
prompt 8 tokens = 0 reused + 8 read in 4598 ms, 70 generated in 5422 ms = 12.9 tok/s
prompt 8 tokens = 0 reused + 8 read in 10615 ms, 70 generated in 1227 ms = 57.1 tok/s
prompt 8 tokens = 0 reused + 8 read in 5472 ms, 70 generated in 1101 ms = 63.6 tok/s (15.72 ms/token)
```

最终 GPU 释放后为 18 MiB / 22,528 MiB，无 basalt-1card 残留。最佳稳态 decode 为 **63.6 tok/s**；对应第三次 prompt prefill 为 `8 / 5.472 = 1.46 tok/s`。prefill prompt 只有 8 token，且服务端连续请求存在缓存/状态影响，prefill 数字仅作原始记录，不作为主要 KPI。

相较交接中的长跑基线 `HOST=20 VRAM=9.4` 第三次 56.2 tok/s，本轮提高约 **13.2%**；相较交接中冷启动 14.2 tok/s，提高约 **4.5 倍**。

## 关键实验原始数字

所有 N=128 实验均为 3 个请求、每个实际生成 70 token；表中按请求顺序列出 `decode tok/s（prefill ms）`。

| 配置 | 请求 1 | 请求 2 | 请求 3 |
|---|---:|---:|---:|
| HOST=20, VRAM=9.4 基线 | 14.5（5216.1） | 37.2（15811.1） | 56.2（11566.4） |
| HOST=22, VRAM=9.4 | 14.3（6149.0） | 33.8（16482.6） | 55.1（11709.1） |
| HOST=22.2, VRAM=9.4 | 14.4（4769.7） | 34.0（15134.8） | 54.6（12335.2） |
| HOST=22.2, VRAM=11 | 16.6（4524.1） | 55.8（13292.5） | 63.5（2848.2） |
| HOST=22.2, VRAM=11.5（最佳） | 12.9（4598.3） | 57.1（10615.1） | **63.6（5472.0）** |
| HOST=100, VRAM=11 | 12.3（4529.9） | 56.5（12939.8） | 63.5（5105.5） |

N=64、`HOST=22.2 VRAM=11 VERB=1` 的长窗口剖析也完成，原始结果为 16.2 / 56.4 / 55.7 tok/s（每次 64 token），对应 prefill 4566.0 / 10429.3 / 13231.9 ms。verbose 日志显示仍有少量极冷专家走 mapping/disk 路径，但把 HOST 从 22.2 提到 100 只多 pin 约 21,137 MiB，decode 没有收益。

## 显存边界

- `VRAM=11`：8,543 个专家进 VRAM，16,033 个进 host，装载后 VRAM 余 483 MiB，运行成功。
- `VRAM=11.5`：8,932 个专家进 VRAM，host tier 约 20,624 MiB，装载后 VRAM 余约 505 MiB，运行成功，得到最佳 63.6 tok/s。
- `VRAM=12`：装载可完成，但 warm verify 在 `moe_down: out of memory` 失败；装载后仅约 4.5 GiB free，不能满足 warm/prefill 临时缓冲。因此不采用 12 GiB 及以上配置。

## 源码与改动

本轮没有再引入未经验证的源码改动；提速来自交接中已经验收的 Q2_0 路径、转换张量释放，以及本轮验证出的 VRAM/host 分层配置。当前远端工作树相对 git HEAD 的源码差异文件为：

```text
attn_prompt_i8.cuh
card_split.hpp
engine.cu
engine.hpp
engine_common.cu
gguf.cpp
gguf.hpp
kernels.cu
model.cpp
model.hpp
moe.cuh
moe_mma.cu
moe_mma_iq.cuh
prefill.cu
qdot.cuh
tensor_convert.hpp
```

可复制的完整 patch：

- 本机：[best.patch](/root/workspace/fnx-decode/best.patch)
- 远端：`/home/user/fnx-decode-best-20270101.patch`

远端已有的带日期备份保留在源码目录中，包括 `attn_prompt_i8.cuh.bak-0101`、`card_split.hpp.bak-0101`、`model.cpp.bak-0101`、`prefill.cu.bak-0101`。本轮没有删除或覆盖文件。

## 测量命令

```bash
cd /home/user/basalt-turing
pkill -9 -f '[b]in/basalt-1card' || true
HOST=22.2 VRAM=11.5 N=128 bash ~/run2.sh > ~/fnx-best.log 2>&1
```

构建命令仍为：

```bash
cd /home/user/basalt-turing
make -C build-1card -j8 basalt-1card
```

## 遗留风险与下一步

- 11.5 GiB 只剩约 505 MiB 显存余量，配置对模型/上下文变化较敏感；若发生 OOM，应退回 `VRAM=11`。
- `disk_experts_fill()` 仍按层把 plan/slot 表 D2H 后同步，再逐专家提交 host→device copy；这是下一步最有希望的结构性优化点，应改成异步批量/双缓冲并以事件替代逐层串行等待。
- Q2_0 GEMV 仍采用现有 `__byte_perm` + DP4A 路径；两行共享激活、位平面/LUT 等优化尚未修改，需逐个 kernel 改动并做语义回归。
- PLE 大表的 mmap 散行读取、真正的下一层专家预取和 CUDA Graph 分段重放仍未完成。当前 disk mode 由于每层动态 cache fill，整层 graph capture 被主动禁用。
