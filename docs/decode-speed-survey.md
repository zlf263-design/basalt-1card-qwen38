# 解码速度前沿技术调研（2026-01 整理）

目标：单卡（68 SM，GDDR6/HBM 级消费或工作站卡）+ MoE Q2_0 专家磁盘/主机分层引擎的解码吞吐。

## 一、与我们现状直接相关的调研结论

### 1. 极低比特 GEMV：从"反量化"转向"位平面/查表"
- T-MAC（MSRA, 2024）：把低比特权重按位分组，预计算激活×位模式的部分和做 LUT，用 TBL/PSHUF 查表替代 FMA。吞吐随位宽线性提升（2bit 比 4bit 快近 2×），且功耗大降。CPU 场景 4~5× 于 llama.cpp。
- Vec-LUT（2025-12, arXiv 2512.06443）：向量查表专用打包 I1(b1.60) 例如 3 元模型最高 4.7×；同时指出缓存友好分块 Ktile 的要点。
- 关键启示（GPU）：我们 Q2_0 的 `__byte_perm(table)` 方案本质已经是"寄存器级 LUT"；但 2-bit 有 4 种码 × 1 维 = 仍用 dp4a。若改成"4 个 2-bit 一组 → 16 项 LUT（dp4a 一次性算 8 个权重×激活）"或"8 个 2-bit 一组 → 256 项 LUT 存在寄存器/共享内存"，每字节权重可省一半 ALU。T-MAC/Vec-LUT 的位平面思路可用来设计 Q2_0 的高吞吐 GEMV/GEMM 内核。

### 2. 小 batch 不要用 Tensor Core（M=1）
- MXFP4 GEMV 分析（spark_vllm 文档）：M=1 时 CUTLASS grouped GEMM 效率 0.78%，DP4A GEMV 反而快 1.3~1.5×；且 8 个专家逐专家 GEMV 会重复读权重 → **必须"一次 launch 处理所有专家/所有 token"且权重只读一次**。我们现有 `k_moe_gu`/`k_moe_down` + `Job` 列表正是这个思路（一次 launch 按 job 批处理）✓。
- llama.cpp 2026-10 合并补丁：Q2_K/Q3_K 等低比特格式"一次处理 2 行共享激活加载"，3090 上 81→126 tok/s。→ 我们 Q2_0 的 `job_rows` 每行独立加载激活，可做 2 行/线程组共享激活加载（Q8_1 读一次用于两行）。
- llama.cpp b13732 "skinny matrix"：行数<SM 数时每行 1 个 block 导致 SM 吃不饱；我们 MoE 640 行×10 job 块数足够，但注意 1 row-per-block 的 dense gemv (`gemv_f32`, `q8s`) 在小行数矩阵上应以 1~8 warp/row 铺满 SM。

### 3. 投机解码与 MTP：摊薄"读权重"成本
- TRT-LLM DeepSeek V3/R1：MTP3 最优，搭配 CUDA Graph 达 1.78~2.28×（MTP4/5 反而下降），宽松接受（topN/概率阈值）再 +8%。
- 论文（arXiv 2609.35188）：MTP 的收益来自"每个 token 重复 CUDA Graph 执行次数减少 56~78%"和摊销，不是 MTP kernel 更快；且 A10G 上 MTP GEMM 与 GEMV 都接近带宽极限。→ 对我们是 **用 T=2~4 的验证窗口把磁盘/主机读入的专家权重摊到 2~4 个 token 上**，比单纯优化单 token GEMV 收益大得多。
- 我们的 decode 窗口用 `k_router_route<T>` + `k_moe_gu<TT>` 已经是 T 维模板；MTP K=1 已可配置（启动日志 "MTP K=1"），可调 K=2/3 并配合 `--draft` 或模型自带 MTP 头。
- MoE 投机校验的额外难点："专家分散"：一次验证 batch 的专家并集膨胀。需控制 K 与 tree width；我们 T≤16 的窗口路径已有 `MmTile`（mma，Q2_0 已实现）来吃 T≥9 的批量。

### 4. MoE 专家 offload / 缓存 / 预取
- Tideway（2026-11）：减负三层分解：①统一池（被逐出专家降级写回主机内存而非丢弃）；②prefill 阶段锚点保护、decode 释放为固定槽位 LRU；③每层拆成 3 段 CUDA Graph，miss 时主机解析槽位、写回与 SSD 读重叠后重放。**从头到尾 1.97×，decode 1.61×，其中 1.36× 来自分段 decode CUDA Graph**。
- Bevy（arXiv 2611.04794）：并发请求下"预取常不划算"（缓存越大预测越不准），改用 runahead + 请求调度，3.46× 于 llama.cpp。单请求场景启示：对未来层做低成本"router 预判"的 read-ahead 只在命中率足够高时启用，否则浪费带宽。
- FlashMoE（2026）：SSD offload + 轻量 ML 缓存替换（特征：1/recency、归一化 frequency，3 层 FFN 128 隐层，学 Belady 最优）命中率比 LRU 高 51%，整机 2.6×。
- MoE-SpeQ（ASPLOS 2025）：小 draft model 预测未来 token 的专家序列 → 提前从主机内存预取，2.34×。
- HuggingFace streaming 原型（2026-11，Qwen3.8-Flash-Next 同款模型，512 专家/48 层！）：A10G 24GB，8GiB 设备专家缓存 + pinned host 层 → 5.8 tok/s；M5 32GB 14.8 tok/s。实现要点：每层把路由结果一次性 copy 到 host；miss 用 I/O 线程读入复用的 pinned buffer，再非阻塞 H2D；decode 阶段对下一层用"本轮输入过 next router"做 read-ahead 但不刷新 LRU；长 prefill 不刷 LRU。

### 5. 启动/调度开销与执行图
- TRT-LLM：CUDA Graph 平均 7.22×（极小 batch 场景下消除 CPU launch 开销）；PDL（Programmatic Dependent Launch）进一步降 kernel 间延迟。
- 我们现有 decode 每层 ~10+ 个 kernel 启动，若 host 开销显著可考虑把"整层固定形状序列"捕获为 CUDA Graph；miss 时按 Tideway 分 3 段重放。

## 二、可落地的优先级清单（针对 basalt-1card + Q2_0 磁盘专家）

P0（低成本高收益，先验证）
1. 测出当前瓶颈分布：decode 每 token 时间拆分（router/attn/hc/gdn/moe-gu/moe-down/磁盘读盘等待/专家换入同步）。用 FNX_DISK_VERBOSE/FNX_PF_TIMING 已有口径做基线表。
2. 投机窗口：把 MTP K 从 1 调到 2/3（及可选树宽）；观察接受长度与 decode tok/s；上限受 `MAXT=16` 窗口与 `MmTile` 支持。
3. Q2_0 GEMV 优化：`job_rows` 两行共享激活读取；Q2_0 的 `vec_dot` 改"4 个 2-bit 成组查 16 项 LUT + dp4a"或"8 个成组 256 项寄存器 LUT"（类似 T-MAC/Vec-LUT），比较 SASS 指令数与实测 µs。
4. 磁盘/主机读取：确认使用 io_uring + O_DIRECT 或 libaio 批量提交、pinned staging、按专家整块一次读完；读盘与计算重叠（本层 job 计算时提交下一层预测/下一组 miss 的读）。检查 in-flight 请求数与 NVMe 队列深度饱和情况。
5. 整层 CUDA Graph（固定 T=1 decode 形状）+ miss 时分段重放/回退（Tideway 做法）。

P1（需要一点工程）
6. 缓存替换：现有 CLOCK(ref) → 参考 LRU-K/ARC 或轻量学习器（FlashMoE 特征：position-in-sequence + 1/recency + freq）；目标命中率 +20% 以上。
7. 路由预判 read-ahead：用本层 token hidden 提前过下一层 gate（或仅 top-1 近似）预测下一层专家，在算本层 MoE 时预取；对 decode 阶段只在预测置信度高时启用，避免污染缓存（长 prefill 不刷 LRU）。
8. Q2_0 `MmTile`（prompt/T≥9 路径）带宽/指令优化；与 `k_moe_gu/gu_sd` 的 T 分界点重新扫（T=8/9/16 点的最优 kernel 切换）。
9. 融合：`k_moe_gu` 的 silu(gate)*up 与 down 的第一段共享内存改造（减 launch 与重读）；router GEMM+topK 融合已有（k_router_route），可再压 shared/exchange 开销。

P2（结构性）
10. 共享专家与路由专家并行（多流：shared expert 与 routed experts 不同流重叠，TRT-LLM Module 12 思路）。
11. 双缓冲专家槽 + 异步 H2D/D2H（同层下一 job/下一层），miss 写回与读入重叠；统一专家池（不丢被逐出专家，回主机作为二级）。
12. 多请求/多槽连续批处理（Bevy runahead 思路）：把 miss 等待与其它请求计算重叠，提升多并发吞吐。

## 三、参考链接
- T-MAC: https://arxiv.org/abs/2407.00088 ; https://github.com/microsoft/T-MAC
- Vec-LUT: https://tomesphere.com/paper/2512.06443
- llama.cpp 低比特补丁（2 行共享）: https://bytefwd.com/?p=14933
- llama.cpp skinny matrix / MMVQ: https://exzilcalanza.info/llama-cpp-b13735-bf16-activations-cuda-vulkan-mmvq
- MXFP4 GEMV/MoE 分析: https://github.com/META10-amex/spark_vllm_docker/blob/main/docs/analysis/LLAMA_CPP_ANALYSIS.md
- Tideway: https://wsq.be/?p=5677
- Bevy: https://arxiv.org/pdf/2611.04794
- FlashMoE: https://arxiv.org/abs/2601.17063
- MoE-SpeQ: https://awesomepapers.io/llm-papers/papers/2511.14102
- HF streaming (Qwen3.8-Flash-Next): https://huggingface.co/spaces/tarekziade/moe-expert-streaming/blob/main/rfc.html
- TRT-LLM MTP on B200: https://nvidia.github.io/TensorRT-LLM/1.4.0rc8/blogs/tech_blog/blog01_Pushing_Latency_Boundaries_Optimizing_DeepSeek-R1_Performance_on_NVIDIA_B200_GPUs.html
- MTP 性能研究: https://arxiv.org/html/2609.35188
