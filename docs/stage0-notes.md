# 阶段 0 侦察纪要（待填）

逐项确认后在此记录结论。对应 `docs/plan.md` §3。

## 0.1 专家冷数据读取路径（go/no-go）

- 结论：
- 证据（文件:行号）：
- 若需 mmap/pread 流式兜底，工作量评估：

## 0.2 store.hpp 数组与 locations（n=1 行为）

- 结论：

## 0.3 P2P/peer 路径单卡退化点清单

- `peer_probe.hpp`：
- `pf_ring_plan.hpp`：
- `pf_pick.hpp`：
- `pf_common.cuh`：
- `model.cpp:112 check_cards()`：

## 0.4 `--native` 对多分片 GGUF 的支持 + mtp 产物兼容性

- 结论：

## 0.5 `--serve` 协议（如何对接客户端）

- 结论：
