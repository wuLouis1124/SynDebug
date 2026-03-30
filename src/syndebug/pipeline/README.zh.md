# 流水线

本包存放 SynDebug 的共享调试阶段：

- `record`
- `static`
- `planning`
- `replay`
- `dynamic`
- `eval`
- `legacy_chief`

公开仓将这些阶段拆开组织，以便不同 benchmark 的 wrapper 复用同一条公共流水线。
