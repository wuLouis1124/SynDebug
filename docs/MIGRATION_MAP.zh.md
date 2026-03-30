# 迁移映射

本文档概述公开仓库与原始研究工作区之间的映射关系。

## 高层映射

- 共享的 SynDebug 与 CHIEF 逻辑 -> `src/syndebug`
- 公开实验入口脚本 -> `scripts`
- 公开安全的环境模板 -> `configs`
- 统一的公开数据布局 -> `datasets`
- 复现实验所需的第三方 runtime -> `third_party`

## Runtime 家族

论文一共复现四套实验，但在公开仓中可以收敛为三类 runtime：

- `M1` 对应 `GAIA` 和 `AssistantBench`
- `SWE-agent` 对应 `SWE-Bench`
- `LocAgent` 对应 `Loc-Bench`

## 已完成的清理

- 删除了本地工作站路径
- 删除了私有配置值
- 将内部命名改成面向公开仓的名称
- 将 DoVer 从公开仓表面移除
- 仅保留四条公开实验链路所需代码

## 本仓库不是什么

本仓库不是原始工作区的完整归档副本，而是一个以复现为目标的公开包，具有清理后的路径、清理后的 prompt、公开安全的配置以及统一的目录布局。
