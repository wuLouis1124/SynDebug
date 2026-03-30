# 仓库结构蓝图

## 目标

本仓库是 SynDebug 论文的公开复现包，不是私有研究工作区的整体转储。

公开版应当保留：

- 共享的 SynDebug 流水线代码
- 三类 MAS runtime 的适配层
- 数据集适配逻辑与公开数据布局
- 可复现的实验入口脚本
- 公开安全的配置模板
- 复现实验所需的最小第三方 runtime 副本

公开版不应保留：

- 密钥
- 本地工作站路径
- 生成日志和打包结果快照
- 不属于复现实验的一次性分析脚本
- 与四条主实验无关的 baseline

## 布局

```text
SynDebug_repro/
  README.md
  docs/
  configs/
  datasets/
  scripts/
  src/
    syndebug/
  third_party/
  examples/
```

## 组织原则

### 共享流水线优先

SynDebug 的核心逻辑应集中放在 `src/syndebug` 下，而不是继续分散在 benchmark 专属的孤立目录里。

### runtime 差异收敛到 adapter

benchmark 或 runtime 的差异应保持轻量，并主要位于：

- `src/syndebug/adapters`
- `src/syndebug/datasets`
- `scripts`

### 第三方 runtime 统一归类

论文一共使用三类 runtime：

- `M1`
- `SWE-agent`
- `LocAgent`

它们的公开副本统一放在 `third_party/` 下，并遵循同一种组织方式。

### 数据集保持仓库内统一布局

公开包使用统一的顶层 `datasets/` 目录，使公开脚本不再依赖私有工作区的数据路径。
