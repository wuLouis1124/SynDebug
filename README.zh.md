# SynDebug

SynDebug 是一个面向大语言模型多智能体系统（LLM-based Multi-Agent Systems, MASs）的静态-动态协同调试框架。

不同于传统软件调试，MAS 失败通常来自随机性推理、多智能体协作失配，以及冗长且非结构化的执行轨迹。SynDebug 针对这一特点，提供了一条统一的调试流水线，将静态因果归因与动态自适应验证结合起来。

在静态侧，SynDebug 通过 Hierarchical Causal Graph 从扁平日志中重建执行拓扑，并借助虚拟预言机完成因果回溯和候选排序。在动态侧，SynDebug 会对高优先级候选执行定向干预，观察其对后续执行结果的影响，并用这些反馈持续更新可疑度排序。

本仓库是论文结果的公开复现实验包，覆盖三个 MAS runtime 和四套 benchmark：

- `M1 + GAIA`
- `M1 + AssistantBench`
- `SWE-agent + SWE-Bench`
- `LocAgent + Loc-Bench`

## 主要特点

- 四套实验共享同一条调试流水线。
- runtime 差异被隔离在 adapter 和入口脚本中。
- 提供不含真实密钥的公开配置模板。
- 采用仓库内统一的数据集布局和第三方 runtime 组织方式，便于复现。
- 为公开发布做了 prompt 清理：CHIEF 调试 prompt 不再注入 GT 内容。

## 仓库结构

- [`src/syndebug`](src/syndebug/README.zh.md)：共享流水线、adapter 和公共工具。
- [`scripts`](scripts/README.zh.md)：公开实验入口。
- [`requirements`](requirements)：按 runtime 拆分的依赖文件，用于隔离 conda 环境。
- [`configs`](configs/README.zh.md)：公开版配置模板。
- [`datasets`](datasets/README.zh.md)：公开复现实验包使用的数据集布局。
- [`third_party`](third_party/README.zh.md)：实验所需的 vendored MAS runtime。
- [`docs`](docs/REPOSITORY_BLUEPRINT.zh.md)：仓库结构与迁移说明。

## 环境配置

这个仓库已经整理成可独立公开运行的项目，但三类 runtime 的依赖面差异较大。为了避免依赖冲突，建议不要共用一个 Python 环境，而是使用 **三个独立的 conda 环境**。

推荐环境如下：

- `syndebug-m1`：用于 `M1 + GAIA` 和 `M1 + AssistantBench`
- `syndebug-swe`：用于 `SWE-agent + SWE-Bench`
- `syndebug-loc`：用于 `LocAgent + Loc-Bench`

公共前置条件：

- Python `3.11`
- 可用的 OpenAI-compatible API
- 按照 [`datasets/`](datasets/README.zh.md) 中说明放置 benchmark 文件
- `SWE-agent + SWE-Bench` 需要 Docker

### 环境 1：M1

```bash
conda create -n syndebug-m1 python=3.11 -y
conda activate syndebug-m1
python -m pip install -r requirements/m1.txt
cp configs/m1/.env.example .env
```

### 环境 2：SWE-agent

```bash
conda create -n syndebug-swe python=3.11 -y
conda activate syndebug-swe
python -m pip install -r requirements/swe.txt
cp configs/swe/.env.example .env
```

### 环境 3：LocAgent

```bash
conda create -n syndebug-loc python=3.11 -y
conda activate syndebug-loc
python -m pip install -r requirements/locagent.txt
cp configs/locagent/.env.example .env
```

## Quick Start

1. 克隆仓库并进入仓库根目录。
2. 为目标 runtime 创建并激活对应的 conda 环境。
3. 从 [`requirements/`](requirements) 中安装匹配的依赖文件。
4. 将对应配置模板复制为 `.env`，并填写 API key 与模型设置。
5. 确认 benchmark 文件已经放到 [`datasets/`](datasets/README.zh.md) 中约定的位置。
6. 运行相应实验入口。

## 复现实验

### M1 + GAIA

```bash
conda activate syndebug-m1
bash scripts/m1/run_gaia_dynamic.sh
```

### M1 + AssistantBench

AssistantBench 在本仓库中通过论文使用的 GAIA-compatible level-0 视图进行复现。

```bash
conda activate syndebug-m1
bash scripts/m1/run_assistantbench_dynamic.sh
```

### SWE-agent + SWE-Bench

```bash
conda activate syndebug-swe
bash scripts/swe/run_pipeline.sh
```

### LocAgent + Loc-Bench

```bash
conda activate syndebug-loc
python scripts/locagent/run_full.py
```

## 数据集

公开仓库将 benchmark 文件统一放在顶层 [`datasets/`](datasets/README.zh.md) 目录下，而不是分散在不同 runtime 的私有工作区中。

包含的数据集家族有：

- `GAIA`
- `AssistantBench`
- `AssistantBench` 的 GAIA-compatible 转换视图
- `SWE-Bench`
- `Loc-Bench`

## 关于第三方 Runtime

论文一共复现四套实验，但只涉及三类 MAS runtime：

- `M1`
- `SWE-agent`
- `LocAgent`

它们的公开副本统一放在 [`third_party/`](third_party/README.zh.md) 下；我们自己的调试逻辑位于 [`src/syndebug`](src/syndebug/README.zh.md) 和 [`scripts`](scripts/README.zh.md)。

## 复现范围

本仓库面向论文复现。它保留了重新运行公开实验所需的代码和必要产物，同时排除了私有日志、一次性分析目录、本地 IDE 状态以及包含密钥的配置文件。

## 更多文档

- [`docs/REPOSITORY_BLUEPRINT.zh.md`](docs/REPOSITORY_BLUEPRINT.zh.md)
- [`docs/MIGRATION_MAP.zh.md`](docs/MIGRATION_MAP.zh.md)
- [`docs/INCLUSION_CHECKLIST.zh.md`](docs/INCLUSION_CHECKLIST.zh.md)

英文版说明见 [`README.md`](README.md)。
