# 数据集

本目录存放公开复现仓库所使用的数据集布局。

包含的数据集家族：

- [`gaia`](gaia/README.zh.md)
- [`assistantbench`](assistantbench/README.zh.md)
- [`assistantbench_gaia_compat`](assistantbench_gaia_compat/README.zh.md)
- [`swebench`](swebench/README.zh.md)
- [`locbench`](locbench/README.zh.md)
- [`scenarios/handcrafted`](scenarios/handcrafted/README.zh.md)

说明：

- 公开仓库将 benchmark 文件统一放在一个顶层数据目录下。
- GAIA 实验使用复制进来的 `2023/validation` 划分。
- AssistantBench 通过共享 `M1` 流水线所使用的 GAIA-compatible 转换视图进行复现。
