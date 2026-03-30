# 配置模板

本目录只存放公开安全的配置模板。

推荐流程：

1. 选择要运行的 benchmark 家族对应的模板。
2. 将其复制到仓库根目录并命名为 `.env`。
3. 填写所需的 API key、模型名以及可选覆盖项。
4. 不要把真实密钥提交到版本控制中。

可用模板：

- [`m1/.env.example`](m1/.env.example)
- [`m1/assistantbench.env.example`](m1/assistantbench.env.example)
- [`swe/.env.example`](swe/.env.example)
- [`locagent/.env.example`](locagent/.env.example)

仓库根目录还提供了一份覆盖四条实验链路的统一模板 [`.env.example`](../.env.example)。
