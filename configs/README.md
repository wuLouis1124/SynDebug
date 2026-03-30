# Configurations

This directory stores public-safe configuration templates only.

Recommended workflow:

1. Choose the template for the benchmark family you want to run.
2. Copy it to the repository root as `.env`.
3. Fill in the required API keys, model names, and optional overrides.
4. Keep real secrets out of version control.

Available templates:

- [`m1/.env.example`](m1/.env.example)
- [`m1/assistantbench.env.example`](m1/assistantbench.env.example)
- [`swe/.env.example`](swe/.env.example)
- [`locagent/.env.example`](locagent/.env.example)

The repository root also provides a broad [`.env.example`](../.env.example) that covers all four experiment families in one file.
