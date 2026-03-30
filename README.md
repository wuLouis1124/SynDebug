# SynDebug

SynDebug is a static-dynamic debugging framework for Large Language Model (LLM)-based Multi-Agent Systems (MASs).

Unlike conventional software debugging, MAS failures arise from stochastic reasoning, multi-agent coordination errors, and long unstructured execution traces. SynDebug addresses this setting with a unified pipeline that combines static causal attribution and dynamic adaptive verification.

On the static side, SynDebug reconstructs execution topology from flat logs through a Hierarchical Causal Graph and uses virtual oracles for causal backtracking and candidate prioritization. On the dynamic side, it performs targeted interventions on top-ranked candidates, measures their downstream impact, and updates suspiciousness rankings with the resulting feedback.

This repository is the public reproduction package for the paper results across three MAS runtimes and four benchmarks:

- `M1 + GAIA`
- `M1 + AssistantBench`
- `SWE-agent + SWE-Bench`
- `LocAgent + Loc-Bench`

## Highlights

- One shared debugging pipeline across four experiment settings.
- Runtime-specific behavior isolated in adapters and entry scripts.
- Public-safe configuration templates without committed secrets.
- Repo-local dataset layout and third-party runtime organization for reproduction.
- Prompt cleanup for public release: GT content is not injected into CHIEF debugging prompts.

## Repository Layout

- [`src/syndebug`](src/syndebug/README.md): shared pipeline, adapters, and common utilities.
- [`scripts`](scripts/README.md): public experiment entry points.
- [`requirements`](requirements): per-runtime dependency files for isolated conda environments.
- [`configs`](configs/README.md): public-safe configuration templates.
- [`datasets`](datasets/README.md): dataset layout used by the released reproduction package.
- [`third_party`](third_party/README.md): vendored MAS runtimes required by the experiments.
- [`docs`](docs/REPOSITORY_BLUEPRINT.md): repository structure and migration notes.

## Environment Setup

This repository is intended to run as an independent public project, but the three runtime families have different dependency surfaces. To avoid package conflicts, use **three separate conda environments** instead of one shared environment.

Recommended environments:

- `syndebug-m1` for `M1 + GAIA` and `M1 + AssistantBench`
- `syndebug-swe` for `SWE-agent + SWE-Bench`
- `syndebug-loc` for `LocAgent + Loc-Bench`

Shared prerequisites:

- Python `3.11`
- Access to an OpenAI-compatible API
- Benchmark files placed under [`datasets/`](datasets/README.md)
- Docker for `SWE-agent + SWE-Bench`

### Environment 1: M1

```bash
conda create -n syndebug-m1 python=3.11 -y
conda activate syndebug-m1
python -m pip install -r requirements/m1.txt
cp configs/m1/.env.example .env
```

### Environment 2: SWE-agent

```bash
conda create -n syndebug-swe python=3.11 -y
conda activate syndebug-swe
python -m pip install -r requirements/swe.txt
cp configs/swe/.env.example .env
```

### Environment 3: LocAgent

```bash
conda create -n syndebug-loc python=3.11 -y
conda activate syndebug-loc
python -m pip install -r requirements/locagent.txt
cp configs/locagent/.env.example .env
```

## Quick Start

1. Clone the repository and enter the repo root.
2. Create and activate the conda environment for the runtime you want to reproduce.
3. Install the matching requirements file from [`requirements/`](requirements).
4. Copy the matching config template to `.env` and fill in API keys and model settings.
5. Verify that the benchmark files exist under [`datasets/`](datasets/README.md).
6. Run the corresponding entry point.

## Reproduce the Main Experiments

### M1 + GAIA

```bash
conda activate syndebug-m1
bash scripts/m1/run_gaia_dynamic.sh
```

### M1 + AssistantBench

AssistantBench is released here through the GAIA-compatible level-0 view used by the paper experiments.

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

## Datasets

The public repository keeps benchmark files under a single top-level [`datasets/`](datasets/README.md) tree rather than scattering them across runtime-specific workspaces.

Included dataset families:

- `GAIA`
- `AssistantBench`
- `AssistantBench` GAIA-compatible conversion
- `SWE-Bench`
- `Loc-Bench`

## Notes on Third-Party Runtimes

The paper reproduces four experiment settings but uses three MAS runtime families:

- `M1`
- `SWE-agent`
- `LocAgent`

Their public copies are grouped under [`third_party/`](third_party/README.md). Our own debugging logic remains under [`src/syndebug`](src/syndebug/README.md) and [`scripts`](scripts/README.md).

## Reproduction Scope

This repository is intended for paper reproduction. It keeps the code and artifacts needed to rerun the released experiment tracks, while excluding private logs, one-off analysis directories, local IDE state, and secret-bearing configuration files.

## Additional Documentation

- [`docs/REPOSITORY_BLUEPRINT.md`](docs/REPOSITORY_BLUEPRINT.md)
- [`docs/MIGRATION_MAP.md`](docs/MIGRATION_MAP.md)
- [`docs/INCLUSION_CHECKLIST.md`](docs/INCLUSION_CHECKLIST.md)

For Chinese documentation, see [`README.zh.md`](README.zh.md).
