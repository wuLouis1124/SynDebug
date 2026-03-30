# Repository Blueprint

## Goal

This repository is a cleaned public reproduction package for the SynDebug paper rather than a full private research workspace dump.

The release should keep:

- code for the shared SynDebug pipeline
- runtime adapters for the three MAS families
- dataset adapters and public dataset layout
- reproducible entry scripts
- public-safe configuration templates
- the minimum required vendored third-party runtimes

The release should not keep:

- secrets
- local workstation paths
- generated logs and packaged result snapshots
- one-off analysis scripts that are not part of reproduction
- unrelated baselines that are not needed for the four main experiment tracks

## Layout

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

## Organization Principles

### Shared pipeline first

SynDebug logic should be centralized under `src/syndebug` instead of being duplicated across benchmark-specific silos.

### Runtime-specific behavior stays in adapters

Benchmark or runtime differences should stay thin and live in:

- `src/syndebug/adapters`
- `src/syndebug/datasets`
- `scripts`

### Third-party runtimes are grouped consistently

The paper uses three runtime families:

- `M1`
- `SWE-agent`
- `LocAgent`

Their vendored public copies live under `third_party/` with one consistent convention.

### Datasets remain repo-local

The public package uses one top-level `datasets/` tree so the released scripts do not depend on a private workspace layout.
