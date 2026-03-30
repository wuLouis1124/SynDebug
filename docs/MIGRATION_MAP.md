# Migration Map

This document summarizes how the public repository maps back to the original research workspace.

## High-Level Mapping

- shared SynDebug and CHIEF logic -> `src/syndebug`
- released entry scripts -> `scripts`
- public-safe environment templates -> `configs`
- public dataset layout -> `datasets`
- required third-party runtimes -> `third_party`

## Runtime Families

The paper reproduces four experiment settings, but they collapse into three runtime families in the public repo:

- `M1` for `GAIA` and `AssistantBench`
- `SWE-agent` for `SWE-Bench`
- `LocAgent` for `Loc-Bench`

## Cleanup Performed

- removed local workstation paths
- removed private configuration values
- renamed internal-only modules with public-facing names
- removed DoVer from the released repository surface
- kept only the code needed for the four released experiment tracks

## What This Repository Is Not

This repository is not a full archival copy of the original workspace. It is a reproduction-focused package with cleaned paths, cleaned prompts, public-safe configs, and a unified directory layout.
