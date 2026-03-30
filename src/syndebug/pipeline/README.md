# Pipeline

This package stores the shared SynDebug debugging stages:

- `record`
- `static`
- `planning`
- `replay`
- `dynamic`
- `eval`
- `legacy_chief`

The released repository keeps these stages separate so that benchmark-specific wrappers can reuse one common pipeline.
