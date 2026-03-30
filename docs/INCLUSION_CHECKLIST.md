# Inclusion Checklist

Use this checklist before adding a file to the public repository.

## Keep

- code required by one of the four released experiment tracks
- code required to evaluate those tracks
- public-safe configuration templates
- benchmark-specific entry scripts
- required third-party runtime code

## Remove or Rewrite

- secrets
- hard-coded local paths
- private provider endpoints
- generated logs and summaries
- debug-only print logic that is not part of the released workflow
- one-off scripts that do not serve reproduction

## Review Manually

- dataset redistribution permissions
- third-party license compatibility
- whether a copied script still depends on private paths
- whether documentation matches the released repo structure

## Migration Gate

A file is ready for public release only if all of the following are true:

1. it is needed by a released experiment track
2. it does not depend on private local paths
3. it does not require secrets from a committed file
4. it does not bundle generated runtime output
