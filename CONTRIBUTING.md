# Contributing To PhenoBridge

## Scope

This repository is meant to stay focused on the reusable framework:

- core model and training code
- CLI and config handling
- examples and documentation
- tests for public behavior

Please avoid committing private datasets, large result folders, or manuscript-side scratch outputs.

## Development Setup

```bash
git clone https://github.com/ZHANGCaicai581/PhenoBridge.git
cd PhenoBridge
pip install -e ".[dev]"
pytest -q
```

## Pull Request Guidance

- Keep changes targeted.
- Update documentation when user-facing behavior changes.
- Add or adjust tests for new public behavior.
- Preserve backward compatibility when possible for config keys and CLI flows.

## Coding Notes

- Python 3.10+ is the target baseline.
- Prefer clear config-driven behavior over hard-coded dataset-specific paths.
- Keep outputs reproducible and explicit.

## Good First Contributions

- better input validation
- clearer examples and tutorials
- additional tests
- improved error messages
- support for more target data conventions
