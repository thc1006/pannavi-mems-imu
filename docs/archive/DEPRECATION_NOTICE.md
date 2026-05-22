# Deprecation Notice

## requirements.txt and requirements-dev.txt

These files are deprecated in favor of `pyproject.toml` and `uv.lock`.

**Migration**:
```bash
# Old workflow (deprecated)
pip install -r requirements.txt
pip install -r requirements-dev.txt

# New workflow (recommended)
uv sync
```

All dependencies are now managed through:
- `pyproject.toml`: Dependency specifications
- `uv.lock`: Exact version lock file

## Status

These files remain in the repository for backward compatibility but are no longer maintained.

**Last Updated**: 2026-02-06
**Deprecation Date**: 2026-02-08
**Removal**: Scheduled for Phase 3 completion
