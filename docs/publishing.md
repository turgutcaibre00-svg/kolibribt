# Publishing a release

The release workflow lives in `.github/workflows/release.yml`. It builds
platform wheels on Linux, Windows and macOS (Rust core built per platform),
builds an sdist, then publishes to PyPI using **PyPI Trusted Publishing**
(OIDC, no long-lived PyPI token).

## One-time PyPI setup

On PyPI → project `kolibribt` → Settings → Publishing (or "Add a new pending
publisher" if the project is not yet managed by Trusted Publishing), add:

- Owner: `turgutcaibre00-svg`
- Repository: `kolibribt`
- Workflow name: `release.yml`
- Environment name: `pypi`

The GitHub repository has a matching `pypi` environment; the publish job uses
`environment: pypi` and `permissions: id-token: write`.

## Release checklist

```bash
# update version in pyproject.toml, kolibribt/__init__.py, rust/Cargo.toml
python -m pytest tests -q --no-header
cargo test --release --manifest-path rust/Cargo.toml
python -m build                       # local check; wheels are platform-tagged
git tag v0.13.0
git push origin v0.13.0               # triggers release.yml
```

If PyPI Trusted Publishing cannot be used, define a `TWINE_API_TOKEN` /
`PYPI_API_TOKEN` secret and switch the publish step to `twine upload` (not
needed for the default OIDC flow).
