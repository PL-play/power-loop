# Releasing `power-loop`

Releases are automated by [.github/workflows/release.yml](.github/workflows/release.yml) using **PyPI Trusted Publishing (OIDC)** — no long-lived PyPI API tokens are stored in repository secrets.

## One-time setup (maintainers)

1. On [PyPI](https://pypi.org/manage/project/power-loop/settings/publishing/), add a **Trusted Publisher** (GitHub Actions):
   - **Owner**: `PL-play`
   - **Repository**: `power-loop`
   - **Workflow name**: `release.yml`
   - **Environment name**: `pypi`
2. In GitHub repository settings (**Settings → Environments**), create an environment named `pypi` (optionally add required reviewers or restrict deployment branches/tags to `v*`).

## Dry-run before tagging

You can run the full validation, test, build, `twine check --strict`, and clean-venv wheel smoke test at any time without publishing:

```bash
gh workflow run release.yml -R PL-play/power-loop --ref main
```

Manual `workflow_dispatch` runs always execute in **dry-run** mode and skip PyPI upload and GitHub Release creation.

## Cutting a release

1. Bump `__version__` in [power_loop/__init__.py](power_loop/__init__.py).
   - If bumping the major version, update the `STABLE_API` / version check in [tests/unit/test_packaging.py](tests/unit/test_packaging.py) deliberately.
2. Move entries under `[Unreleased]` into a new `## [X.Y.Z] - YYYY-MM-DD` section in [CHANGELOG.md](CHANGELOG.md).
3. Commit and push to `main`, and wait for [ci.yml](.github/workflows/ci.yml) (including PostgreSQL 16 & MySQL 8.4 conformance) to pass.
4. Tag and push:

```bash
git tag vX.Y.Z
git push origin vX.Y.Z
```

5. The `release` workflow automatically:
   - Verifies `git tag` matches `power_loop.__version__`,
   - Runs `ruff`, `mypy`, and the offline pytest suite,
   - Builds wheel + sdist, validates with `twine check --strict`, and smoke-tests the wheel in a zero-extras virtualenv,
   - Publishes to PyPI via OIDC Trusted Publishing,
   - Creates the GitHub Release attaching `.whl`, `.tar.gz`, `SHA256SUMS.txt`, and the extracted `CHANGELOG.md` notes.
