# Releasing quantlab

A release is a tag `vX.Y.Z` on `main`. Pushing the tag starts `.github/workflows/release.yml`, which publishes a GitHub Release only if every gate passes. Nothing is published to a package index.

## Branches

- `main` is always releasable. Work happens on short-lived branches (`feature/...`, `fix/...`, `docs/...`, `chore/...`) merged through a pull request once the `check` workflow is green.
- Long-lived work in progress is parked on a branch named `wip/...` and never merged as it stands.

## Versions

[Semantic Versioning](https://semver.org/). While the version is 0.x, a minor release may change spec files, the CLI or the MCP tools. Such changes are listed under **Changed** in the changelog, with what a user must do.

- `pyproject.toml` is the only place the version is written. `quantlab.__version__` and `quantlab version` read it from the package metadata.
- Bump the minor version for new features or interface changes, and the patch version for fixes that change nothing a user relies on. When unsure whether a change breaks something, treat it as breaking.
- **A change to anything that affects results** (statistics, the trial count, the lockbox, verdict rules, the point-in-time API) is listed under **Changed**, even when it is a fix. Results from earlier versions may differ, and reports name the code version they were produced with.

## Changelog

`CHANGELOG.md` follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Every change a user can see adds a line under `## [Unreleased]` in the same pull request, grouped as Added, Changed, Fixed, Security or Removed. Write it for the user, not as a commit message.

## Cutting a release

1. On a branch `release/X.Y.Z`:
   - Set `version = "X.Y.Z"` in `pyproject.toml`, then run `uv lock` so `uv.lock` agrees.
   - In `CHANGELOG.md`, rename `## [Unreleased]` to `## [X.Y.Z] - YYYY-MM-DD` and add a fresh empty `## [Unreleased]` above it. Keep the **Known limitations** list honest.
   - Run `make check`, `make test-stats` and, with Docker running, `uv run pytest tests/sandbox`. Run `make test-live` if data adapters or the MCP server changed.
   - `python3 scripts/release.py check vX.Y.Z` must print that the tag is consistent.
2. Merge the pull request into `main`.
3. Tag the merge commit and push the tag:

   ```bash
   git tag -a vX.Y.Z -m "quantlab X.Y.Z"
   git push origin vX.Y.Z
   ```

## What the release workflow checks

| Gate | What it runs |
|---|---|
| verify | The tag equals the version in `pyproject.toml` and `uv.lock`, the changelog has a non-empty section for it, and the tagged commit is on `main` |
| check | `make check`: lint, types, layer contracts, about 1,350 tests, including the manual's sync tests |
| stats | `make test-stats`: the slow calibration and power tests |
| sandbox | Builds the sandbox image and runs `tests/sandbox` at both isolation levels on Linux; a skipped container test fails the gate |
| publish | Builds the wheel and source archive and creates the GitHub Release with the changelog section as its notes |

If a gate fails, nothing is published. Fix the problem on a branch, merge it, delete the tag (`git push --delete origin vX.Y.Z`, then `git tag -d vX.Y.Z`) and tag the new commit. A published release is never re-tagged: ship a patch release instead.

Not gated, because they need things CI does not have: `make test-eval` (a language model) and `make test-live` (vendor network access). Run them by hand when the agent, the adapters or the MCP server change, and say in the changelog what was not run.

## After a release

- The manual's web page is redeployed by `.github/workflows/pages.yml` whenever `docs/manual.md` changes on `main`.
- Users installing from the release need Docker for container isolation. After an upgrade, `quantlab signal status` tells them when to rebuild the sandbox image.
