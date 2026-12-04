# Releasing

A release is cut by pushing a version tag. The `Release` workflow runs the tests, builds the
package, publishes it to PyPI and opens a GitHub release. No password or token is stored anywhere.

## One-time setup (the owner's steps)

1. **PyPI:** under *Your account > Publishing*, add a pending trusted publisher: project `barcheck`,
   owner `TheMarketMakerHoldings`, repository `barcheck`, workflow `release.yml`, environment `pypi`.
2. **GitHub:** *Settings > Environments*, new environment `pypi`, with yourself as a required reviewer,
   so every publish waits for one click.

## Every release

1. Set the version in `pyproject.toml` and `src/barcheck/__init__.py`, then `uv lock`.
2. Run `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy src` and
   `uv run pytest --cov --cov-fail-under=100`.
3. Commit, push, and wait for CI on `main`.
4. `git tag -a v0.1.0 -m "v0.1.0"` and `git push origin v0.1.0`.
5. Approve the `pypi` step on GitHub. Then check a clean install:
   `uv run --isolated --no-project --with barcheck barcheck --help`.
