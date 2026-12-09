# Dependency and licence audit

Generated 2026-12-09 from installed package metadata (`importlib.metadata`). Licences are as the packages declare them; they were not checked against each project's repository.

| Package | Version | Declared licence | Used for |
|---|---|---|---|
| numpy | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | numerics |
| scipy | 1.18.1 | BSD License | distributions, optimisation |
| polars | 2.2.0 | MIT License | Parquet tables |
| pydantic | 2.14.4 | MIT | specs and validation |
| pydantic-settings | 2.16.4 | MIT | settings |
| typer | 0.29.3 | MIT | CLI |
| rich | 15.0.0 | MIT License | CLI output |
| pyyaml | 6.0.4 | MIT License | spec files |
| httpx | 0.29.0 | BSD-3-Clause | vendor and model HTTP |
| scikit-learn | 1.9.1 | BSD-3-Clause | gradient boosting; test references |
| arch | 9.0.0 | NCSA | GARCH estimation; test references |
| statsmodels | 0.15.0 | BSD-3-Clause | test references |
| yfinance | 1.8.0 | Apache Software License | Yahoo adapter (optional extra) |
| mcp | 2.3.0 | MIT License | MCP server (optional extra) |
| pytest | 9.2.0 | MIT | development and tests |
| pytest-cov | 7.1.0 | MIT | development and tests |
| pytest-socket | 0.8.1 | MIT | development and tests |
| hypothesis | 6.170.35 | MPL-2.0 | development and tests |
| respx | 0.23.1 | BSD License | development and tests |
| ruff | 0.17.6 | MIT | development and tests |
| pyright | 1.1.414 | MIT | development and tests |
| import-linter | 2.17 | BSD License | development and tests |

Notes:

- `yfinance` is a client for Yahoo Finance; Yahoo's terms of service govern the data, not the library's licence.
- No copyleft dependency is linked into the core as far as the declared metadata shows; verify before redistributing.
- Transitive dependencies are pinned in `uv.lock` and were not audited individually.
