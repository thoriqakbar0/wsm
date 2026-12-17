# Verify a WSM change

Run the relevant section from the repository root. The Python and notebook
checks below use Linux, Python 3.12, and uv. The tests use local fixtures and
retained notebook results.

## Python

Create a virtual environment with pip for the wheel smoke test. Use a filesystem
that supports [checkpoint publication](docs/coding.md).

```sh
uv venv --python 3.12 --seed .venv
. .venv/bin/activate
uv pip install -e 'packages/python[editing,theta,trial]' --torch-backend cpu
WSM_REQUIRE_MODEL_TESTS=1 WSM_REQUIRE_THETA_TESTS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false bash scripts/verify.sh
uv build packages/python --wheel
```

The script runs the Python test suite and builds and installs a wheel in a
temporary directory to check its public API and CLI.
[Python CI](.github/workflows/python.yml) automatically checks syntax and
smoke-tests a clean wheel on Python 3.12 for package, script, Inkling example,
Javanese fixture and workflow changes. Use **Actions → Python → Run workflow**
for the full Python 3.12–3.14 matrix, CPU editing and Inkling tests.
Pass a built wheel path to `python3 scripts/package_smoke.py` to smoke-test that
artifact instead of building a new wheel.

## Documentation site

Use Node.js 24 to match CI.

```sh
(
  set -e
  cd site
  npm ci
  npm run check
  npx playwright install chromium
  npm test
)
```

`npm test` checks command spelling, builds the site, and runs Playwright against
a local preview. [Site CI](.github/workflows/site.yml) runs Astro and command
spelling checks on site, documentation, README and workflow changes.
Use **Actions → Site → Run workflow** for Chromium tests, Cloudflare
packaging and the deployment dry run.

## Notebooks

Run Jupyter in a real kernel and check and export marimo with live mode unset.

```sh
(
  set -e
  unset WSM_NOTEBOOK_LIVE
  uv sync --project examples/notebooks --locked
  uv run --project examples/notebooks --locked python - <<'PY'
from pathlib import Path

import nbformat
from nbclient import NotebookClient

notebook = nbformat.read(Path("examples/notebooks/wsm_trial.ipynb"), as_version=4)
nbformat.validate(notebook)
NotebookClient(notebook, timeout=60, kernel_name="python3").execute(cwd=str(Path.cwd()))
PY
  uv run --project examples/notebooks --locked marimo check examples/notebooks/wsm_trial_marimo.py
  notebook_output=$(mktemp -d)
  uv run --project examples/notebooks --locked marimo export html examples/notebooks/wsm_trial_marimo.py \
    --output "$notebook_output/wsm-trial-marimo.html" --no-include-code
)
```

Use **Actions → Notebooks → Run workflow** to run the
[notebook checks](.github/workflows/notebooks.yml) with live mode disabled.
See the [notebook guide](examples/notebooks/README.md) for interpretation and launch
instructions.
