#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
uv venv --allow-existing --python 3.12 --system-site-packages .venv
uv pip install --python .venv/bin/python -r pyproject.toml 'setuptools<81'
