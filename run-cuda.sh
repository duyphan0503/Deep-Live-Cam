#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${SCRIPT_DIR}/venv/bin/python"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  printf 'Missing virtualenv Python at %s\n' "${PYTHON_BIN}" >&2
  printf 'Create the environment first, then try again.\n' >&2
  exit 1
fi

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/run.py" --execution-provider cuda "$@"
