#!/usr/bin/env bash
repo_root=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
export PYTHONPATH="$repo_root/ACT/src:$repo_root/remote_control/src:$repo_root/local_control/src:$repo_root/VLA/src${PYTHONPATH:+:$PYTHONPATH}"
ROBO_PYTHON=${ROBO_PYTHON:-$repo_root/.venv/bin/python}
if [[ ! -x "$ROBO_PYTHON" ]]; then ROBO_PYTHON=$(command -v python3); fi
export ROBO_PYTHON
