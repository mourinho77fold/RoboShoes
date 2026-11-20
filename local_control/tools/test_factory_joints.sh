#!/usr/bin/env bash
set -Eeuo pipefail
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"
source "$root/tools/env.sh"
python_bin="$ROBO_PYTHON"
if [[ ! -x "$python_bin" ]]; then python_bin=$(command -v python3); fi
if [[ -v ACT_LOCAL_PYTHON ]]; then python_bin="$ACT_LOCAL_PYTHON"; fi
exec "$python_bin" -m nexarm_act.factory_joint_test "$@"
