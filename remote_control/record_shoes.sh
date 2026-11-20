#!/usr/bin/env bash
set -Eeuo pipefail
component=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
source "$component/../local_control/tools/env.sh"
cd "$component"
exec "$ROBO_PYTHON" -u -m nexarm_act.resume_collection "$@"
