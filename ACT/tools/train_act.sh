#!/usr/bin/env bash
set -Eeuo pipefail
component=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
source "$component/../local_control/tools/env.sh"
cd "$component"
config=${ACT_TRAIN_CONFIG:-configs/train.shoes-rack-aurora-5hz.json}
exec "$ROBO_PYTHON" -u -m nexarm_act.train --config "$config" "$@"
