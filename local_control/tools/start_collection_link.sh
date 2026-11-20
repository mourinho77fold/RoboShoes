#!/usr/bin/env bash
set -Eeuo pipefail
component=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
source "$component/tools/env.sh"
: "${SERVER_SSH:?Set SERVER_SSH=user@server}"
: "${REMOTE_PROJECT_DIR:?Set REMOTE_PROJECT_DIR to the server RoboShoes checkout}"
export ARM_DIR="$component/sdk" CAMERA_DIR="$component/camera"
export ARM_PYTHON_BIN="$ROBO_PYTHON" CAMERA_PYTHON_BIN="$ROBO_PYTHON"
export CAMERA_FPS=5 CAMERA_SERIAL=${CAMERA_SERIAL:-245022302383}
export WRIST_CAMERA_SERIAL=${WRIST_CAMERA_SERIAL:-HY400516001016A12G00403}
export WRIST_CAMERA_BACKEND=aurora WRIST_CAMERA_FPS=10
if [[ -f "${ACT_SSH_KEY:-$HOME/.ssh/nexarm_act_ed25519}" ]]; then
  export SSH_IDENTITY="${ACT_SSH_KEY:-$HOME/.ssh/nexarm_act_ed25519}"
fi
bash "$component/tools/setup_aurora.sh"
exec bash "$component/tools/start_robot_link_base.sh" "$@"
