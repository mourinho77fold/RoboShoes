#!/usr/bin/env bash
set -Eeuo pipefail
component=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
source "$component/../local_control/tools/env.sh"
cd "$component"
case "${1:-help}" in
  doctor|record) exec "$ROBO_PYTHON" -u -m nexarm_act.passive "$@";;
  *) printf '用法：bash tools/factory_collection.sh doctor|record [参数]\n续采：bash record_shoes.sh [参数]\n';;
esac
