#!/usr/bin/env bash
set -Eeuo pipefail
component=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
export ACT_REMOTE_PORT=${ACT_REMOTE_PORT:-18769}
export ACT_LOCAL_CONFIG=${ACT_LOCAL_CONFIG:-$component/configs/deploy.factory.5hz.local.json}
exec bash "$component/tools/start_act_deploy_link.sh" "$@"
