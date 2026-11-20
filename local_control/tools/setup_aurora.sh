#!/usr/bin/env bash
set -Eeuo pipefail
component=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
sdk_dir=${AURORA_SDK_DIR:-$component/vendor/aurora930}
if [[ ! -f "$sdk_dir/include/deptrum/device.h" || ! -f "$sdk_dir/lib/libdeptrum_stream_aurora900.so" ]]; then
  printf '请先安装厂商 Aurora930 SDK 并设置 AURORA_SDK_DIR（需 include/ 与 lib/）。参见 local_control/docs/AURORA_SDK_SOURCE.txt\n' >&2
  exit 1
fi
command -v g++ >/dev/null
g++ -O2 -std=c++11 "$component/native/aurora_rgb_stream.cc" \
  -I "$sdk_dir/include" -L "$sdk_dir/lib" -Wl,-rpath,"$sdk_dir/lib" \
  -ldeptrum_stream_aurora900 -pthread -o "$component/native/aurora_rgb_stream"
