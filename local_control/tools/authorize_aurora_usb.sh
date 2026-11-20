#!/usr/bin/env bash
set -Eeuo pipefail
# Match the wrist serial explicitly; the USB bus/device number changes on replug.
node=$(python3 - <<'PY'
from pathlib import Path
for p in Path('/sys/bus/usb/devices').iterdir():
    try:
        if ((p/'idVendor').read_text().strip(),(p/'idProduct').read_text().strip(),(p/'serial').read_text().strip())==('3251','1930','HY400516001016A12G00403'):
            print('/dev/bus/usb/%03d/%03d'%(int((p/'busnum').read_text()),int((p/'devnum').read_text())))
    except (FileNotFoundError,PermissionError):pass
PY
)
[[ -n "$node" && "$node" != *$'\n'* ]] || { echo '未找到唯一匹配的 Aurora930 腕部相机' >&2; exit 1; }
sudo setfacl -m "u:$(id -un):rw" "$node"
printf 'Aurora930 权限已设置：%s\n' "$node"
