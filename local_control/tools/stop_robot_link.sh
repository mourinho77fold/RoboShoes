#!/usr/bin/env bash
set -Eeuo pipefail
project_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
python3 - "$project_dir" <<'PY'
from pathlib import Path
import os,signal,sys
root=Path(sys.argv[1]).resolve()
expected=['bash',str(root/'start_robot_link_base.sh')]
found=[]
for p in Path('/proc').iterdir():
    if not p.name.isdigit():continue
    try:
        if p.stat().st_uid!=os.getuid():continue
        args=(p/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
        if [a.decode() for a in args]==expected:found.append(int(p.name))
    except (OSError,UnicodeError):continue
if len(found)>1:raise SystemExit('存在多条匹配连接；请在各自终端退出。')
if found:
    os.kill(found[0],signal.SIGTERM)
    print('已关闭本目录采集连接；没有发送机械臂运动或停止指令。')
else:print('本目录采集连接未运行。')
PY
