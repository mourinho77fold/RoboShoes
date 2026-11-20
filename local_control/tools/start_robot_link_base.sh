#!/usr/bin/env bash
# Run on the Ubuntu computer with the arm and D455 connected.
set +x
set -Eeuo pipefail
umask 077

usage() {
  cat <<'HELP'
用法：bash start_robot_link.sh
在本地 Ubuntu、已安装 RealSense SDK 的环境中运行；按 Ctrl+C 关闭通信。

默认路径：机械臂 ~/nex_arm，相机 ~/roboshoes-live/roboshoes-live-camera-v1
默认服务器：robot@YOUR_SERVER，SSH 端口 22
服务器入口：机械臂 http://127.0.0.1:18765，相机 http://127.0.0.1:18766

可用环境变量（无需把 token 明文写进脚本）：
  SERVER_SSH SSH_PORT SSH_IDENTITY REMOTE_PROJECT_DIR
  ARM_DIR CAMERA_DIR ARM_PYTHON_BIN CAMERA_PYTHON_BIN
  ARM_TOKEN_FILE CAMERA_TOKEN_FILE ARM_SERIAL_PORT CAMERA_SERIAL CAMERA_FPS
  LOCAL_ARM_PORT LOCAL_CAMERA_PORT REMOTE_ARM_PORT REMOTE_CAMERA_PORT
  LINK_STATE_DIR

首次缺少 token 文件时，通过同一 SSH 连接复制服务器现有私有文件。
不会生成新 token、改变现有服务或发送移动、闭爪、reset、stop 命令。
HELP
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if (( $# )); then usage >&2; exit 2; fi

fail() { printf '启动失败：%s\n' "$*" >&2; exit 1; }
info() { printf '%s\n' "$*"; }
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
default_arm_dir="$HOME/nex_arm"
default_camera_dir="$HOME/roboshoes-live/roboshoes-live-camera-v1"
if [[ -f "$script_dir/arm/nexarm_bridge.py" ]]; then default_arm_dir="$script_dir/arm"; fi
if [[ -f "$script_dir/camera/live_camera_server.py" ]]; then default_camera_dir="$script_dir/camera"; fi

SERVER_SSH=${SERVER_SSH:-robot@YOUR_SERVER}
SSH_PORT=${SSH_PORT:-22}
REMOTE_PROJECT_DIR=${REMOTE_PROJECT_DIR:-/path/to/RoboShoes}
ARM_DIR=${ARM_DIR:-"$default_arm_dir"}
CAMERA_DIR=${CAMERA_DIR:-"$default_camera_dir"}
LOCAL_ARM_PORT=${LOCAL_ARM_PORT:-8765}
LOCAL_CAMERA_PORT=${LOCAL_CAMERA_PORT:-8766}
REMOTE_ARM_PORT=${REMOTE_ARM_PORT:-18765}
REMOTE_CAMERA_PORT=${REMOTE_CAMERA_PORT:-18766}
CAMERA_SERIAL=${CAMERA_SERIAL-245022302383}
CAMERA_FPS=${CAMERA_FPS:-15}
[[ "$CAMERA_FPS" =~ ^(5|15|30)$ ]] || fail 'CAMERA_FPS 只支持 5、15 或 30。'
LINK_STATE_DIR=${LINK_STATE_DIR:-"$HOME/.local/state/roboshoes-link"}
credential_dir="$HOME/.config/roboshoes-link"
if [[ -z ${ARM_TOKEN_FILE:-} ]]; then
  ARM_TOKEN_FILE="$credential_dir/arm.token"
  if [[ ! -f "$ARM_TOKEN_FILE" && -f "$ARM_DIR/.secrets/arm.token" ]]; then
    ARM_TOKEN_FILE="$ARM_DIR/.secrets/arm.token"
  fi
fi
if [[ -z ${CAMERA_TOKEN_FILE:-} ]]; then
  CAMERA_TOKEN_FILE="$credential_dir/camera.token"
  if [[ ! -f "$CAMERA_TOKEN_FILE" && -f "$CAMERA_DIR/.secrets/camera.token" ]]; then
    CAMERA_TOKEN_FILE="$CAMERA_DIR/.secrets/camera.token"
  fi
fi

[[ "$SERVER_SSH" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*@[A-Za-z0-9_.:-]+$ ]] || fail 'SERVER_SSH 必须是 user@host。'
for required_command in ssh scp flock tee mktemp; do
  command -v "$required_command" >/dev/null || fail "缺少命令 $required_command。"
done
for port_name in SSH_PORT LOCAL_ARM_PORT LOCAL_CAMERA_PORT REMOTE_ARM_PORT REMOTE_CAMERA_PORT; do
  number=${!port_name}
  [[ "$number" =~ ^[0-9]{1,5}$ ]] && (( 10#$number >= 1 && 10#$number <= 65535 )) || fail '端口必须是 1–65535 的整数。'
  printf -v "$port_name" '%d' "$((10#$number))"
done
[[ "$LOCAL_ARM_PORT" != "$LOCAL_CAMERA_PORT" && "$REMOTE_ARM_PORT" != "$REMOTE_CAMERA_PORT" ]] || fail '机械臂与相机必须使用不同端口。'
[[ -f "$ARM_DIR/nexarm_bridge.py" && -f "$ARM_DIR/nexarm_sdk.py" ]] || fail "机械臂代码未找到：$ARM_DIR；可用 ARM_DIR 指定目录。"
camera_launcher="$CAMERA_DIR/live_camera_server.py"
if [[ ! -f "$camera_launcher" ]]; then camera_launcher="$CAMERA_DIR/tools/live_camera_server.py"; fi
[[ -f "$camera_launcher" ]] || fail "相机代码未找到：$CAMERA_DIR；可用 CAMERA_DIR 指定目录。"
if [[ -z ${CAMERA_PYTHON_BIN:-} ]]; then
  python_candidates=("$CAMERA_DIR/.camera-venv/bin/python" python3)
  for conda_root in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3" "$HOME/mambaforge"; do
    python_candidates+=("$conda_root/envs/nexarm/bin/python")
  done
  if command -v conda >/dev/null; then
    conda_root=$(conda info --base 2>/dev/null) || conda_root=''
    if [[ -n "$conda_root" ]]; then python_candidates+=("$conda_root/envs/nexarm/bin/python"); fi
  fi
  for candidate in "${python_candidates[@]}"; do
    if command -v "$candidate" >/dev/null && "$candidate" -c 'import sys; assert sys.version_info >= (3, 10); import numpy, PIL, pyrealsense2' >/dev/null 2>&1; then
      CAMERA_PYTHON_BIN="$candidate"
      break
    fi
  done
  [[ -n ${CAMERA_PYTHON_BIN:-} ]] || fail '未找到安装 RealSense SDK 的 Python；先 conda activate nexarm 或设置 CAMERA_PYTHON_BIN。'
fi
ARM_PYTHON_BIN=${ARM_PYTHON_BIN:-"$CAMERA_PYTHON_BIN"}
command -v "$ARM_PYTHON_BIN" >/dev/null || fail "找不到机械臂 Python：$ARM_PYTHON_BIN。"
command -v "$CAMERA_PYTHON_BIN" >/dev/null || fail "找不到相机 Python：$CAMERA_PYTHON_BIN。"
"$ARM_PYTHON_BIN" -c 'import sys; assert sys.version_info >= (3, 9)' || fail '机械臂 Python 需 3.9+。'
"$CAMERA_PYTHON_BIN" -c 'import sys; assert sys.version_info >= (3, 10); import numpy, PIL, pyrealsense2' || fail '相机 Python 缺少依赖；请先 conda activate nexarm，或设置 CAMERA_PYTHON_BIN。'

mkdir -p -- "$LINK_STATE_DIR"
exec 9>"$LINK_STATE_DIR/link.lock"
flock -n 9 || fail '已有此脚本运行；先在原终端按 Ctrl+C。'
"$ARM_PYTHON_BIN" - "$LOCAL_ARM_PORT" "$LOCAL_CAMERA_PORT" <<'PY'
import socket
import sys
for port in map(int, sys.argv[1:]):
    with socket.socket() as connection:
        try:
            connection.bind(('127.0.0.1', port))
        except OSError:
            raise SystemExit(f'本地端口 {port} 已占用；请先关闭之前的服务。本脚本不会终止已有进程。')
PY

log_dir="$LINK_STATE_DIR/logs/$(date +%Y%m%d-%H%M%S)-$$"
mkdir -p -- "$log_dir"
# A short path keeps OpenSSH's Unix control socket within Linux's path limit.
runtime_dir=$(mktemp -d /tmp/roboshoes-link.XXXXXXXX)
control_socket="$runtime_dir/ssh.sock"
owned_pids=()
owned_labels=()
ssh_common=(-F /dev/null -p "$SSH_PORT" -S "$control_socket" -o BatchMode=yes)

cleanup() {
  local status=$?
  trap - EXIT INT TERM
  set +e
  # The private socket belongs only to this invocation. Attempt exit even if
  # interrupted while ssh -f is handing off to its background master.
  ssh "${ssh_common[@]}" -O exit "$SERVER_SSH" 9>&- >/dev/null 2>&1
  for pid in "${owned_pids[@]}"; do kill -TERM "$pid" 2>/dev/null; done
  for _ in {1..20}; do
    local running=0
    for pid in "${owned_pids[@]}"; do if kill -0 "$pid" 2>/dev/null; then running=1; fi; done
    (( running )) || break
    sleep 0.1
  done
  for pid in "${owned_pids[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then kill -KILL "$pid" 2>/dev/null; fi
    wait "$pid" 2>/dev/null
  done
  rm -rf -- "$runtime_dir"
  info '通信已关闭；没有发送机械臂运动或停止指令。'
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

ssh_start=(-F /dev/null -p "$SSH_PORT" -M -S "$control_socket" -f -N -T
  -o ControlPersist=no -o ExitOnForwardFailure=yes
  -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ConnectTimeout=15
  -R "127.0.0.1:$REMOTE_ARM_PORT:127.0.0.1:$LOCAL_ARM_PORT"
  -R "127.0.0.1:$REMOTE_CAMERA_PORT:127.0.0.1:$LOCAL_CAMERA_PORT")
if [[ -n ${SSH_IDENTITY:-} ]]; then
  [[ -f "$SSH_IDENTITY" ]] || fail "找不到 SSH 私钥：$SSH_IDENTITY。"
  ssh_start+=(-i "$SSH_IDENTITY" -o IdentitiesOnly=yes)
fi
info "连接 $SERVER_SSH；如提示密码，请输入服务器的 SSH 登录密码。"
info "日志目录：$log_dir"
# -f backgrounds SSH only after authentication and both forwardings succeed.
# Keep prompts visible; tee receives diagnostics, never the typed password.
ssh "${ssh_start[@]}" "$SERVER_SSH" 9>&- 2> >(exec 9>&-; tee -a "$log_dir/ssh.log" >&2) || fail 'SSH 登录或端口转发失败；请检查终端提示及 ssh.log。'
ssh "${ssh_common[@]}" -O check "$SERVER_SSH" 9>&- >/dev/null 2>&1 || fail 'SSH 控制连接未建立。'

copy_missing_token() {
  local destination=$1 remote_name=$2 staging="$runtime_dir/$2"
  if [[ -f "$destination" ]]; then return; fi
  info "首次配置：复制服务器已有的 $remote_name 私有文件。"
  scp -F /dev/null -P "$SSH_PORT" -o "ControlPath=$control_socket" -o ControlMaster=no -o BatchMode=yes \
    "$SERVER_SSH:$REMOTE_PROJECT_DIR/.secrets/$remote_name" "$staging" 9>&- || fail "无法复制 $remote_name；请指定已有的本地 token 文件。"
  "$ARM_PYTHON_BIN" - "$staging" "$destination" <<'PY'
import os
from pathlib import Path
import sys
source, destination = map(Path, sys.argv[1:])
destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
try:
    fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
except FileExistsError:
    pass  # A concurrent manual setup must never be overwritten.
else:
    with os.fdopen(fd, 'wb') as output:
        output.write(source.read_bytes())
PY
}

read_private_token() {
  "$ARM_PYTHON_BIN" - "$1" <<'PY'
from pathlib import Path
import stat
import sys
path = Path(sys.argv[1])
try:
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > 4096 or info.st_mode & 0o077:
        raise ValueError('token 文件须为私有普通文件，权限 600，大小不超过 4096 字节')
    token = path.read_text(encoding='ascii').strip()
    if not token or any(ord(c) < 33 or c.isspace() for c in token):
        raise ValueError('token 格式无效')
except (OSError, ValueError, UnicodeError):
    raise SystemExit(f'无法读取私有 token 文件 {path}；请检查文件和 chmod 600。')
print(token)
PY
}
copy_missing_token "$ARM_TOKEN_FILE" arm.token
copy_missing_token "$CAMERA_TOKEN_FILE" camera.token
NEXARM_TOKEN=$(read_private_token "$ARM_TOKEN_FILE")
ROBOSHOES_CAMERA_TOKEN=$(read_private_token "$CAMERA_TOKEN_FILE")
export NEXARM_TOKEN ROBOSHOES_CAMERA_TOKEN

start_service() {
  local label=$1 interpreter=$2 entry=$3
  shift 3
  # Existing arm versions print their token at startup. Redact both service
  # streams before they reach the private log, without putting tokens in argv.
  "$interpreter" - "$entry" "$@" >"$log_dir/$label.log" 2>&1 9>&- <<'PY' &
import os
from pathlib import Path
import runpy
import sys
class RedactedStream:
    def __init__(self, stream):
        self.stream = stream
    def write(self, value):
        original_length = len(value)
        for name in ('NEXARM_TOKEN', 'ROBOSHOES_CAMERA_TOKEN'):
            token = os.environ.get(name)
            if token:
                value = value.replace(token, '[REDACTED]')
        self.stream.write(value)
        return original_length
    def __getattr__(self, name):
        return getattr(self.stream, name)
sys.stdout, sys.stderr = RedactedStream(sys.stdout), RedactedStream(sys.stderr)
entry = Path(sys.argv[1]).resolve()
sys.argv = [str(entry), *sys.argv[2:]]
roots = [entry.parent]
if entry.parent.name == 'tools':
    roots.append(entry.parent.parent)
for root in roots:
    if (root / 'roboshoes').is_dir():
        sys.path.insert(0, str(root))
sys.path.insert(0, str(entry.parent))
runpy.run_path(str(entry), run_name='__main__')
PY
  owned_pids+=("$!")
  owned_labels+=("$label")
}

arm_args=(--bind 127.0.0.1 --port "$LOCAL_ARM_PORT")
if [[ -n ${ARM_SERIAL_PORT:-} ]]; then arm_args+=(--arm-port "$ARM_SERIAL_PORT"); fi
camera_args=(--host 127.0.0.1 --port "$LOCAL_CAMERA_PORT"
  --width 640 --height 480 --fps "$CAMERA_FPS" --arm-url "http://127.0.0.1:$LOCAL_ARM_PORT")
if [[ -n "$CAMERA_SERIAL" ]]; then camera_args+=(--serial "$CAMERA_SERIAL"); fi
start_service arm "$ARM_PYTHON_BIN" "$ARM_DIR/nexarm_bridge.py" "${arm_args[@]}"
start_service camera "$CAMERA_PYTHON_BIN" "$camera_launcher" "${camera_args[@]}"

info '检查本地机械臂位姿与相机设备（只读，无运动指令）……'
"$ARM_PYTHON_BIN" - "$LOCAL_ARM_PORT" "$LOCAL_CAMERA_PORT" "$CAMERA_SERIAL" "${owned_pids[@]}" <<'PY'
import json
import os
import sys
import time
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None
opener = build_opener(ProxyHandler({}), NoRedirect())
arm_port, camera_port, serial = sys.argv[1:4]
pids = list(map(int, sys.argv[4:]))
checks = (
    (f'http://127.0.0.1:{arm_port}/v1/pose', 'NEXARM_TOKEN'),
    (f'http://127.0.0.1:{camera_port}/v1/camera/health', 'ROBOSHOES_CAMERA_TOKEN'),
)
deadline = time.monotonic() + 20
last_error = '服务尚未就绪'
while time.monotonic() < deadline:
    try:
        for pid in pids:
            os.kill(pid, 0)
        results = []
        for url, name in checks:
            request = Request(url, headers={'Authorization': 'Bearer ' + os.environ[name]})
            with opener.open(request, timeout=2) as response:
                results.append(json.loads(response.read(65537)))
        arm, camera = results
        if not arm.get('ok') or not isinstance(arm.get('pose'), dict):
            raise ValueError('机械臂位姿不可读')
        if camera.get('source') != 'live_realsense' or camera.get('hardware_connected') is not True:
            raise ValueError('相机服务未枚举到真实设备')
        devices = camera.get('devices', [])
        if serial and not any(d.get('serial_number') == serial for d in devices):
            raise ValueError('指定的 RealSense 序列号未连接')
        print('机械臂位姿可读，RealSense 已连接。')
        break
    except ProcessLookupError:
        raise SystemExit('服务进程已退出；请查看 arm.log 或 camera.log。')
    except Exception as exc:
        last_error = type(exc).__name__
        time.sleep(0.25)
else:
    raise SystemExit(f'设备就绪检查未通过（{last_error}）；请查看日志、USB连接及串口权限。')
PY

info "通信就绪：机械臂 http://127.0.0.1:$REMOTE_ARM_PORT；相机 http://127.0.0.1:$REMOTE_CAMERA_PORT（服务器端）。"
info '保持这一个终端运行；按 Ctrl+C 一并关闭服务和隧道。'
while true; do
  for index in "${!owned_pids[@]}"; do
    kill -0 "${owned_pids[$index]}" 2>/dev/null || fail "${owned_labels[$index]} 服务退出；详见 $log_dir/${owned_labels[$index]}.log。"
  done
  ssh "${ssh_common[@]}" -O check "$SERVER_SSH" 9>&- >/dev/null 2>&1 || fail 'SSH 隧道已断开；修复网络后重新运行脚本。'
  sleep 1
done
