#!/usr/bin/env bash
# Ubuntu laptop connected to the follower and D455.
set +x
set -Eeuo pipefail
umask 077
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"
source "$root/tools/env.sh"
server="${SERVER_SSH:?Set SERVER_SSH=user@server}"
remote_port="${ACT_REMOTE_PORT:-18768}"
token_file="$HOME/.config/roboshoes-link/arm.token"
python_bin="$ROBO_PYTHON"
if [[ ! -x "$python_bin" ]]; then python_bin=$(command -v python3); fi
if [[ -v ACT_LOCAL_PYTHON ]]; then python_bin="$ACT_LOCAL_PYTHON"; fi
if [[ -v SERVER_SSH ]]; then server="$SERVER_SSH"; fi
config="${ACT_LOCAL_CONFIG:-$root/configs/deploy.factory.local.json}"
identity="${ACT_SSH_KEY:-$HOME/.ssh/nexarm_act_ed25519}"
ssh_auth=()
if [[ -f "$identity" ]]; then
  ssh_auth=(-i "$identity" -o IdentitiesOnly=yes -o BatchMode=yes)
fi
for arg in "$@"; do
  case "$arg" in
    --enable-motion|--leader-off|--skip-commissioning|--enable-pi-step|--enable-action-chunk|--enable-pi-chunk) ;;
    --help|-h)
      printf '用法：bash tools/start_act_deploy_link.sh [--enable-motion --leader-off [--skip-commissioning]]\n默认只读；沿用原厂固件。先退出旧采集连接脚本。\n--skip-commissioning 仅跳过人工验收记录，保留运行时限位、步长和超时保护。\n环境变量 ACT_LOCAL_PYTHON / ACT_LOCAL_CONFIG / SERVER_SSH 可覆盖 Python / 本地配置 / SSH目标；ACT_REMOTE_PORT 可覆盖服务器端口（默认18768，须同步服务器配置）。\nSSH 使用 -F /dev/null 隔离全局转发；SERVER_SSH 请填写实际 user@host，不使用依赖 SSH 配置的别名。\n'
      exit 0;;
    *) printf '未知参数：%s\n' "$arg" >&2; exit 2;;
  esac
done
if [[ ! "$remote_port" =~ ^[1-9][0-9]{0,4}$ ]] || (( remote_port < 1024 || remote_port > 65535 )); then
  printf '%s\n' 'ACT_REMOTE_PORT 必须是 1024..65535 的十进制整数；须与服务器 base_url 一致。' >&2
  exit 2
fi
skip_commissioning=false;enable_motion=false;leader_off=false;enable_pi_step=false;enable_pi_chunk=false
for arg in "$@"; do
  case "$arg" in
    --skip-commissioning) skip_commissioning=true;;
    --enable-motion) enable_motion=true;;
    --leader-off) leader_off=true;;
    --enable-pi-step) enable_pi_step=true;;
    --enable-action-chunk|--enable-pi-chunk) enable_pi_chunk=true;;
  esac
done
if $skip_commissioning && ! { $enable_motion && $leader_off; }; then
  printf '%s\n' '--skip-commissioning 需同时传 --enable-motion --leader-off' >&2
  exit 2
fi
if $enable_pi_step && ! { $enable_motion && $leader_off; }; then
  printf '%s\n' '--enable-pi-step 需同时传 --enable-motion --leader-off' >&2
  exit 2
fi
if $enable_pi_chunk && ! { $enable_motion && $leader_off; }; then
  printf '%s\n' '--enable-action-chunk 需同时传 --enable-motion --leader-off' >&2
  exit 2
fi
if "$python_bin" - "$config" <<'AURORA_ENABLED'
import json,sys
c=json.load(open(sys.argv[1]));sys.exit(0 if c.get('cameras',{}).get('wrist',{}).get('model')=='Aurora930' else 1)
AURORA_ENABLED
then
  bash "$root/tools/setup_aurora.sh"
  "$python_bin" -c 'import cv2'
fi
"$python_bin" -c 'import sys; assert sys.version_info >= (3,10); import numpy, PIL, pyrealsense2'
"$python_bin" - <<'PY'
import errno
import socket
import subprocess
for port in (8765,8766,8767):
    with socket.socket() as s:
        # Match ThreadingHTTPServer's allow_reuse_address setting. A recently
        # closed server can leave TIME_WAIT sockets without an active listener.
        s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        try: s.bind(('127.0.0.1',port))
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise SystemExit(f'无法检查端口 {port}：{exc}') from None
            print(f'端口 {port} 已有服务监听，不能重复启动；本脚本不终止已有服务。',flush=True)
            print('若服务健康且服务器链路可用，直接在服务器运行推理，无需再次启动本脚本。',flush=True)
            print('若需重启：前台服务在所属终端按 Ctrl+C；独立后台服务需确认 PID 和命令后停止，再等待退出。不要按端口批量杀进程。',flush=True)
            print('本机监听进程（若无进程信息，可手动执行同一 ss 命令）：',flush=True)
            try:subprocess.run(['ss','-ltnp',f'sport = :{port}'],check=False)
            except OSError:pass
            raise SystemExit(2)
PY
state="$HOME/.local/state/nexarm-act-deploy"
mkdir -p "$state"
runtime=$(mktemp -d "$state/link.XXXXXX")
socket="$runtime/ssh"
local_pid=''
cleanup() {
  trap - EXIT INT TERM
  if [[ -n "$local_pid" ]] && kill -0 "$local_pid" 2>/dev/null; then
    kill "$local_pid" 2>/dev/null || true
    wait "$local_pid" 2>/dev/null || true
  fi
  if [[ -S "$socket" ]]; then ssh -F /dev/null -S "$socket" -O exit "$server" >/dev/null 2>&1 || true; fi
  printf '\n连接已关闭；停止新命令不等于物理急停，最后目标可能继续运动。日志：%s\n' "$runtime"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf '连接 %s；主臂必须关机，USB按已验证顺序接入。启动连接不运动；授权后服务器 H/E 可回配置的数据集初始位，包含夹爪。\n' "$server"
printf '独立 SSH 链路：服务器 127.0.0.1:%s → 本地 127.0.0.1:8767；不读取全局 SSH 配置。\n' "$remote_port"
# A user's Host * RemoteForward also applies to this connection and can make
# ExitOnForwardFailure abort on an unrelated port. Use an isolated config for
# every operation on our private control socket. Keep normal host-key checks.
if ssh -F /dev/null "${ssh_auth[@]}" -M -S "$socket" -fN -o ExitOnForwardFailure=yes -o ServerAliveInterval=10 -o ServerAliveCountMax=2 \
  -R "127.0.0.1:$remote_port:127.0.0.1:8767" "$server"; then
  :
else
  status=$?
  printf '部署 SSH 隧道未建立；机械臂和相机服务尚未启动。请检查登录和服务器端口 %s；不会关闭其他进程。\n' "$remote_port" >&2
  exit "$status"
fi
if [[ ! -f "$token_file" ]]; then
  mkdir -p "$(dirname "$token_file")"
  scp -F /dev/null -o "ControlPath=$socket" "$server:${REMOTE_PROJECT_DIR:?Set REMOTE_PROJECT_DIR to the server checkout}/.secrets/arm.token" "$runtime/arm.token"
  chmod 600 "$runtime/arm.token"
  mv "$runtime/arm.token" "$token_file"
fi
"$python_bin" -u -m nexarm_act.local_deploy --config "$config" --token-file "$token_file" \
  --audit "$runtime/local-audit.jsonl" "$@" >"$runtime/service.log" 2>&1 &
local_pid=$!
for ((i=0;i<40;i++)); do
  if ! kill -0 "$local_pid" 2>/dev/null; then cat "$runtime/service.log" >&2; exit 1; fi
  if "$python_bin" - "$token_file" <<'PY'
import sys
from nexarm_act.remote_wire import request,token_file
try:
    h=request('http://127.0.0.1:8767',token_file(sys.argv[1]),'/v1/deploy/health',timeout=.5)
    raise SystemExit(0 if h.get('hardware_connected') is True else 1)
except Exception: raise SystemExit(1)
PY
  then
    printf '部署链路就绪：服务器 http://127.0.0.1:%s；保持此终端运行。\n本地日志：%s\n' "$remote_port" "$runtime"
    while kill -0 "$local_pid" 2>/dev/null; do
      if ! ssh -F /dev/null -S "$socket" -O check "$server" >/dev/null 2>&1; then exit 1; fi
      sleep 1
    done
    cat "$runtime/service.log" >&2
    exit 1
  fi
  sleep .25
done
cat "$runtime/service.log" >&2
printf '本地服务启动超时。\n' >&2
exit 1
