#!/usr/bin/env bash
# Run once on the laptop; only the public key is copied to the server.
set +x
set -Eeuo pipefail
umask 077
server="${SERVER_SSH:?Set SERVER_SSH=user@server}"
identity="${ACT_SSH_KEY:-$HOME/.ssh/nexarm_act_ed25519}"
mkdir -p "$(dirname -- "$identity")"
if [[ ! -f "$identity" ]]; then
  ssh-keygen -q -t ed25519 -N '' -C nexarm-act-laptop -f "$identity"
fi
if ! ssh -F /dev/null -i "$identity" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10 "$server" true; then
  printf '首次安装公钥需要输入一次服务器密码；之后启动连接无需密码。\n'
  if [[ ! -f "$identity.pub" ]]; then ssh-keygen -y -f "$identity" > "$identity.pub"; fi
  ssh-copy-id -F /dev/null -i "$identity.pub" "$server"
fi
ssh -F /dev/null -i "$identity" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10 "$server" true
printf '免密登录已验证；私钥保留在本地。\n'
