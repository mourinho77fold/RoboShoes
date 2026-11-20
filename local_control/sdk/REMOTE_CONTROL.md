# 远程操控 NexArm

机械臂和 RealSense 相机插在本地 Ubuntu 电脑上，远程服务器无法直接访问本地 USB
设备。本方案让本地电脑运行 `nexarm_bridge.py`，由它独占机械臂串口；远程服务器
通过 SSH 反向隧道访问一个带 Bearer token 的 HTTP 接口。

当前通信接口只支持机械臂，相机仍在本地采集，尚未接入远程图像或视频接口。

桥接依赖机械臂当前固件支持 PC USB 协议（项目历史日志中的设备为
`/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0`）。仓库里的
`Nex_Arm(6)` 到 `Nex_Arm(9)` 是未接入 USB/Wi‑Fi 命令回调的演示固件；如果把其中
一个直接烧录到机械臂，串口可能只处理 AT32 反馈而不执行 PC 命令。先保留当前已能
被 `nexarm_sdk.py` 读取的固件，或先把固件的 PC 命令路由接好。

## 文件准备

本地桥接电脑和远程服务器上的以下四个 Python 文件必须放在同一个目录：

```text
nexarm_bridge.py
nexarm_sdk.py
nexarm_remote.py
nexarm_cli.py
```

它们只使用 Python 标准库，无须安装额外 Python 依赖。可以下载
`nexarm-local-bridge.tar.gz` 到本地电脑并解压到 `~/nexarm-bridge`；也可以直接
将上面四个文件复制到该目录。远程服务器使用现有目录：
`/path/to/RoboShoes/local_control/sdk`。

如需从服务器下载压缩包，在**本地电脑**执行（替换用户和服务器地址）：

```bash
scp 用户@服务器:/home/your_user/nexarm/nexarm-local-bridge.tar.gz ~/Downloads/
mkdir -p ~/nexarm-bridge
tar -xzf ~/Downloads/nexarm-local-bridge.tar.gz -C ~/nexarm-bridge
cd ~/nexarm-bridge
```

如果 SSH 使用自定义公网登录端口，例如 `2222`，为 `scp` 加上 `-P 2222`。
请确认解压后的四个 Python 文件位于同一目录。

## 1. 在本地 Ubuntu 电脑启动桥接服务

先连接机械臂 USB，并查看串口设备：

```bash
ls -l /dev/serial/by-id/ 2>/dev/null || true
ls -l /dev/ttyUSB* /dev/ttyACM* 2>/dev/null || true
```

在放有四个 Python 文件的目录执行：

```bash
cd ~/nexarm-bridge
export NEXARM_TOKEN='请替换为一段随机且保密的长字符串'
python3 nexarm_bridge.py \
  --arm-port /dev/serial/by-id/你的机械臂串口
```

如果不确定串口路径，可以省略 `--arm-port`，SDK 会在第一次硬件请求时依次搜索
`/dev/serial/by-id/*`、`/dev/ttyUSB*` 和 `/dev/ttyACM*`：

```bash
NEXARM_TOKEN='请替换为一段随机且保密的长字符串' \
python3 nexarm_bridge.py
```

桥接服务默认只监听 `127.0.0.1:8765`。启动时不会移动机械臂，串口在第一次
状态读取或控制请求时按需打开。服务会打印监听地址和 token；如果没有设置
`NEXARM_TOKEN` 或 `--token`，它会随机生成 token。保存好 token，保持此进程运行。

如果打开串口时提示 `Permission denied`，应在本地 Ubuntu 为当前用户添加
`dialout` 组权限，重新登录后再试。不要同时运行其它占用机械臂串口的程序。

## 2. 从本地电脑建立 SSH 反向隧道

在**本地电脑另开一个终端**执行以下命令。将 `用户@服务器` 替换成远程服务器
的 SSH 登录名和地址：

```bash
ssh -N -T \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=15 \
  -o ServerAliveCountMax=3 \
  -R 127.0.0.1:8765:127.0.0.1:8765 \
  用户@服务器
```

如果服务器 SSH 使用公网登录端口，例如 `2222`：

```bash
ssh -p 2222 -N -T \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=15 \
  -o ServerAliveCountMax=3 \
  -R 127.0.0.1:8765:127.0.0.1:8765 \
  用户@服务器
```

保持这个 SSH 进程运行。远程服务器的 `127.0.0.1:8765` 会转发到本地电脑的
`127.0.0.1:8765`，双方都只绑定 localhost，不需要将桥接端口暴露到公网。

如果远程端口 `8765` 已被占用，可以只更换 `-R` 中第一个端口，例如
`-R 127.0.0.1:18765:127.0.0.1:8765`，并把服务器端客户端 URL 改为
`http://127.0.0.1:18765`。如果 SSH 服务端禁用了远程转发，需要管理员允许
`AllowTcpForwarding`，然后重新连接。

## 3. 在远程服务器上先做只读验证

进入远程服务器上的代码目录，设置与本地服务完全相同的 token：

```bash
cd /path/to/RoboShoes/local_control/sdk
export NEXARM_TOKEN='与本地桥接服务相同的 token'
```

先检查隧道与服务存活（此接口不需要 token，也不会连接机械臂）：

```bash
curl --noproxy '*' http://127.0.0.1:8765/health
```

再启动远程 CLI：

```bash
python3 nexarm_cli.py \
  --url http://127.0.0.1:8765 \
  --token "$NEXARM_TOKEN"
```

也可以只使用环境变量中的 token：

```bash
NEXARM_TOKEN='与本地桥接服务相同的 token' \
python3 nexarm_cli.py --url http://127.0.0.1:8765
```

CLI 启动时只读取当前位姿和电池，不会移动机械臂。先依次输入以下只读命令：

```text
pose
battery
version
ik 200 0 200 0 0
```

`ik` 只做逆运动学计算，不下发运动命令。安装和通信验证阶段不要执行
`move`、`reset`。输入 `help` 查看命令；CLI 会把操作记录保存到服务器端
`nexarm_logs/session-*.jsonl`，其中不记录 token。

Python 只读验证示例：

```python
import os
from nexarm_remote import NexArmRemote

arm = NexArmRemote(
    "http://127.0.0.1:8765",
    token=os.environ["NEXARM_TOKEN"],
)
print(arm.health())
print(arm.get_pose().as_dict())
print(arm.get_battery())
print(arm.get_firmware_version().as_dict())
print(arm.solve_ik(200, 0, 200, 0, 0).as_dict())
```

## 4. 确认后执行运动

完成只读验证，并确认本地机械臂周围无遮挡后，再使用 CLI 的运动命令。
`move` 和 `reset` 会先进行 IK 预检，再显示确认提示；只有输入大写的
`MOVE` 或 `RESET` 才会发送实体运动命令。例如：

```text
nexarm> move 200 0 200 0 0 0 3000
确认实体机械臂执行吗？请输入 MOVE: MOVE
```

坐标单位是毫米，角度单位是度，运动时间是毫秒。SDK 默认范围是
`x=100..400`、`y=-450..450`、`z=20..500`；控制器返回无效 IK（六个舵机值全为
零）时不会发运动命令。运动请求不会自动重试；网络或反馈超时后，应先读取
`pose` 确认实际位置，再决定下一步。

需要在 Python 程序中明确执行运动时：

```python
import os
from nexarm_remote import NexArmRemote

arm = NexArmRemote(
    "http://127.0.0.1:8765",
    token=os.environ["NEXARM_TOKEN"],
    timeout=30.0,              # 客户端 HTTP 超时，应大于反馈等待时间
)

# 这段代码会移动实体机械臂；运行前确认本地现场安全
final_pose = arm.move_pose(
    200, 0, 200, 0, 0, 0,
    duration_ms=3000,
    wait=True,
    wait_timeout=20.0,          # 按实际运动时间调大
)
print(final_pose.as_dict() if final_pose else None)
```

CLI 远程模式的 HTTP 超时至少为 10 秒。长时间运动时可用 `--timeout 30` 等参数
调大；Python 中用 `NexArmRemote(timeout=...)` 设置 HTTP 超时，并用
`move_pose(wait_timeout=...)` 设置桥接服务端的反馈等待时间。应让 HTTP 超时大于
反馈等待时间，再留出网络延迟余量。

`wait=True` 会轮询反馈确认目标是否达到。桥接服务允许 `stop` 或新的运动请求
取消旧运动的反馈等待，多个等待请求也会随目标被替换而取消；取消等待不会自动
重发旧运动。被取消的请求返回 HTTP 409，错误码为 `motion_cancelled`。建议每次
只保留一个运动操作者，取消或超时后先读取 `pose` 再决定后续动作。

`stop` 是把当前反馈位姿以很短时间再次下发的尽力而为软停止，不是安全级急停。
危险情况必须使用机械臂实体电源开关或急停装置。退出 CLI 或按 Ctrl+C 时，也会
尝试发送一次软停止；网络断开时远程软停止可能无法送达。

## HTTP 接口

所有 `/v1/...` 请求都要求 `Authorization: Bearer <token>`：

| 方法 | 路径 | 作用 |
| --- | --- | --- |
| `GET` | `/health` | 隧道和服务存活检查，不需要 token |
| `GET` | `/v1/health` | 桥接进程及串口状态 |
| `GET` | `/v1/pose` | 读取末端位姿 |
| `GET` | `/v1/battery` | 读取电池电压 |
| `GET` | `/v1/version` | 读取 ESP32/AT32 固件版本 |
| `POST` | `/v1/ik` | 只计算 IK，不运动 |
| `POST` | `/v1/move` | IK 预检后执行绝对位姿运动 |
| `POST` | `/v1/reset` | 移动到 `(200, 0, 200, 0, 0, 0)` |
| `POST` | `/v1/stop` | 尽力而为软停止 |

运动请求 JSON 至少需要 `x`、`y`、`z`，可选 `pitch`、`roll`、`claw`、
`duration_ms`、`wait` 和 `wait_timeout`。错误响应包含 `error.code` 和
`error.message`；不可达 IK 返回 HTTP 422，串口不可用返回 503，等待反馈超时
返回 504，被新的运动或软停止取消的等待返回 409。

## 相机

`realsense_capture.py` 仍然只在本地电脑运行，当前没有通过 bridge 暴露相机帧。
相机采集仍需要本地安装 RealSense Python 绑定、OpenCV 和 NumPy；相机坐标要用于
机械臂动作时，还需要单独完成手眼标定。
