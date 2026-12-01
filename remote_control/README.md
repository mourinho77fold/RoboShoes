# 摇操采集（Remote Control）

主臂继续用原厂 ESP-NOW 控制从臂；本模块在服务器终端记录两相机和从臂反馈。采集器不生成主臂控制动作。

## 在连接设备的 Ubuntu 电脑上录制

接好 NexArm 从臂、D455 前视相机和 Aurora930 腕部相机。以下命令在仓库根目录运行。
Windows 用户可以在 PowerShell 中用 `ssh -t 用户名@采集主机` 登录这台电脑，在 SSH 终端中操作。

首次准备（Python 3.10–3.12，已安装 RealSense 运行库、Aurora930 厂商 SDK 和 g++）：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e './local_control[hardware]' -e './remote_control[dataset]'
export AURORA_SDK_DIR=/实际路径/aurora930-sdk
bash local_control/tools/setup_aurora.sh
python local_control/tools/init_tokens.py
```

核对 `remote_control/configs/factory.server.json` 中的设备序列号。前视序列号同时出现在 `camera.serial` 和 `cameras.front.serial`，腕部序列号在 `cameras.wrist.serial`。新入口从同一份配置设置设备和录制元数据。当前用户需要有串口及两台相机的访问权限。若串口自动识别不正确，用 `ARM_SERIAL_PORT` 指定从臂的实际设备路径。

```bash
# 以一条短示范试录，使用单独的数据目录；首次录制时让程序创建目录。
.venv/bin/python remote_control/record_local.py --root data/shoe-placement-test
# 正式采集，使用 ACT 默认训练目录。
.venv/bin/python remote_control/record_local.py
```

程序在采集主机内部连接设备和录制器，共用一个交互终端。按 Enter 开始，遥操作放鞋，按 S 保存成功示范，等终端显示保存结果后按 Q 退出。在 `remote_control/data/shoe-placement-test` 的 `videos` 下回放前视和腕部视频，在 `data` 下查看对应集的 Parquet 数据。再次用同一目录运行可续采。`--check-only` 只检查配置及数据集元数据。运行单机入口前，请退出仍占用设备或配置端口的旧采集服务。

## 在服务器上录制

先按 local_control 的说明启动本地采集链路。服务器配置文件是 `configs/factory.server.json`，默认相机服务端口 18766。从仓库根目录运行：

```bash
# 只做离线续采元数据检查，不接触硬件
bash remote_control/record_shoes.sh --check-only
# 查看相机和反馈；预览保存在 remote_control/outputs
bash remote_control/tools/factory_collection.sh doctor \
  --config configs/factory.server.json --camera --samples 100 \
  --preview-file outputs/preview.png
# 在终端控制每集的开始、暂停、保存、丢弃
bash remote_control/record_shoes.sh
```

默认目录为 `remote_control/data/shoes-rack-aurora-dual-5hz-v001`。空目录从 episode0 开始；已有合法数据集会校验配置和 schema 后接着编号，禁止混入不同 FPS 或相机配置。可通过 `--root`、`--repo-id`、`--operator`、`--task` 等参数选择新任务。相对 root 路径以 remote_control 为基准。

- Enter：开始或暂停一集；S：保存成功；F：保存失败；D：丢弃；Q/Esc：退出。
- 单集最长 600 秒，到时暂停并等待人工选择。
- 双视角以 5Hz 与同一条反馈配对；不复制旧画面或补造关节状态。配对失败/间隔异常会暂停，保留可处理的已采帧。
- state 始终保留六路原始反馈。action 使用下一采样帧，夹爪原始反馈大于 1965 标记 1，否则 0；图像、动作和帧索引保持对应。

## 存储

每条 episode 包含前视/腕部视频、逐帧 Parquet 状态/动作、任务和时序元数据，使用 LeRobot v2.1。末帧无下一步动作时按已有采集规则处理，不伪造后续动作。

二元夹爪转换、重采样和校验源码分别在 binary_gripper.py、resample.py、dataset.py。历史协议说明保留于 docs，当前双相机配置和本 README 为操作入口。
