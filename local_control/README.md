# 本地控制（Local Control）

连接从臂 USB 串口、D455 第三视角和 Aurora930 腕部相机的本地电脑运行本组件。包含串口 SDK、原厂反馈读取、双相机取图、复位、动作块执行、本地日志和 SSH 反向隧道。

## 准备

按根 README 安装依赖。Aurora930 厂商 SDK 需自行安装，目录应含 `include/deptrum/device.h` 和 `lib/libdeptrum_stream_aurora900.so`，来源说明见 docs/AURORA_SDK_SOURCE.txt。

```bash
# 本地，从仓库根目录运行
export AURORA_SDK_DIR=/path/to/aurora930-sdk
bash local_control/tools/setup_aurora.sh
bash local_control/tools/authorize_aurora_usb.sh
```

相机固定序列号在 local_control/configs/deploy.factory.5hz.local.json；采集时分别通过 CAMERA_SERIAL 和 WRIST_CAMERA_SERIAL 覆盖。D455 原生 30FPS，Aurora 原生约 10FPS；采样为 5Hz。Aurora 原生 640×400 完整保留，上下补黑边存为 640×480，不使用电脑摄像头替代。

## 认证与 SSH

在服务器 checkout 创建私有 token（不显示内容，不覆盖已有文件）：

```bash
python3 local_control/tools/init_tokens.py
```

在本地设置服务器登录和服务器 checkout 的实际绝对路径：

```bash
export SERVER_SSH=your_user@your_server
export REMOTE_PROJECT_DIR=/absolute/path/to/RoboShoes
# 首次安装 SSH 公钥；已有可用免密登录可跳过
bash local_control/tools/setup_act_ssh.sh
```

私钥保留在本地。连接脚本首次通过 SSH 复制服务器 `.secrets` 中的对应 token 到本地私有配置目录；不在 Git 保存任何 token。旧环境中已有同名 token 时，需保证两端内容匹配，可用 ARM_TOKEN_FILE、CAMERA_TOKEN_FILE 或独立配置目录选择自己的文件。

## 摇操采集链路

```bash
bash local_control/tools/start_collection_link.sh
```

保持终端运行。服务器 18765/18766 分别映射本地 8765/8766。在服务器运行 remote_control/record_shoes.sh；采集器不下发机械臂动作。退出采集后关闭此连接，再启用部署链路，避免两个进程占用相机/串口。

## ACT/VLA 部署链路

主臂关机，按设备已验证的 USB 接入顺序准备从臂：

```bash
bash local_control/tools/start_rack_act_link.sh \
  --enable-motion --leader-off --skip-commissioning --enable-action-chunk
```

服务器 18769 转发至本地 8767。启动链路本身不运动，服务器执行入口显式申请动作。默认复位为 episode19/frame0，夹爪也包含在回位中。控制配置仍保留实测边界、反馈与时序机制，现场设备变更后需重新核对。

当前相机恢复版本为 factory-deploy-dual-camera-v29-aurora-recovery：执行动作时相机线程不与执行器争抢串口；块间恢复配对观察。偶发配对失败可恢复图像线程，但中断的动作不自动重放。具体错误写入本地 service.log 和 local-audit.jsonl。

仓库不含厂商二进制、已编译取图程序、Flash 备份或刷写归档。历史专用固件安装/恢复工具未纳入默认工作流；当前基于原厂固件工作。
