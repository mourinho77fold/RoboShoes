> 历史协议/实现参考：目录拆分前的示例命令可能使用旧路径、相机或实验名。当前配置和运行入口见本组件 README.md。

> 2026-11-07：当前采集已原地改为D455第三视角+D435IF腕部，双路5Hz新目录。以[SERVER_COLLECTION.md](SERVER_COLLECTION.md)为准；本文单视角数据及训练/部署说明为历史记录。

# NexArm ACT 数据约定：LeRobot Dataset v2.1

**2026-10-19：本文的实际命令 action 语义对应 PC-gated/主动控制采集器。[原厂旁路记录](FACTORY_COLLECTION.md)已实现，采用未来实测位置标签并显式记录 provenance.action_label；两种标签禁止续采混用。**

本项目严格使用 **LeRobot Dataset v2.1**。v2.1 是数据格式版本，
不是 Python 包版本。本项目锁定官方 `lerobot==0.3.3`，对应 Git tag
`v0.3.3` 和 commit `b883328e6c95681ca90a18b102e4ae5e1f91e2bf`。
该版本的 `lerobot.datasets.lerobot_dataset.CODEBASE_VERSION` 是 `"v2.1"`。
新版本 LeRobot 可能写入 v3，采集器会在新建数据集前检查该常量并拒绝错误版本。
视频依赖锁定 `av==14.2.0`：较新的 PyAV 19 与该官方版本读取
`video_stream.base_rate` 的 `int(...)` 调用不兼容。项目使用 PyAV 解码后端。

官方依据：

- [固定版本数据集实现](https://github.com/huggingface/lerobot/blob/b883328e6c95681ca90a18b102e4ae5e1f91e2bf/src/lerobot/datasets/lerobot_dataset.py)
- [固定版本 features、元数据、路径与时间戳校验](https://github.com/huggingface/lerobot/blob/b883328e6c95681ca90a18b102e4ae5e1f91e2bf/src/lerobot/datasets/utils.py)
- [固定版本官方视频编码实现](https://github.com/huggingface/lerobot/blob/b883328e6c95681ca90a18b102e4ae5e1f91e2bf/src/lerobot/datasets/video_utils.py)

## 1. 真实机器人语义

`../nex_arm/nexarm_sdk.py` 的 `Pose` 和 `move_pose` 使用控制器末端笛卡尔位姿：
位置为毫米，pitch / roll / claw 为度。控制器没有在该接口提供 6 个标定关节角；
`get_feedback()` 的 `raw_servo_counts` 是可选原始舵机计数，不能冒充 joint angles。
默认 `control_mode="cartesian_pose"` 时训练状态与动作采用：

```text
[x_mm, y_mm, z_mm, pitch_deg, roll_deg, claw_deg]
```

- `observation.state`：命令发送之前采集的从臂实测 `get_pose()`。
- `action`：主臂映射到从臂坐标系后，经过工作空间、步长与 IK 校验，**成功提交给从臂**的绝对目标位姿；不是下一帧实测反馈，不是主臂原始位姿。
- `observation.images.front`：当前 RGB 画面。OpenCV 默认 BGR 必须转换为 RGB。
- 坐标系为 NexArm 控制器 base frame；不同标定、不同命令坐标含义的数据不可无记录地混合。
- `pitch_deg` 在 SDK 内部转换为线协议的十分之一度；数据仍保存正常的度数。
- `claw_deg` 是夹爪伺服角度，不是毫米开口，也不是归一化 0/1。

主臂仅支持 ESP-NOW 的配置使用 `control_mode="servo_counts"`。此时
PC-gated 转发器将主臂 ESP-NOW 目标提交给从臂，存储的是**原始舵机计数**：

```text
[servo_1_count, servo_2_count, servo_3_count,
 servo_4_count, servo_5_count, servo_6_count]
```

两种模式均保持 `float32[6]`，以便 ACT 训练，但物理含义不同，不能混训：

| session 字段 | cartesian_pose | servo_counts |
|---|---|---|
| `action_convention` | `absolute_cartesian_pose` | `absolute_servo_counts` |
| `state_convention` | `measured_cartesian_pose` | `measured_servo_counts` |
| `coordinate_frame` | `nexarm_controller_base` | `nexarm_servo_registers` |
| `units` | mm × 3、deg × 3 | raw_count × 6 |

counts 模式的状态必须来自真实反馈的 `raw_servo_counts`；反馈缺失就拒收，
不能填零替代。动作是 PC-gated controller 实际接受的目标计数，不是只
监听到但没有提交的 ESP-NOW 包。值要求整数且在协议范围 `[0,4096]`，
保存为 float32。协议范围不是实机安全范围，采集/部署仍需经校准的逐
舵机上下限、步长和反馈误差限制。具体控制和固件接入见硬件文档。

`session.json` 的 `control_mode`、`state_action_names`、`units` 和上述
convention 字段共同构成训练/部署合同。旧 session 未含 `control_mode`
时只按 `cartesian_pose` 解释；resume 必须显式选取相同模式。

## 2. 官方核心文件结构

核心数据由官方 `LeRobotDataset.create(...)`、`add_frame(...)`、
`save_episode()` 生成。项目不自行仿造 Parquet、统计量或视频结构。

```text
<dataset_root>/
├── meta/
│   ├── info.json                 # codebase_version="v2.1"，features / FPS / 路径
│   ├── episodes.jsonl            # episode_index / tasks / length
│   ├── episodes_stats.jsonl      # 每 episode 的官方统计量
│   ├── tasks.jsonl               # task_index / task
│   └── nexarm/                   # 项目附加审计，官方 loader 可忽略
│       ├── session.json
│       ├── episode_000000.json
│       └── episode_000000.timing.jsonl
├── data/chunk-000/
│   └── episode_000000.parquet
└── videos/chunk-000/observation.images.front/
    └── episode_000000.mp4
```

`images/` 是官方编码前的暂存 PNG；成功保存后编码为 MP4 并删除。
`root` **就是完整数据集目录**，不会再自动拼接 `repo_id`。
`repo_id="local/shoes"` 可用于仅本地采集；项目不自动上传 Hugging Face Hub。

### Feature schema

| 键 | dtype | 单帧 shape | 含义 |
|---|---|---|---|
| `observation.state` | `float32` | `(6,)` | 从臂实测位姿或原始舵机计数，由 control_mode 决定 |
| `action` | `float32` | `(6,)` | 从臂实际提交的绝对目标，语义由 control_mode 决定 |
| `observation.images.front` | `video` | `(H, W, 3)` | 输入 RGB `uint8`，磁盘 MP4 |
| `timestamp` | `float32` | `(1,)` | 官方逻辑时间 `frame_index / fps` |
| `frame_index` | `int64` | `(1,)` | episode 内从 0 开始 |
| `episode_index` | `int64` | `(1,)` | 从 0 连续编号 |
| `index` | `int64` | `(1,)` | 全数据集连续编号 |
| `task_index` | `int64` | `(1,)` | 指向 `tasks.jsonl` |

后五项由官方 writer 自动添加。表中 shape 是 `info.json` feature 声明；
Parquet 物理列可用 scalar 编码。视频在官方 loader 中变为 CHW float tensor。
训练时不需要语言；`task_index` / `tasks.jsonl` 是官方数据组织字段，
不会因此向 ACT 输入文本。

## 3. 时序：逻辑时间与真实时间都保存

LeRobot v2.1 将时间步视为均匀间隔，加载时严格检查时间戳。
因此主表使用 `timestamp=t/fps`，同时 `meta/nexarm/*.timing.jsonl`
保留真实 acquisition / command 时刻，不能把逻辑时间当作同步证据。
建议每帧保存以下字段，明确时间域：

```json
{
  "frame_index": 0,
  "timestamp": 0.0,
  "loop_start_ns": 123456789000,
  "state_received_ns": 123456790000,
  "image_received_ns": 123456791000,
  "command_sent_ns": 123456792000,
  "camera_frame_id": 42
}
```

这些 `*_ns` 应取同一进程 `time.monotonic_ns()`。相机设备时钟、远端
主机时钟要另外命名，不能未经标定直接相减。接收时刻不等于传感器曝光
时刻；驱动提供曝光时间和时钟域时一并保留。主表与审计逐行一一对应。
session / episode 元信息记录来源、标定与采集配置。
审计不执行重采样，也不会用重复旧图像掩盖丢帧。实际频率不足、旧图像
重复或时延失控应在采集端拒收该 episode，降低请求 FPS 后重新采集。

## 4. Python API

```python
import numpy as np
from nexarm_act.dataset import V21Recorder, validate_dataset

recorder = V21Recorder(
    repo_id="local/nexarm_shoes",
    root="data/nexarm_shoes",       # 新建时路径必须尚不存在
    fps=10,
    image_shape=(480, 640, 3),
    task="pick up the shoe",
    provenance={
        "source": "real_teleoperation",
        "camera_mount": "fixed_external",
        "calibration_id": "填写实测标定版本",
    },
)

# 采集循环先读 pre-command 状态与新图像，再提交动作，最后调用：
recorder.add_frame(
    state=np.asarray(measured_pose, dtype=np.float32),
    action=np.asarray(sent_target_pose, dtype=np.float32),
    image=rgb_uint8_image,
    timing=timing_audit,
)

episode_index = recorder.save_episode(
    success=True, outcome="lifted_and_held",
    metadata={"shoe_id": "shoe_01", "operator": "operator_01"},
)
# 尚未保存且需要重录：recorder.discard_episode()
recorder.finalize()
print(validate_dataset("data/nexarm_shoes", deep=True))
```

`state` / `action` 必须为有限的 `float32[6]`，图像必须为指定 shape 的
RGB `uint8`；高度、宽度为偶数，满足官方 YUV420 编码。
官方默认 libsvtav1 编码器还要求宽、高均至少为 64，采集器会提前拒绝
更小尺寸。若 counts 模式，构造时加 `control_mode="servo_counts"`，
将数组改为真实六路反馈计数和实际提交目标计数。
`finalize()` 遇未保存 episode 会报错，避免静默丢数据。明确丢弃请先
`discard_episode()`，或调用 `finalize(discard_pending=True)`。
`discard_episode()` 不增加 episode 编号，并删除当前未保存 episode 的
暂存 PNG，防止较短的重录混入上次残留帧。

继续已有数据需 `resume=True`。FPS、图像大小、repo_id、robot_type 和动作
语义与 control_mode 必须匹配。恢复前只检查本地完整性，不自动从 Hub 下载缺失文件。
保守策略不恢复尚无已保存 episode 的空目录，改用新的 root。
恢复时还拒绝已知物理来源合同发生变化：新旧 provenance 都声明
`simulation_only` 时不允许模拟/实机混合；counts 模式下双方都声明
`control` 时必须完整一致，包括 `duration_ms_annotation` 和
`fixed_speed_field`。双方均有非空值时，`camera.mount`、`camera.serial`、
`calibration_id` 也必须一致。更换这些条件应创建新的 dataset root。
不同 `operator`、`shoe_id`、`scene_id`、`session_id` 可以继续采集，记录到
对应 episode provenance。旧数据缺少可选字段时保持兼容，不会猜测或
补造已有 session 的物理来源；实际使用前仍应人工核对，后续 episode
单独保留本次事实。

`save_episode()` 包含视频编码，会在 episode 之间阻塞；控制循环应先停止
发送运动命令。它不是事务数据库；断电/编码异常可能留下 `*.pending.json`、
`*.tmp` 或部分官方文件。校验失败时保留原目录用于检查，从新 root 重新
采集，不手工修改 `info.json` 伪造完整状态。

## 5. 检查和训练边界

- `inspect_dataset(root)`：本地核对 v2.1、语义、维度、索引与总帧数。
- `validate_dataset(root)`：检查各 episode 的 Parquet、视频、统计量、结果和审计文件是否齐全。
- `validate_dataset(root, deep=True)`：PyArrow 逐行核对数值、时间戳、索引；PyAV 解码所有视频检查尺寸和帧数。需要完整训练依赖。
- 验证失败返回 `valid=False` 和具体 `errors`，不可忽略错误后继续训练。
- 结果在 sidecar 的 `success=true/false/null`；`null` 不是成功示范。训练仅选 `true`，按完整 episode 划分训练/验证集，归一化只用训练集统计量。
- `provenance.source=mock` / `synthetic_test` 仅验证软件，不能当作实采结果。
- 采集程序独占写入目录，不支持两个进程并发写同一个 dataset root。

单元测试用官方 API 的 test double 验证包装逻辑；test double 不用于
生产数据。完整官方格式回归测试运行：

```bash
RUN_LEROBOT_INTEGRATION=1 python -m pytest tests/test_dataset.py -q
```

测试覆盖两种 control_mode，实际调用 pinned 官方 writer，写出 Parquet、MP4、metadata 和统计量，
解码视频、使用官方 loader 取样，追加第二个 episode 并重新校验。
不接真机，不下载模型权重，不上传数据。
