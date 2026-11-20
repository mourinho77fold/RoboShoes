# RoboShoes

NexArm 鞋子抓取与鞋架放置：双相机遥操作采集、ACT 训练与推理、VLA/OpenPI 接入以及本地硬件服务。

```text
RoboShoes/
├── ACT/               ACT 网络、训练、评估、服务器推理和执行录像
├── VLA/               π0.5 / OpenPI 客户端、动作协议与部署入口
├── remote_control/    摇操采集、数据集保存/续采、重采样和夹爪标签
└── local_control/     串口、相机、复位、动作执行器与 SSH 连接
```

本仓库仅包含源码、配置模板、说明和软件测试。数据集、模型权重、实验输出、Python 环境、安装归档、厂商 SDK 二进制以及认证文件均不上传。原有工作目录不迁移；这是独立源码仓库。

## 当前采集与控制约定

- 第三视角 D455，腕部 Aurora930；两个视角与六路关节反馈以 5Hz 软件配对，保留真实时间戳。
- `observation.state` 为六路原始 count；前五路 action 为下一采样的绝对 count，第六路为夹爪标签，0 开、1 闭。闭合标签阈值为 1965 count，详情见 remote_control。
- 图像保存为 LeRobot v2.1 的双视角视频，Parquet 中保存同帧状态、动作与视频时间索引。
- ACT 在服务器 GPU 上推理，本地电脑连接机械臂与两台相机并执行动作块。每块 10 个目标，标称 2 秒，块间重新观察。
- 当前复位配置来自鞋架数据集 episode19 第一帧：`[2785, 2820, 1034, 2093, 2080, 1197]`。保留出处元数据，不包含源数据。

## 安装

Python 3.10–3.12。在新 checkout 中创建独立环境：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e './local_control[hardware,test]' \
  -e './remote_control[dataset,test]' -e './ACT[train,test]' -e './VLA[test]'
```

GPU 训练需要适配显卡驱动的 PyTorch/CUDA。Aurora930 需要单独安装厂商 SDK 和系统编译工具，参见 local_control/README.md；仓库不携带 SDK 或模型。

三个组件通过 `pkgutil.extend_path` 共享 `nexarm_act` namespace，模块各存放一次。应从仓库根目录一起安装；不再把采集和硬件实现复制进 ACT。启动脚本也设置四个源码路径，可用 `ROBO_PYTHON=/path/to/python` 指定自己的解释器。

## 入口

| 任务 | 入口 | 运行位置 |
| --- | --- | --- |
| 本地采集链路 | `bash local_control/tools/start_collection_link.sh` | 连接机械臂/相机的电脑 |
| 服务器终端续采 | `bash remote_control/record_shoes.sh` | 服务器 |
| ACT 训练 | `bash ACT/tools/train_act.sh` | GPU 服务器 |
| 本地部署链路 | `bash local_control/tools/start_rack_act_link.sh …` | 本地电脑 |
| ACT 推理/执行 | `bash ACT/run_act.sh …` | GPU 服务器 |
| VLA/OpenPI 客户端 | `bash VLA/run_pi.sh …` | 服务器 |

分别进入四个目录阅读 README 配置数据路径、相机序列号和连接目标。仓库没有权重；运行 ACT 前需把训练结果放到 `ACT/checkpoints/`，或修改 ACT 部署 JSON 的 checkpoint。

## 软件验证

```bash
source .venv/bin/activate
python -m pytest
```

测试使用模拟串口、时钟、相机或临时数据；不向实机发送运动指令。可选的 PyTorch、LeRobot 和视频依赖未安装时，相关测试可能跳过。

## 从旧目录整理

| 旧位置 | 本仓库位置 |
| --- | --- |
| ACT 训练、网络和服务器执行模块 | `ACT/` |
| pi05 的 OpenPI 接入与部署 | `VLA/` |
| ACT 中的 passive/dataset/resume_collection 等 | `remote_control/` |
| ACT 中的串口、双相机、复位、动作块执行器 | `local_control/` |
| nex_arm Python SDK 和 roboshoes 的 SSH 连接脚本 | `local_control/sdk/`、`local_control/tools/` |

硬件配置与操作流程由调用者按现场设置；配置不会自动连接或移动机械臂。夹爪的二元命令表示开合意图，不是抓稳检测。
