> 历史协议/实现参考：目录拆分前的示例命令可能使用旧路径、相机或实验名。当前配置和运行入口见本组件 README.md。

# ACT 训练、验证、恢复和推理

这里的 ACT 是上游 LeRobot `ACTPolicy`，不是用普通 MSE 网络替代 ACT。版本固定为 **`lerobot==0.3.3`**，对应 Hugging Face 仓库 commit `b883328e6c95681ca90a18b102e4ae5e1f91e2bf`；该版本源码中的 `CODEBASE_VERSION = "v2.1"`。**软件版本 0.3.3 与数据格式版本 v2.1 是两件事。** 不要升级到默认生成 v3 数据的较新 LeRobot 后继续写这个数据目录。

## 双视角 5Hz 模型

当前数据集 `data/shoes-dual-5hz-binary-gripper-v001` 的视觉输入必须同时包含
`observation.images.front`（D455 固定第三视角）和 `observation.images.wrist`
（D435IF 腕部视角）。ACT 对两路图像分别做同一视觉骨干编码，再将两路视觉 token 与状态 token 一起送入 ACT Transformer；两路视图缺失、额外或相机身份不符时，训练或部署会拒绝继续。旧单视角模型仍保存在各自 checkpoint 中，不能用于此双相机部署配置。

双视角主配置是 `configs/train.shoes-dual-5hz.json`，部署配置是
`configs/deploy.act.chunk.dual-5hz.json`。训练输入是 LeRobot v2.1 中按时间对应的两路 RGB 图像、六路从臂实测状态和六维动作（前五路 count，第六路夹爪开合 0/1）。执行时部署端先校验两台相机序列号、安装位、帧号递增及图像/反馈配对时间，再将双图交给 checkpoint 推理；控制链路仍沿用现有本地运动门控。

验证数据集并训练：

```bash
cd /path/to/RoboShoes/ACT
.venv/bin/python -m nexarm_act.dataset validate data/shoes-dual-5hz-binary-gripper-v001 --deep
.venv/bin/python -m nexarm_act.train --config configs/train.shoes-dual-5hz.json
```

配置里的 `steps` 是 optimizer 更新步数，不是 epoch。checkpoint 的
`metadata.json` 保存双视角、数据集指纹、控制模式和相机身份；部署配置也必须匹配这些字段。

官方依据：

- https://github.com/huggingface/lerobot/blob/v0.3.3/src/lerobot/datasets/lerobot_dataset.py
- https://github.com/huggingface/lerobot/blob/v0.3.3/src/lerobot/policies/act/modeling_act.py
- https://github.com/huggingface/lerobot/blob/v0.3.3/src/lerobot/policies/act/configuration_act.py
- https://github.com/huggingface/lerobot/blob/v0.3.3/pyproject.toml

## 输入与输出

本项目从 `nex_arm` 的实际控制语义出发，不假设存在六个关节位置和独立第七维夹爪：

项目支持两套严格区分的六维合同。**用户实际主臂只通过 ESP-NOW 发原生计数时，采用 `control_mode=servo_counts`，不需要也不假设主臂 USB 串口。** 此时数据是：

```text
observation.state : 从臂实测 [servo_1_count,...,servo_6_count]
action            : ESP-NOW 示教下实际发送的六个绝对目标计数
units             : [raw_count,raw_count,raw_count,raw_count,raw_count,raw_count]
action_convention : absolute_servo_counts
state_convention  : measured_servo_counts
coordinate_frame  : nexarm_servo_registers
```

六个 count 是硬件寄存器单位，不能写成弧度、度、mm，也不能把含夹爪的六路控制误当成六关节加第七路夹爪。网络连续预测 float32 原生计数；本地执行器负责按已校验范围和硬件编码处理目标。数据集、checkpoint 与运行配置的 `control_mode` 必须一致，笛卡尔 checkpoint 不能用于 count 执行器。

以下是保留的 `control_mode=cartesian_pose` 合同，供既有笛卡尔数据/控制使用；旧数据未写 `control_mode` 时明确按此合同解释：

```text
observation.images.front : 一台固定 RGB 相机，RGB uint8 [H,W,3]
observation.state        : 当前反馈 [x_mm,y_mm,z_mm,pitch_deg,roll_deg,claw_deg]
action                   : 本帧实际发送的绝对笛卡尔目标，字段顺序与 state 相同
coordinate_frame         : nexarm_controller_base
```

图像在进入模型前变成 float32 CHW `[0,1]` 并缩放，使用训练集的通道均值和标准差归一化。状态与动作各自按训练 episode 的统计量归一化。输出由上游 ACT 内部反归一化，公开推理接口始终返回 checkpoint `units` 对应的原始控制量：笛卡尔模式 mm/deg，计数模式 raw_count。**不要再对输出反归一化一次。**

模型输入没有文本 token、任务 embedding 或语言模型。两套合同使用同一 ACT 架构，元数据决定数值语义，不混合训练。LeRobot 必需的 `task_index` / `tasks.jsonl` 只用于数据集元数据；训练包装器根本不把它传给网络。CVAE 潜变量用于训练时建模动作变化，不是语言输入。

## 独立环境

推荐 Python **3.10 或 3.11** 的独立虚拟环境。上游 `requires-python >=3.10`；不要修改现有 `roboshoes` 环境。`torch` 与 `torchvision` 必须是官方匹配组合，例如 `torch==2.7.1` + `torchvision==0.22.1`，且 torch 要低于 2.8、torchvision 低于 0.23。CPU 调试与 GPU 训练应按 PyTorch 官方安装方式选择 wheel。视频解码使用 `pyav`，并固定 `av==14.2.0`，避免训练闭环依赖额外配置 torchcodec。实测 PyAV 19 的 `base_rate` 类型与 LeRobot 0.3.3 的 `int(base_rate)` 不兼容，不能保留无上界的 AV 依赖。

```bash
cd /path/to/RoboShoes/ACT
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
# 先安装适合本机 CUDA/CPU 的匹配 torch/torchvision，再装项目：
python -m pip install -e '.[pipeline]'
```

默认 `pretrained_backbone_weights=null`，不会下载图像骨干权重；这也适合不联网的一步 smoke。若明确要 ImageNet 初始化，设置 `"pretrained_backbone_weights": "ResNet18_Weights.IMAGENET1K_V1"`，首次构建会下载该视觉骨干，ACT 的动作部分仍从零学习。`freeze_backbone=true` 可冻结视觉骨干。checkpoint 恢复和推理时会强制禁用初始化下载，随后加载保存的全部权重。

## 数据集验收与划分

训练要求本地已经完整存在 v2.1 数据集，以及 `meta/nexarm/session.json` 中的设备、坐标、动作、图像和频率约定。六维 feature 的 `names` 必须明确写出字段名，不能只靠 shape 猜含义。缺文件会报错，不能自动把远程数据当成本机示范。

默认 `success_only=true`，只选 `meta/nexarm/episode_XXXXXX.json` 中 `success=true` 的已审核完整 episode；普通失败动作不能自动变成专家监督。单独录制的专家纠正动作可作为成功 recovery episode 纳入。至少需要 **3 个合格 episode**，分别提供非空 train、validation、test；这只是接口测试下限，不能用三条示范声称抓鞋泛化。

`seed` 固定后，先打乱 episode，再按 episode 划分；同一条视频相邻帧不会跨集合。默认约 80/10/10，少量数据时保证每个留出集合至少一个 episode。划分保存在 `split.json`。验证集参与模型选择；test 留到最终独立评测，不用于归一化和选择 checkpoint。若要按未见鞋款/采集日留出，应先单独建立该组数据，不应把所有 episode 随机混合后声称跨鞋泛化。

归一化仅聚合训练 episode 的 `episodes_stats.jsonl` 记录，不使用验证或 test 的统计。相机通道统计沿用 v2.1 录制器的帧采样估计；数值状态/动作使用相应 episode 统计。标准差下限固定为 `1e-3`，防止小样本恒定维度产生极大缩放，写入 checkpoint 元数据。

训练样本定义为当前观察配后续 `K` 步动作。episode 尾部用自身最后动作补齐，`action_is_pad=true` 将补齐位置排除出重建损失，**绝不读取下一条 episode 的动作**。本地包装器显式处理边界，绕开 v0.3.3 在任意 episode 子集上使用原始 episode id 查询紧凑边界数组的问题。

## 当前 5Hz ACT（第三版）

2026-11-02：原 51 集已转换成 5Hz。训练使用独立冻结副本
outputs/act-shoes-v003-5hz-data，避免续采修改训练输入。
配置为 configs/train.shoes-v003-5hz.json；从头训练 10,000 步，
不继承 30Hz 权重/优化器/归一化；只聚合本次训练 episode 的统计。
固定 seed 43，按 episode 留出 41 / 5 / 5 集训练 / 验证 / 测试。
图像输入 224×224，六路绝对 count，chunk_size=10 表示 2 秒，n_action_steps=1。
新模型必须使用 5Hz 运行合同，不会自动改写旧部署配置。

复现训练（输出目录须不存在）：

~~~bash
cd /path/to/RoboShoes/ACT
CUDA_VISIBLE_DEVICES=3 .venv-gpu/bin/python scripts/train_shoes_5hz.py \
  --config configs/train.shoes-v003-5hz.json
~~~

完成后按验证 prior L1 最优模型导出、评估并画图：

~~~bash
CUDA_VISIBLE_DEVICES=3 .venv-gpu/bin/python scripts/report_act_5hz.py \
  --run outputs/act-shoes-v003-5hz --export checkpoints/act-3-5hz --device cuda
~~~

导出包含 policy.pt、5Hz metadata/config/normalization/split、evaluation.json、
REPORT.md、PNG/SVG 曲线与 loss CSV。报告对测试集比较保持当前位置基线，
同时给出下一步、2 秒 chunk 和有运动帧的误差。未包含实机抓取测试。
已存在的输出和导出目录不覆盖；复现请修改配置中的 output_dir 并换导出路径。

## 一次正式训练

### 五条示范的过拟合试验（第一版权重）

本次真实数据使用 `configs/train.shoes-v001.json`，输出 `outputs/act-shoes-v001`。
`overfit=true` 明确把所有成功 episode 用于训练，`split.json` 中 validation/test 为空，
评估和 `best/` 选择也使用训练集；这些数值只用于检查拟合，不代表未见场景效果。
默认 `overfit=false` 仍保留原来的 episode 留出流程。

`cache_frames=true` 会顺序解码每条 MP4 一次，核对帧数和时间戳，再按普通训练相同的
float32 RGB 缩放路径缓存输入帧，减少随机读取视频的开销。224×224 下每千帧约占
574 MiB 内存；原始 LeRobot 数据不改写。

```bash
cd /path/to/RoboShoes/ACT
CUDA_VISIBLE_DEVICES=0 .venv-gpu/bin/python -m nexarm_act train --config configs/train.shoes-v001.json
```

本次 `.venv-gpu` 使用匹配的 CUDA Torch/TorchVision，并通过 `.pth` 复用 `.venv`
中固定版本的 LeRobot 等依赖；保留两个目录。`initial_evaluation.json` 保存未训练模型
在训练集上的基线，`metrics.jsonl` 保存拟合过程，`best/policy.pt` 与同目录的
JSON 配置/归一化文件组成可加载的 checkpoint。

### 保留验证与测试集的训练

在 `configs/train.local.json` 写入本机真实路径。例如：

```json
{
  "dataset_root": "/absolute/path/datasets/nexarm_shoe",
  "repo_id": "local/nexarm_shoe",
  "output_dir": "/absolute/path/runs/act-shoe-001",
  "device": "cuda",
  "steps": 20000,
  "batch_size": 8,
  "chunk_size": 20,
  "n_action_steps": 1,
  "image_size": [224, 224],
  "pretrained_backbone_weights": null,
  "freeze_backbone": false,
  "validation_fraction": 0.1,
  "test_fraction": 0.1,
  "success_only": true,
  "seed": 42,
  "eval_every": 500,
  "save_every": 1000,
  "cpu_threads": 4
}
```

```bash
python -m nexarm_act.train --config configs/train.local.json
```

工程入口也可以调用 `train(TrainConfig.from_json(path))`。所有路径是普通 Python 参数；没有把数据路径拼成 shell 执行字符串。`chunk_size=20` 对应多少秒取决于**采集数据中的实际 fps**；不要把 10 Hz 数据当成 20 Hz。训练包装器不重采样或改写时间。

损失直接使用官方 `ACTPolicy.forward`：**归一化动作的 masked L1 + `kl_weight × KL`**，保留 CVAE 后验编码器、重参数采样和 padding mask。首版不是只做 MSE；也不另外给夹爪加未经定义的分类标签。梯度裁剪和 NaN/Inf 检查保护数值训练。

验证同时报告：

- `loss / l1_loss / kld_loss`：真正留出 episode 的官方 CVAE 目标；禁用 dropout、固定验证随机种子。
- `prior_l1`：部署方式 `z=0` 预测的归一化动作误差；用它选择 `best/`。

v0.3.3 在 eval 模式下不会产生 CVAE 后验参数，而 `forward` 的 CVAE loss 仍访问这些参数。因此验证包装器只开启 ACT 后验分支，在 `no_grad` 下关闭子模块 dropout，调用原始 loss，不改写其公式。同时单独跑 `predict_action_chunk`，衡量真正部署分支。官方 masked mean 包含补齐位置的零项，保持上游损失定义。

## 一步真实 ACT smoke

先用项目的 synthetic recording 流程生成至少 3 条短 episode（每条成功标记），只做接口验收。然后把上面的训练配置改成：

```json
{
  "dataset_root": "/absolute/path/synthetic_dataset",
  "repo_id": "local/act_smoke",
  "output_dir": "/tmp/nexarm-act-smoke",
  "device": "cpu",
  "steps": 1,
  "batch_size": 2,
  "chunk_size": 3,
  "image_size": [32, 32],
  "cpu_threads": 1,
  "eval_every": 1,
  "save_every": 1,
  "pretrained_backbone_weights": null,
  "architecture": {
    "dim_model": 32,
    "n_heads": 4,
    "dim_feedforward": 64,
    "n_encoder_layers": 1,
    "n_decoder_layers": 1,
    "latent_dim": 4,
    "n_vae_encoder_layers": 1,
    "dropout": 0.0
  }
}
```

这仍执行上游 ResNet18 + Transformer + CVAE 的实际前向、反向、留出验证和 checkpoint 保存，只是模型维度与数据缩小。不能以 mock loss 代替训练验证。

```bash
python -m nexarm_act.train --config /path/to/smoke.json
python -m unittest discover -s tests -p test_policy.py -v
```

没有安装 pipeline 额外依赖时，五项合同/分割测试照常运行，五项上游模型测试会明确 skip，不会假装成功。

本次实现验证使用 `torch 2.7.1+cpu / torchvision 0.22.1+cpu / LeRobot 0.3.3 / PyAV 14.2.0`：通过官方录制器生成 3 条、每条 5 帧的 64×64 合成视频；deep validation、一次真实 ACT 前反向、留出验证、checkpoint 加载和 `[3,6]` 推理均通过。继续恢复到第 2 步后，与相同 seed 从零连续训练 2 步的所有模型/归一化 tensor 逐项完全一致。模型输入缩放为 32×32；原始录制视频保持至少 64×64，以满足官方 AV1 编码器尺寸要求。这只是软件验收，不代表实际抓取效果。

`tests/test_policy.py` 已将上述录制→训练→恢复→连续训练一致性检查覆盖到 `cartesian_pose` 和 `servo_counts` 两种模式。实际原生 count 示例另保存在 `outputs/counts-smoke-dataset`（3 条×10 帧）、`outputs/counts-smoke-run`（真实 ACT 2 步，其中第 2 步由 checkpoint 恢复）、`outputs/counts-smoke-evaluation.json`（test episode 的 raw_count 误差与推理延迟）。全部是标记 `simulation_only=true` 的链路验收数据，不是抓鞋示范。

## checkpoint 与恢复

输出包括：

```text
metadata.json          采集动作语义、fps、原始 RGB shape、数据 SHA256
policy_config.json     网络结构与模型图像 shape
normalization.json     仅训练集统计
split.json             train/validation/test 的完整 episode id
train_config.json      本次训练参数
metrics.jsonl          训练与验证指标
policy.pt              模型 + 优化器 + 步数 + torch/CUDA/sampler RNG
best/                  按验证 prior_l1 选中的完整推理 checkpoint
result.json            完成本次训练的摘要
```

恢复配置中 `resume` 指向先前 checkpoint 目录，`steps` 是新的**总**步数，例如先训到 1000，继续到 2000 则填 2000。默认不覆盖非空新 run 目录。恢复保留网络结构、batch size、冻结设置和 episode split，并校验文件内容 SHA256 与归一化；补采数据后应启动新 run。

```json
{
  "dataset_root": "/same/dataset",
  "repo_id": "local/nexarm_shoe",
  "output_dir": "/same/run",
  "resume": "/same/run",
  "steps": 2000
}
```

实际恢复时其余网络参数须与原始配置一致，最简单的方法是复制原 `train_config.json`，仅修改 `resume` 和 `steps`。标准训练按步用已保存的随机采样器产生 batch，无 DataLoader 预取造成的隐藏进度；CPU 情况可逐步恢复相同采样序列。GPU kernel 的非确定性仍可能导致数值微差。

### 补采数据后的新一版微调

数据增加后不能绕过 `resume` 的数据 SHA256 检查。创建新的冻结数据副本、新的
`output_dir`，设置 `init_from` 指向上一版 checkpoint 目录，`resume=null`。
这会加载已有 ACT 网络和归一化参数，并重新建立优化器；`steps` 从 1 开始计本轮新增步数。
旧版所有训练 episode 必须仍属于新版训练集，防止将模型已经见过的示范算进验证或测试。
重新计算新版统计量会改变旧网络对应的物理输出，因此这里保留来源 checkpoint 的统计量，
且记录来源 SHA256、源训练编号、归一化继承与优化器重置标记。

当前鞋子第二版使用 `configs/train.shoes-v002.json`，训练数据固定在
`outputs/act-shoes-v002-data`，51 集按 41 / 5 / 5 集划分，旧版 0–4 集均保留在训练集。

```bash
CUDA_VISIBLE_DEVICES=3 .venv-gpu/bin/python -m nexarm_act train \
  --config configs/train.shoes-v002.json
CUDA_VISIBLE_DEVICES=3 .venv-gpu/bin/python scripts/report_act_v2.py \
  --run outputs/act-shoes-v002 --baseline checkpoints/act-1 \
  --export checkpoints/act-2 --device cuda
```

报告脚本只接受完成的留出训练，按验证最优导出推理权重；第一、二版在同一新测试集上
计算 raw_count MAE，并与保持当前位置基线比较。它不会改变旧 checkpoint 或原始数据。
输出含中文 `REPORT.md`、PNG / SVG 图、CSV 曲线、逐集测试误差及预测数组。
不要用第一版旧报告的训练集误差直接与第二版测试集误差比较。

## 推理接口

```python
from nexarm_act.policy import ACTInference

policy = ACTInference(
    "/path/to/run/best",
    device="cpu",
    expected_fps=10,                         # 用实际录制与执行频率
    expected_image_shape=(480, 640, 3),       # 用实际相机原始 RGB shape
    expected_control_mode="servo_counts",  # ESP-NOW 实际示教；笛卡尔则填 cartesian_pose
)
policy.reset()                               # 每条独立 rollout 开始时调用
actions = policy.propose({
    "observation.state": measured_state,    # float32 [6]，与 control_mode 一致
    "observation.images.front": rgb_uint8_hwc,
})                                           # float32 [K,6]，按 checkpoint units
```

`ACTInference` 同时检查 checkpoint 内归一化 buffer 与 `normalization.json` 一致，拒绝误拷贝混用的文件。CPU 推理默认限制为 4 个线程，可通过 `cpu_threads` 调整。

`propose()` 每次重新读取当前观察并预测一个完整 chunk，不执行硬件动作。控制循环决定只执行前 1 或少量步骤，再重新观察；不要无检查地播放一整个长 chunk。执行层仍须验证边界、步长、频率、反馈新鲜度和通信状态；仅笛卡尔路线使用 IK，原生 count 路线没有几何碰撞保证。元数据检查确保不会把关节角策略、不同夹爪编码或另一坐标系的 checkpoint 直接装上 NexArm。

验证 loss 不是抓鞋成功率。最终需要用未进入训练或模型选择的鞋子/位置，在实际机械臂上记录抓住、试提、保持与滑落结果；本工程的一步 smoke 和离线指标只证明软件链路可运行。
