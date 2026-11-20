# 服务端合同与待联调项

## 运行拓扑

客户端安装 nexarm/pi05 的小型依赖即可。GPU 服务器安装 OpenPI 与权重、加载适合 NexArm 的训练配置，运行 OpenPI WebsocketPolicyServer。服务端需先发 metadata（二进制 MessagePack dict），此后每次收到观测 dict 返回一次包含 actions 的 dict。

在已安装 OpenPI、已有 NexArm 训练配置的 GPU 服务器上，官方启动形式为：

~~~bash
# 在 openpi 仓库根目录执行；下面两个值要替换成真实配置名和 checkpoint
uv run scripts/serve_policy.py --port 8000 policy:checkpoint \
  --policy.config YOUR_REGISTERED_NEXARM_TRAIN_CONFIG \
  --policy.dir /absolute/path/to/your/nexarm_checkpoint
~~~

YOUR_REGISTERED_NEXARM_TRAIN_CONFIG 是占位符，不是已经存在的 OpenPI 内置配置。这个客户端没有在 GPU 服务器上创建/训练模型。服务端应复用训练时的 input/output transforms 和 normalization，输出已经恢复到约定物理单位/原始 count 的 actions。不要选 ALOHA / DROID / LIBERO 默认 checkpoint 后假设它兼容 NexArm。

## 客户端字段映射

所有路径写作字符串数组，数组中的单个字符串保留字面量：

| 配置 | 产生的字典 |
|---|---|
| state_path: ["observation/state"] | {"observation/state": state} |
| state_path: ["state"] | {"state": state} |
| observation_path: ["images", "front"] | {"images": {"front": rgb}} |
| prompt_path: ["prompt"] | {"prompt": text} |
| action_path: ["actions"] | 从响应顶层 actions 读取 [T, D] |

状态转换先选择顺序，再按元素应用 scale/offset：

~~~python
policy_state = robot_state[state_indices] * state_scale + state_offset
selected_action = server_actions[:, action_indices]
robot_action = selected_action * action_scale + action_offset
~~~

action_indices 按机器人固定六维顺序填写；action_dim 要与服务器实际响应维数完全相同。不允许悄悄丢掉多余维度。若服务器输出 32D 填充，必须显式 action_dim=32 和正确的六个索引。仅支持 state 的六维排列与线性单位转换；需要不同状态定义（如额外关节角）时，应先提供真实的标定/状态适配器，不能自动补零充当实测。

action_mode=absolute：转换后即目标。action_mode=delta 时：

- delta_reference=observation：每个 chunk 行的位移都相对于生成该 chunk 的原始观测状态。
- delta_reference=previous_target：按 chunk 内顺序累计增量，再加原始观测状态。

这些只是客户端定义，必须匹配 checkpoint 的实际语义。state/action 归一化原则上在 OpenPI 服务端按训练 stats 处理，客户端 scale/offset 默认是恒等，只用于明确的单位/顺序转换。米到 mm、弧度到度可以配置，但 count 到关节角不能靠猜测比例实现。

## 图像与 prompt

相机输出 uint8 HWC RGB。resize=[224,224] 使用等比缩放加黑边，layout 可设 HWC / CHW。每台实体相机对应 cameras 中一个条目，并给唯一 observation_path；不会把前视图复制成腕视图。若 checkpoint 的输入 transform 需要缺失相机的零填充和 image_mask，这应由其训练时相同的 transform 处理。

prompt 是每次推理随观测发送的原始任务字符串，支持中文。动作能力仍取决于模型训练，prompt 本身不能建立新机器人控制语义。

## 可选 metadata

官方服务端可发送任意 metadata。建议在 TrainConfig.policy_metadata 增加：

~~~python
{
    "nexarm_contract": {
        "control_mode": "cartesian_pose",  # 或 servo_counts
        "action_dim": 6,
        "action_mode": "absolute"
    }
}
~~~

若存在 nexarm_contract，客户端会核对三个字段并在不匹配时拒绝运行。未声明时允许 shadow 联调，但真机执行仍需本地 model.contract_confirmed=true，表示已经人工核对完整合同。此 metadata 只做基本一致性检查，不代替校准或 checkpoint 能力验证。

## 联调时需要的信息

1. pi 服务 IP、端口、是否为 OpenPI WebSocket、是否走 SSH / TLS / API key 网关。
2. checkpoint 和训练配置名称，实际输入示例、返回动作示例。
3. 训练数据 state/action 的定义、单位、顺序，absolute / delta 和控制频率。
4. 相机视角数量、键名、尺寸/布局，是否有真实腕部相机。
5. NexArm 当前固件/控制路径与实测限位、单步最大变化、跟踪误差。

IP/端口与模型合同确认后，先 doctor --policy，再 shadow，最后短步 execute。无需修改 pipeline 核心才能更换地址。

## 上游参考（2026-10-29 核对）

~~~text
https://github.com/Physical-Intelligence/openpi
https://github.com/Physical-Intelligence/openpi/blob/main/packages/openpi-client/src/openpi_client/websocket_client_policy.py
https://github.com/Physical-Intelligence/openpi/blob/main/packages/openpi-client/src/openpi_client/msgpack_numpy.py
https://github.com/Physical-Intelligence/openpi/blob/main/packages/openpi-client/src/openpi_client/image_tools.py
https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/serving/websocket_policy_server.py
https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/policies/policy_config.py
https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/policies/libero_policy.py
https://github.com/Physical-Intelligence/openpi/blob/main/scripts/serve_policy.py
~~~
