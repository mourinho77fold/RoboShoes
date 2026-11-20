> 历史协议/实现参考：目录拆分前的示例命令可能使用旧路径、相机或实验名。当前配置和运行入口见本组件 README.md。

# 代码依据

上游固定兼容版本：LeRobot 0.3.3，commit
`b883328e6c95681ca90a18b102e4ae5e1f91e2bf`，数据CODEBASE_VERSION v2.1。

- https://github.com/huggingface/lerobot/blob/v0.3.3/src/lerobot/datasets/lerobot_dataset.py
- https://github.com/huggingface/lerobot/blob/v0.3.3/src/lerobot/datasets/video_utils.py
- https://github.com/huggingface/lerobot/blob/v0.3.3/src/lerobot/policies/act/configuration_act.py
- https://github.com/huggingface/lerobot/blob/v0.3.3/src/lerobot/policies/act/modeling_act.py
- https://roboticsproceedings.org/rss19/p016.html

本地主要依据（2026-10-17查阅）：

- `../../nex_arm/nexarm_sdk.py`、`nexarm_remote.py`、`nexarm_bridge.py`及测试：封包/单位、反馈、IK和未知结果不重试。
- `../../nex_arm/Nex_Arm(9)/EspNow_Ctrl.*`：主臂count→从臂count同步映射；没有PC专家目标遥测。
- `../../nex_arm/Nex_Arm(9)/system_task_handle.cpp`、`Robot_Arm.*`、`usb_ctrl.*`：当前入口和通信路由。
- `../../nex_arm/NEXARM_PYTHON_SDK.md`、`REMOTE_CONTROL.md`、`REALSENSE_CAMERA.md`。
- `../../roboshoes/roboshoes/live_camera.py`、`camera_client.py`、`snapshot.py`：相机/状态绑定和时间域。
- `../../roboshoes/roboshoes/executor.py`、`planner.py`、`contracts.py`：现有执行器仅模拟，不冒充真机。
- `../../roboshoes/docs/calibration_motion.md`、`FIRST_GRASP.md`、`LOCAL_LINK.md`。
- `../../roboshoes/VLA-PLAN/*`：沿用数据审计/单写入者原则；ACT有servo_counts与cartesian_pose两套明确分开的六维绝对动作schema，不混用π0.5的delta schema。
- `../../roboshoes/runs/checkerboard-20261015/report.json`与`checkerboard-20261017-*/session.json`：真实标定采样与精度/挂载未验证限制。

旧日志和checkerboard样本只用于理解接口/限制，不转写成抓鞋BC示范。

新增原生桥与验证：`../firmware/NexArmActBridge/`、`../firmware/validation/`。复用的五个原驱动及其 SHA256 在隔离工程 SOURCE_MANIFEST.json 中记录；从臂桥不修改原源码。
