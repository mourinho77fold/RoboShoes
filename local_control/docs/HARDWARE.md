> 历史协议/实现参考：目录拆分前的示例命令可能使用旧路径、相机或实验名。当前配置和运行入口见本组件 README.md。

# NexArm 硬件与遥操作接入

**2026-10-19 更新：核验原厂备份后，当前优先方案改为保留原厂 ESP-NOW 遥操作，电脑旁路记录从臂与相机，见[原厂恢复与终端记录](FACTORY_COLLECTION.md)。** 下文描述已实现的 PC-gated 控制路线；其控制验收要求不适用于只读旁路记录。旁路入口已实现，仍需现场恢复原厂程序并验证并发反馈。

原生桥、PC适配、采集动作源、安全执行器和协议测试均已实现；ESP32 Arduino core2.0.17 + ArduinoJson6.21.5 的真实目标编译通过。详见 [固件接入及协议](../firmware/README.md)、[目标编译证据](../firmware/validation/esp32-2.0.17-build.json) 和 [复现命令](../firmware/validation/BUILD.md)。本次没有烧写固件，没有打开/连接/移动真实机械臂，也没有启动真实相机；接线、主臂无线包、AT32反馈、速度单位和安全边界仍须现场验收。

2026-10-19 已核验从臂 `68:09:47:7b:a0:54` 的完整备份，并生成仅替换现有 app0 的设备专用安装包；最新构建见 [设备记录](../firmware/validation/device-6809477ba054-build.json)，本地安装和被动主臂发现见 [现场流程](LOCAL_COLLECTION.md#4-现场固件与配置验收)。被动发现不需要控制授权或舵机动力，候选身份仍由现场确认；服务器构建并不意味着已经刷入实物。

## 1. 已实现的 PC-gated ESP-NOW raw-count 路线

    主臂遥操作 → ESP-NOW packet(seq + int16 pos[6])
                    ↓
    从臂ESP32：主从count映射 → 仅缓存目标，不直接写舵机
                    ↓ USB 115200 JSONL
    PC：RGB + 从臂实测counts + 主臂mapped目标快照
                    ↓ CountsSafeExecutor + COMMAND(snapshot token)
    从臂ESP32：再次检查token/新鲜度/限位/步长/lease
                    ↓ sync_write_pos_speed
    从臂执行；ACK返回实际发送counts，不表示已经到位

实现位于 [espnow.py](../src/nexarm_act/espnow.py) 和 [NexArmActBridge固件](../firmware/NexArmActBridge/NexArmActBridge.ino)。使用 [espnow.example.json](../configs/espnow.example.json)：control_mode=servo_counts、robot.backend=espnow_serial。null限位和leader_mac必须由现场信息替换，validated_on_hardware初始为false。

| 项目 | 定义 |
|---|---|
| observation.state | 从臂AT32 command11响应中的六个当前servo count |
| action | 主臂无线位置经原主从映射后、PC实际发送的六个从臂目标count |
| 六维顺序 | servo_1_count … servo_6_count，按原舵机id1..6 |
| 单位 | raw position count；不是degree、夹爪宽度或百分比 |
| 视觉 | RealSense uint8 HWC RGB |
| 动作/状态同为6维 | 空间相同，语义分别为目标与反馈，不能互相代替 |

采集 action 是真实主臂产生并被实际发送的目标，绝不以从臂 measured state 代替。ACT预测可以是浮点count提案；CountsSafeExecutor先检查原提案边界，再round到整数并复查，审计保留requested_action和sent_action。无线专家标签、固件输入和ACK仍要求整数。

EspNowLeaderSource与从臂共用一个USB适配器，不需要主臂USB或主臂笛卡尔反馈。source将选中的mapped target和snapshot token固定；随后executor再次读取反馈不会覆盖该token。固件缓存16个快照，COMMAND必须匹配选中快照的精确counts和session，并在新鲜度上限内消费一次；较新的无线包不应让旧动作错误绑定到新目标。

启动、RELEASE和watchdog均为observe，仅允许查询，不发位置命令。TAKE_CONTROL只授权gated或auto，不移动；模式切换需先RELEASE。gated用于真实主臂示范，auto用于策略执行；无线回调在任意模式都只缓存，从而避免无线直驱和PC策略双writer。成功COMMAND延长固件lease，READ不保活。CLI每episode开始重新授权，保存/丢弃后释放。断连/超时不重试运动；结果未知需人工检查。

## 2. 原仓库检查结果与新增固件的关系

以下描述是**原始 nex_arm 代码的现状和新增路线的依据**，并非本项目未实现原生桥。

[Nex_Arm(9)/EspNow_Ctrl.h](../../nex_arm/Nex_Arm(9)/EspNow_Ctrl.h) 定义 ArmPacket_t：uint32 seq 加 int16 pos[6]。相应 cpp 原同步路径直接调用servo.sync_write_pos_speed，使用：

- id2：clamp(4096 - master_count, 0, 4096)。
- id6：clamp(2833 + (master_count - 2048) * 4, 1195, 2833)。
- 其他id：原count直接使用。

这是原始count映射，不能当作笛卡尔scale/offset或degree映射。新增固件复用这套映射，但将目标缓存和舵机写入分开：只有通过PC-gated/auto协议检查后才写入。原代码虽然保存last_target_pos、has_target_data，原USB协议/SDK/bridge没有将带seq/时间信息的专家目标流提供给PC；只轮询从臂反馈不能恢复实际专家命令。因此增加了本项目独立JSONL桥。

[原 Nex_Arm(9) 启动代码](../../nex_arm/Nex_Arm(9)/system_task_handle.cpp) 是读取演示：Serial.begin(115200)，AT32总线Serial1 1 Mbps；loop泵反馈、显示和CUR/FK按钮。它未初始化PC透明桥或启动espnow_ctrl。保留ESP-NOW/usb_ctrl类不等于原入口启用了它们，必须确认设备上实际烧录版本。

新增 [firmware/stage.py](../firmware/stage.py) 将原HX_30HM/CommProtocol驱动复制到隔离sketch，并生成来源SHA256清单；不修改原nex_arm目录。新增sketch替代原demo入口，其USB为115200 ASCII JSONL，AT32侧仍为TX16/RX17、1 Mbps。它与旧SDK的1 Mbps二进制PC端口是不同接口，不能混用适配器。

已经完成真实ESP32目标编译，不代表设备已安装该固件。现场仍需备份原固件，由负责人按实际板型编译烧写并验收。项目不自动烧写，也不把原端口当作新协议端口试发运动。

## 3. 原生count执行保护与时序语义

CountsSafeExecutor默认禁用运动，真实硬件还要求已标记现场校准的边界。启用后检查finite/6维、count范围、量化前后边界、相对当前反馈及上一目标的max_step、跟踪误差、反馈请求耗时和命令deadline；然后通过EspNowArmAdapter发送一次。固件再次检查授权lease、目标快照年龄、反馈年龄、count边界和步长。

**原生count路线不做笛卡尔IK**，这些检查只限制count跳变，不保证末端工作区、碰撞、自碰或夹持力安全。协议允许范围[0,4096]不是现场安全范围；example限位保留null，必须更紧且经过实测。AT32若不返回完整六count的新反馈，READ明确失败，不能由pose推算或返回旧缓存伪装成功。

原sync_write_pos_speed只有位置和speed字段，没有duration到位接口。固件使用明确、经过验收的非零固定speed，duration_ms仅为循环调度/审计注记，ACK明确motion_complete=false。配置speed_counts_per_s的实际物理单位必须对真实舵机/下位机核实；若不是counts/s，需要修正命名与标定。不能因为策略5 Hz、duration=200 ms就宣称每个动作200 ms到位。采集与部署应保持相同已验证的速度和频率语义。

PC deadline检查与USB/固件实际写入之间仍存在通信延迟；固件有自己的target/feedback age及lease限制，但并未将主机monotonic时钟当作设备时钟，不能宣称硬实时TTL。审计记录本地source/read/send时间、selected_snapshot、无线seq/age、feedback seq/age和ACK，发现发送超时也不能撤回已发运动。

频率从5 Hz实测：每循环包含相机、观测反馈、专家目标查询、执行前反馈和串口通信；不能承诺20 Hz。doctor的只读p95不包括完整控制循环。若完整循环超时，应降频并重新采集，不能仅修改meta.fps掩盖延迟。

## 4. RealSense 与 roboshoes

已查阅 [roboshoes/live_camera.py](../../roboshoes/roboshoes/live_camera.py)、[camera_client.py](../../roboshoes/roboshoes/camera_client.py) 和 [nex_arm/realsense_capture.py](../../nex_arm/realsense_capture.py)。roboshoes snapshot是短时启动RGB-D、配对并绑定只读pose；每个策略时间步不能重新建立流。本项目RealSenseCamera使用持久RGB-only流：

- camera.serial必须明确；rgb8输出uint8 [H,W,3] RGB。
- import/构造不枚举设备；start才启动，close释放pipeline。
- 每次读取丢弃基准帧，再要求新的frame_number，减少串口请求期间的积压。
- image_received_monotonic_s是本机收到时间；device_timestamp_ms/domain单独保存，不能直接与机器人或网络时钟相减。
- ObservationReader先取新图像再读取从臂反馈，记录请求/响应时间；超过max_pair_skew_s拒绝，不宣称硬件同步。
- RGB即可训练当前ACT；深度、分割和相机外参不是隐含前提。新增相机应先升级schema和版本。

运行前停止roboshoes camera-service、realsense-viewer及竞争writer。ACT的Linux advisory lock只约束遵守相同约定的本机进程，不能拦截旧CLI、第三方相机程序或跨主机客户端。

## 5. 备选：原SDK笛卡尔接口

本节只适用于control_mode=cartesian_pose、robot.backend=serial/remote，**不是主臂只有ESP-NOW时的首选路线**。原SDK正常运动接口是笛卡尔绝对目标：

| 顺序 | 字段 | 单位 |
|---|---|---|
| 0–2 | x,y,z | mm |
| 3 | pitch | degree，wire按0.1 degree |
| 4 | roll | degree，wire按整数 |
| 5 | claw | degree控制量；不是宽度、百分比或夹持力 |

observation.state为get_feedback().pose，即controller-reported Cartesian pose；action为映射/检查/SDK量化后实际发送到move_pose的目标。两者都不是关节角。ControllerFeedback的servo_positions只作raw_counts诊断，不进行counts→degrees猜测。源码和包本身不能证明控制器pose具备独立标定编码器的准确度或硬件采样时钟。

依据：[SDK](../../nex_arm/nexarm_sdk.py)、[HTTP客户端](../../nex_arm/nexarm_remote.py)、[串口桥](../../nex_arm/nexarm_bridge.py)、[封包](../../nex_arm/Nex_Arm(9)/Robot_Arm.cpp)。SDK将x/y/z/roll/claw round为整数，pitch round为0.1 degree；hardware.quantize_action复制该规则。duration仍不在六维动作向量中，采集和部署必须保持相同控制语义。

LeaderPoseSource仅在主臂另有真实USB pose反馈时可用：follower_target=leader_pose*scale+offset。需要两套独立设备/串口，逐轴变换验收，主臂力矩模式由已验证硬件自行提供。软件不关闭力矩、不假定可拖动；复杂轴旋转不能用逐轴scale/offset代替。硬件例中的scale/offset保留null，不能未经标定填默认1/0。该备选必须关闭原ESP-NOW直驱及其他writer。

KeyboardCommandSource提供笛卡尔手工示范；a/d=x、s/w=y、f/r=z、j/l=pitch、k/i=roll、u/o=claw，重新使能时reclutch到当前反馈。JsonlCommandSource按循环读取明确目标，并不按文件时间回放，也不证明这些命令来自物理主臂。它们不能用来给原生ESP-NOW真机录制伪造标签；CLI对原生硬件要求source=espnow。

Cartesian SafeExecutor检查边界、max-step、跟踪误差及新鲜度，还调用控制器IK并在IK后复查deadline，最终move_pose(wait=False)发送一次。SDK内部还会再次求IK，因此最终deadline与wire send之间隔着同步请求，不提供硬实时保证。read/IK查询可能自身重试并拖慢周期，运动不自动重试。SafeExecutor.close仅关闭接口，不reset/open/soft_stop；SDK soft_stop本身是一次运动请求，不是硬急停。

两种模式的dataset、checkpoint和部署control_mode必须相符；即使向量长度均为6，也不能把count模型送给pose SDK。

## 6. 上机前验收顺序

1. 使用servo_counts mock完成v2.1采集、深度验证、ACT训练和shadow rollout；合成图只验证软件闭环，不评价抓鞋能力。
2. 核实实际主臂MAC/channel/16-byte packet、从臂板型和TX16/RX17 AT32接线；备份并部署隔离bridge，不刷主臂，不自动扫描第一个端口。
3. 只读doctor验证新JSONL协议、AT32完整新counts、RGB通道/帧号/age，无初始运动；确认主臂移动后mapped target确实变化而feedback与target独立。
4. 关闭竞争writer，验证夹爪适配鞋子、物理急停/限位和线缆，实测六轴count边界、max-step、速度单位、claw方向及主从映射，记录calibration_id/设备编号/安装信息。
5. 空载低速验证gated exact-token写入、重放/旧seq拒绝、MAC隔离和lease失效不接受COMMAND，再将validated_on_hardware=true。授权本身不应移动。
6. 用真实主臂短episode采pilot，回看requested/sent action、selected_snapshot、ACK、feedback、RGB和时间对齐；采约20条后再扩大成功/恢复示范。
7. 首次自主执行从shadow、短步、低速开始，人工看护。Space+软件lease不是物理hold-to-run；失效后仅停止新命令，最后已发目标可能继续运动。RELEASE/watchdog不reset/open，也不保证立刻停车。

目标编译、host测试和mock闭环不等于上述现场验收完成。固件尚未刷写、未标定、未采真实鞋子数据时，不会声称机械臂已经能自主抓鞋。
