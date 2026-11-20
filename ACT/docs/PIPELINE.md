> 历史协议/实现参考：目录拆分前的示例命令可能使用旧路径、相机或实验名。当前配置和运行入口见本组件 README.md。

# 从零开始的抓鞋 ACT 流程

## 任务边界

先做同一只鞋、固定桌面、一个可夹部位、可控位置/朝向，目标为接近、闭爪、试提和保持。现场可以约定“离开桌面约 30 mm 并保持 3 秒”为成功，用人工/外部尺标确认；raw count 未标定不能推算毫米。先证明人类用当前机械臂和夹爪能稳定抓住，再采数据。

## 当前硬件路径

主臂只有 ESP-NOW，因此使用新增从臂桥和六路原始 count，不要求 USB 主臂接口：

~~~text
主臂 packet(seq, pos[6]) → ESP-NOW → 从臂 ESP32 缓存目标
                                           ↓ USB READ + token
持续 RGB + 从臂实测 count → 观察 → 选定专家目标 → PC 保护
                                           ↓ COMMAND(token, exact counts)
                                固件复核 → 单次驱动 → ACK
                                           ↓
                        observation + sent_action → LeRobot v2.1
                                           ↓
服务器：审核 → episode split → train-only stats → 官方 ACT
                                           ↓ checkpoint
本地：新观察 → ACT chunk[K,6] → 第一动作 → 相同保护器 → auto COMMAND
~~~

桥取代原无线直驱入口，回调永不直接写舵机，避免两个 writer。state 是从臂实测 count，action 是主臂映射后实际提交的绝对目标 count。保留原 id2 反向和 id6 夹爪映射，不换算角度、不假设第七路夹爪。固件必须实机验收；更新 Python 不会让旧固件自动具备桥协议。

旧 SDK 的 x/y/z/pitch/roll/claw 为另一套 mm/deg 合同，无独立 yaw，保留为备用，不能与 count 模式混用。

## 实施顺序

1. **软件验收**：一键 smoke 验证官方写入、ACT 训练与推理，合成数据只验接口。
2. **桥接入**：核对板卡、接线和 AT32 六路反馈，备份并由现场人员烧写从臂；保留主臂。
3. **只读**：doctor 检查 count、RGB、序列号、帧号、延迟，不写位置。
4. **校准**：空载低速测方向、限位、步长、夹爪和速度；设置物理急停和台面/连杆禁入区。
5. **pilot**：可先采约 20 条短集，审核图像、state/action、seq/token、ACK、实际周期和人工结果；数量只是实验起点。
6. **扩大**：可从约 100 条审核成功示范起步，覆盖计划摆位，按验证效果补采；普通失败不自动作为正确监督。
7. **划分**：以完整 episode 划分 train/validation/test；跨鞋按 shoe_id 留出，跨天按 session 留出，随机 episode 留出不证明跨鞋泛化。
8. **训练**：train-only 归一化，官方 masked L1 + KL，validation prior_l1 选 best，保留 test。
9. **离线/shadow**：看 raw_count 误差、延迟、拒绝情况，shadow 不证明闭环稳定。
10. **短步上机**：看护下高净空小动作 → 接近 → 接触 → 试提，每步重观测，全部审计。
11. **独立评测**：例如 30 次未参与训练/选模摆位，统计成功/总数、滑落、对准、闭爪、超时、接管。
12. **补采**：针对偏差状态采专家恢复，建立新数据/训练版本，不改 meta.fps 掩盖延迟。

roboshoes checkerboard 照片和 physical_valid=false 旧记录只用于理解接口，不转成抓鞋 BC 标签。

## 模型与时序

正式起点 5 Hz、K=10（预测 2 秒）、模型图像 224×224，录制保留原相机分辨率。官方 ResNet18 + Transformer + CVAE，推理 z=0，默认随机初始化、不下载权重。显式 ImageNet 初始化须记录来源。

当前每次只执行 chunk[0] 再重预测，未实现论文时间集成。没有语言/奖励，LeRobot task 字符串只存元信息，不进网络。本地测完整周期，训练可远程，推理先本地。相机/串口/固件非硬实时；频率/安装变化后重新验收，必要时重采。

## 实际边界

PC/固件检查编码、范围、步长、新鲜度、lease、seq/token；异常不重试。固定 token 不被中间反馈覆盖。独立审计保留首帧失败和迟到 ACK，不把未知提交写成功训练帧。

原生控制是位置+固定非零速度；speed 字段实际单位须测量，duration_ms 仅作调度注记，不保证按时到位。RELEASE/lease 只禁止后续写入，已发动作不撤回/硬停。count 范围不保证笛卡尔工作区/全臂无碰撞；没有夹持力或持鞋检测。RGB ACT 不要求外参，但安装、桌面、线缆仍需验收。
