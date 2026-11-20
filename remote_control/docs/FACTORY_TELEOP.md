> 历史协议/实现参考：目录拆分前的示例命令可能使用旧路径、相机或实验名。当前配置和运行入口见本组件 README.md。

# 原厂遥操作与旁路记录：备份检查结论

核对日期：2026-10-19；从臂 MAC：`68:09:47:7b:a0:54`。

当前优先方案是保留原厂的主臂 ESP-NOW → 从臂跟随功能，电脑只读取从臂反馈和 D455 图像。此前实现的 PC-gated 桥是另一种控制方案，不是训练 ACT 或使用 LeRobot v2.1 的必要条件。

## 备份检查

用户本地原始文件：`~/nexarm-act-backup-20261019/follower_flash_4mb.bin`。
服务器私有副本：`ACT/.hardware-backups/follower-6809477ba054/follower_flash_4mb.bin`。

- 大小：4,194,304 字节。
- SHA256：`1d9db4414793028305cd9c9bc078eef60702c8e102e6337daf08c2bfbe4e6ef1`，与最初备份输出一致。
- 分区表 MD5 有效；原程序位于 app0，偏移 `0x10000`，分区大小 `0x300000`。
- 提取出的程序通过 esptool 4.5.1 image_info 检查，Checksum 与 Validation Hash 均有效；这不代替实机功能验证。

程序中包含：

```text
Master stream
Slave following
[SyncTeach] Entered mode
[SyncTeach] Recording started
[SyncTeach] Saved %u frames to Flash
/sync_teach.bin
[SyncTeach] Playback started (%u frames)
[Config] ESP-NOW channel set to %d
```

这些信息与用户描述的原厂遥操作、示教录制功能吻合。字符串不能还原完整源代码，也不能证明具体按键流程、动作映射、文件格式或 USB 查询与遥操作能够并发。内置示教文件没有被证实包含图像或符合 LeRobot 格式。

`nex_arm/REMOTE_CONTROL.md` 已指出仓库 Nex_Arm(6)–(9) 演示入口与设备原有可用固件存在区别。在所检查的源代码中也未找到上述 SyncTeach 实现。因此不能把演示代码中的映射直接当作这份原厂程序的真实映射。

## 调整后的采集链路

```text
主臂 ──ESP-NOW──> 原厂从臂固件 ──> 舵机跟随
                       │ USB 查询反馈
                       ▼
D455 ──连续 RGB──> 本地电脑记录器 ──> LeRobot v2.1 ──> ACT
```

记录器只发状态查询，不申请运动授权、不转发主臂目标、不发送位置命令，退出时也不发送 soft_stop。停止记录不等于停止原厂遥操作，机械臂仍由原厂系统控制。此记录器不需要 PC-gated 路线的 max_step、max_tracking_error 或运动租约验收；自主策略执行的控制验证另行进行。

原 SDK `get_feedback()` 通过 command 11 读取反馈：前 12 字节为末端位姿；响应至少 24 字节时，后续 12 字节解码为六路原始 count。历史链路已成功读取原固件位姿，尚未验证主臂持续控制时能否并发返回完整六路反馈。反馈只有位姿时，不可填零、用 IK 估算或冒充实测 count。

## BC 标签

如果不能读出实际控制目标，可由未来实测位置构造代理动作标签：

```text
observation.images.front = RGB_t
observation.state        = q_t
action                   = q_(t+h)
```

这里 action 是未来实测目标，不是原厂实际发送的命令。h 需明确配置，先从一帧评估；记录真实时间间隔，丢弃每集末尾无法配对的 h 帧，禁止跨 episode 配对。这条学习路线会受到跟踪延迟、采样频率和夹爪接触的影响，需实际评测。

保留 LeRobot v2.1 格式，附加标签来源、h、真实时间间隔、相机帧号和查询起止时间。此类数据与实际命令标签分开建库；现有恢复采集与训练合同需显式支持新语义，不能直接套用旧 provenance。

## 当前状态与下一步

1. 备份检查完成，本轮未刷写硬件。
2. 此前成功的原生桥响应说明当前从臂运行新增 NexArmActBridge；它缓存主臂数据，不会自动原厂跟随。仅启动记录脚本无法恢复原厂遥操作。
3. 下一步先准备并执行原厂程序恢复。优先考虑从验证过的备份恢复 app0，保留其它分区。新程序运行可能改变过 NVS，恢复 app 不保证所有设置自动恢复。
4. 恢复后确认原厂遥操作，再验证静止和跟随期间的六路反馈、读取频率及是否影响跟随；初始以 5 Hz 查询评估。
5. 恢复工具、终端旁路记录器、未来状态标签转换与 LeRobot v2.1 导出已实现，见[本地启动步骤](FACTORY_COLLECTION.md)。并发读取通过后，采短集检查时间对应。

现有 `local_collection.sh record` 和 `espnow.local.json` 对应 PC-gated 桥，不能直接用于原厂旁路记录。新入口为 `factory_collection.sh` 与独立的 `factory.local.json`；恢复需在本地执行，软件实现不代表实机已恢复或已验证并发反馈。
