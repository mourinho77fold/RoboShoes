> 历史协议/实现参考：目录拆分前的示例命令可能使用旧路径、相机或实验名。当前配置和运行入口见本组件 README.md。

> 2026-11-07：当前采集已原地改为D455第三视角+D435IF腕部，双路5Hz新目录。以[SERVER_COLLECTION.md](SERVER_COLLECTION.md)为准；本文单视角数据及训练/部署说明为历史记录。

# 原厂遥操作：终端交互记录

如果希望**在服务器终端按键，数据直接保存到服务器**，使用[本地连接、服务器采集](SERVER_COLLECTION.md)。该入口复用 RoboShoes 一键 SSH 链路；本文其余命令默认在连接 USB 的本地电脑运行。

在从臂 USB 和 D455 实际连接的 Ubuntu（liuyutongbook）运行。主臂继续通过原厂 ESP-NOW 控制从臂；记录器只查询六路从臂位置、采集 RGB，写 LeRobot v2.1。

软件入口已实现并可用模拟设备验证；原厂恢复与并发 USB 读取仍需本地执行和验证，服务器无法代替现场确认。

软件验证：真实 PTY 终端按键模拟完成了 3 集成功、1 集失败、1 集未知结果及一次丢弃；官方 LeRobot v2.1 深验和两步官方 ACT 训练通过，训练产物保留了未来实测位置的标签来源。此验证没有访问真实硬件，不代表抓鞋成功率。复现脚本：`scripts/smoke_factory_terminal.py`。

## 下载与环境

本地执行，解压到新目录，不覆盖原先配置或数据：

```bash
scp robot@YOUR_SERVER:/path/to/RoboShoes/ACT/dist/nexarm-act-factory-v1.tar.gz ~/
tar -xzf ~/nexarm-act-factory-v1.tar.gz -C ~
cd ~/nexarm-act-factory-v1
bash tools/factory_collection.sh init
```

脚本自动复用已安装的 `~/nexarm-act-local-v1/.venv`，不重新下载依赖，也不修改旧项目。源码路径由脚本显式指定；不依赖旧环境里 editable install 指向哪个目录。可用 `ACT_VENV=/path/to/.venv` 覆盖。SDK 已随包提供，无须复制 `~/nex_arm`。

`configs/factory.local.json` 为独立配置，预填当前已知的从臂 by-id 与 D455 序列号。核对设备仍一致。此配置使用 **1 Mbps 二进制原厂协议**，不是新增桥的 115200 JSONL。

## 恢复原厂程序（本设备已安装新增桥时需要）

支撑从臂、断开舵机动力，仅保留 USB 逻辑供电。关闭旧 link、串口监视器和相机占用程序。恢复会打开串口和复位芯片，原厂固件启动行为由原厂决定。

```bash
# 默认只离线检查本地原始备份，不打开串口
bash tools/factory_collection.sh restore

# 核验设备与保留分区，只写原厂 app0，再读回校验
bash tools/factory_collection.sh restore --write
```

默认备份路径为 `~/nexarm-act-backup-20261019/follower_flash_4mb.bin`，可用 `--backup /path/to/file` 指定。恢复工具只支持核验过的 MAC `68:09:47:7b:a0:54` 和完整备份 SHA256，拒绝未知当前程序。不开启 erase-all，不写 NVS、SPIFFS、bootloader 或分区表。

写入/校验失败时保持舵机动力断开并保留输出。成功后仍停在下载模式；保持动力断开，按 EN/RESET 或重新插拔 USB，启动原厂程序。恢复 app 不保证原厂模式/信道等 NVS 设置自动恢复；必要时按原厂方法重新进入已有的遥操作模式。

## 只读验证

### 当前设备的启动顺序（2026-10-20 现场发现）

操作者进一步确认：从臂在连接电脑 USB 时重启会出现第 2 路不跟随；不接 USB 重启、之后再插 USB 时摇操正常。因此当前优先检查 USB 接入启动时序与原厂初始化的交互，不能根据此前现象判定舵机损坏。尚未确认这个顺序下持续查询和采集也正常。

当前实机验证按以下顺序：退出所有串口程序，支撑从臂并拔掉 USB；按原有方式启动机械臂和原厂摇操，确认各关节跟随；再插 USB，保持机械臂与主臂运行，不重启、不按 EN；然后运行下面的不带相机查询。若没有影响跟随，再进行带相机验证和终端采集。每次新程序打开串口仍可能触发复位，必须观察六路实际跟随，不能把启动顺序当成已验证的软件修复。

```bash
bash tools/factory_collection.sh doctor --samples 50 --live
```

若查询过程中再次异常，立即退出查询并保留输出；随后按上述顺序恢复正常摇操。需要继续区分端口打开、控制线复位和 command 11 查询的影响，不直接增加力矩或重写配置。

首次仍保持舵机动力断开，确认完整六路反馈：

```bash
bash tools/factory_collection.sh doctor --samples 10
```

通过后，在现场确认可正常操作的条件下恢复原厂遥操作；轻缓移动主臂，同时执行：

```bash
bash tools/factory_collection.sh doctor --camera --samples 50 \
  --preview-file outputs/factory-preview.png
```

确认从臂仍正常跟随、count 随运动变化、画面清楚。`count_range_in_test` 只显示测试期间变化量，不能自动证明从臂跟随正确或六个关节全部健康。相机和反馈没有硬件同步；输出 p95 为读取耗时，不含写盘。若查询超时、缺六路反馈或影响跟随，先保留输出诊断，不使用旧桥的命令混发。

### 某个关节不跟随时

先暂停正式数据采集。汇总中的零变化只说明这个反馈通道在本次测试中没有变化，不能直接判定电机、主臂编码器或固件哪一个故障。数字顺序为协议中的 servo_1 … servo_6，并非已经逐个实物标定的关节名称。

先退出所有串口程序，用原厂方法重新进入遥操作模式，观察不运行查询时该关节是否跟随。打开 USB 可能复位，因此退出 doctor 后仍不跟随并不单独排除复位后的模式或状态变化。

若不运行查询时仍异常，保持现有固件，先在可正常操作的位置缓慢、小幅向两个方向移动对应的主臂关节，其他关节尽量保持静止。不要强推从臂或在顶住、异响时继续。然后做不带相机的只读测试：

```bash
bash tools/factory_collection.sh doctor --samples 100 --live \
  --trace-file outputs/joint-check-01.jsonl
```

`--live` 逐次显示六路 count；JSONL 保留查询起止时间与原始响应。`minimum_counts_in_test`、`maximum_counts_in_test` 和 `unchanged_feedback_channels` 帮助定位通道；即使有有效响应，仍不保证控制器内部该路编码器采样是新数据。文件逐行 flush，后续失败时已有行仍保留；同名文件拒绝覆盖。

当前记录器没有运动或限位设置接口，`factory.local.json` 也不采用旧 PC-gated 的 safety 配置。不要通过扩大旧配置限位、交换通道、重刷桥、全片擦除或重置舵机零位来尝试修复未定位的问题。原厂程序与仓库演示代码并非已证明相同的构建，演示代码中的第 2 路反向映射只能作线索，不能直接套作修复。

如果重新进入原厂模式后正常，而运行查询时异常，需要检查查询/复位与原厂控制的交互；如果始终不跟随，则还需区分主臂该路输入、原厂目标映射、从臂驱动/反馈与机械状态，当前 USB 状态接口不提供足够信息直接判定。保留实物观察与 trace，再决定下一步诊断。

### 原来能跟随，恢复程序后出现单关节异常

2026-10-20 现场反馈：第 2 路手动移动时 count 会变化，替换固件之前该关节确定能跟随。这证明该路反馈能响应实际位移，不能证明驱动、主臂输入或原厂映射正常。

已复查新增桥：setup 仅初始化串口，observe 的读取/发现路径不调用舵机 ID、零位、模式或力矩设置；原厂恢复工具只写 app0 并校验，不恢复 NVS。Wi-Fi 初始化或原厂应用运行可能改写 NVS，因此在判断故障前，先核对当前程序与设置分区。

支撑从臂、断开舵机动力，只保留 USB 逻辑供电，退出所有串口程序后：

```bash
# 默认离线核对备份；不连接设备
bash tools/factory_collection.sh audit

# 复位到 ESP32 ROM，只比较分区摘要
bash tools/factory_collection.sh audit --connect
```

核对 MAC、Flash 型号、安全状态，以及原程序、bootloader、分区表、NVS、otadata 和文件系统摘要；不上传 stub，不擦除/刷写，不发送舵机指令，也不输出原始 NVS 内容。默认原始备份路径与 restore 相同。设备摘要为 ROM 返回 MD5，与完整 SHA256 已验证的备份比较；这是还原状态的诊断，非抗攻击的远程证明。

2026-10-20 修正：旧版 audit 只初始化 SPI 接线，漏了 esptool CLI 使用的 Flash 容量初始化。`factory-audit-v2` 在摘要查询前补上 `flash_set_parameters(0x400000)`；这仅设置下载程序在 RAM 中使用的参数，不写 Flash。旧版出现 `Failed to calculate md5sum ... 01090000` 不能据此判定镜像不一致，因为摘要尚未计算完成。修正已做协议模拟验证，仍需实机确认。

若 ROM 摘要仍不能执行，可显式使用 `bash tools/factory_collection.sh audit --connect --ram-stub`。这会上传 esptool 的临时读取程序到 RAM，与此前整片备份使用的读取方式相同；不替换机械臂固件、不擦写 Flash，报告会注明 `stub_uploaded=true`。结束时请求回到 ROM，不启动原厂应用。

检查后停留下载模式；保持舵机动力断开，按 RESET 或重新插拔 USB 才启动原厂程序。`factory_application.matches_original_backup=true` 表示已比较的实际程序字节与备份一致，不表示原厂运行模式或全部下位机/舵机状态一致。`nvs.matches_original_backup=false` 只表示分区有变化，也可能只是正常 Wi-Fi 记录变化，不能据此断言故障或自动覆盖设置。

若程序不同，先检查恢复记录；若程序一致而设置不同，再检查实际差异；若程序/设置均一致，继续定位主臂输入与从臂执行路径。当前没有已验证的原厂 USB 主臂目标读取接口，不能把从臂反馈冒充无线目标。不要为读取主臂目标直接再次替换从臂固件。

### 程序一致、NVS 不同时：比较有效配置

2026-10-20 实机 `audit --connect --ram-stub` 已完成：原厂 app、bootloader、分区表、otadata、文件系统与原始备份一致，只有 NVS 摘要不同。不能由这个差异认定第 2 路故障原因，也不需要再恢复 app。

`factory-audit-v3` 增加只读导出 NVS。保持从臂受支撑、舵机动力断开，只保留 USB，退出其他串口程序后：

```bash
bash tools/factory_collection.sh audit --connect --ram-stub \
  --save-nvs outputs/current-nvs-01.bin

# 完全离线；不会打开串口
bash tools/factory_collection.sh compare-nvs \
  --current outputs/current-nvs-01.bin
```

导出仅读取 `0x9000` 开始的 20 KB，通过长度和设备 MD5 检查后保存，文件权限为 0600，拒绝覆盖已有文件；读取失败删除本次创建的不完整文件。再次导出请换文件名。该文件可能含 Wi-Fi 等凭据，只保留在本机，分享 JSON 比较报告即可。审计仍不写 Flash，结束停留下载模式。

比较工具先验证原始完整备份 SHA256，再验证两侧 NVS 页、条目和数据 CRC，按 namespace/key 比较有效值，忽略已删除记录和物理位置差异。输出只包含 namespace、变化的 key 和增删/改变类型，不输出配置值；遇到不完整、未知或歧义状态直接报错，不认定设置相同。

`robot_cfg_logically_identical=true` 表示备份与当前已解析的 `robot_cfg` 有效设置相同；其他 namespace 的变化可能来自无线状态记录。若为 false，先看具体变化的 key，再决定有依据的处理方式。该字段不能证明主臂输入、下位机驱动或所有原厂模式正常，也不能据此自动写回 NVS。

2026-10-20 后续实测比较完成：`robot_cfg` 仅 `bt_mode` 改变，`nvs.net80211` 新增 `opmode`，`phy` 的 `cal_data` 改变；其余已解析有效配置一致。这里 `phy.cal_data` 属于 ESP32 无线 PHY 校准数据，不能当作机械臂关节零位。原始备份的 `robot_cfg.bt_mode` 为 uint8、值 0；本地离线读取确认当前为 uint8、值 1。原厂二进制有 `[BT] current_bt_mode=%d (%s)` 日志，但现有演示源码没有该设置实现，不能根据字段名断言它能解释单个关节不跟随，更不能将 0 直接解释为主/从模式。当前没有写回任何 NVS 设置。

已有从臂第 2 路静止反馈约 3244～3246，接近手动范围记录的最大值 3260。这是需要检查是否处于活动范围端部的线索，不证明实际机械限位、目标映射或驱动状态。进一步区分时，应结合该路在原厂跟随中的保持力、主臂该路输入与目标是否变化，不能仅凭 NVS 摘要诊断。

后续现场观察：原厂遥操作开启、其他关节跟随时，第 2 路大臂松软下垂，像没有驱动力；手动移动该路时位置反馈可变化。该组合优先检查该路力矩使能、驱动保护、供电/接线或机械传动，仍不能直接判定电机损坏，也尚未排除输入与控制逻辑。仓库 `Robot_Arm.cpp` 的过载、最大力矩等接口主要是参数读写；现有原厂 USB SDK 没有已核验的逐路实时故障/使能查询，不能将内部函数或寄存器直接当作已支持的 PC 指令。

若尚未完整断电，应先移除负载并支撑大臂，关闭从臂主电源且拔掉 USB，使 ESP32、AT32 与舵机均失去供电；仅按 EN 或进入下载模式不能证明下位机与舵机已断电。等待约 30 秒后，在断电状态检查可见接头是否松动或线缆被夹，不带电拔插。按原有正常方法重新启动主从臂、进入原厂遥操作，留出运动空间并保持大臂支撑，不运行电脑串口程序，观察第 2 路是否恢复。若仍松软，不继续长时间驱动，也不广播使能力矩、增加过载阈值或改舵机模式来试探；下一步需核验具体驱动状态/硬件路径。

最新现场观察更新了诊断方向：完整断电后未解决，但断开电脑有线连接、重新启动摇操后恢复正常。这说明该路能够输出驱动力并跟随，不应据此前的松软现象判断舵机损坏。优先区分三种触发：仅插 USB 即异常、打开串口后异常、发送反馈查询后异常。首先在恢复正常的状态下支撑大臂，仅重新插 USB，不启动任何串口程序，观察是否复现；USB 插入也可能触发系统后台探测，操作者未启动工具不等于没有进程打开设备。若插线即异常，检查后台串口探测、供电/接地及板级复位；若仅打开串口或查询后异常，再针对对应阶段处理。

当前记录器的 `ReadOnlyClient` 仅允许空参数 command 11，连接过程继承 SDK 的 `os.open` 和 termios 配置，未显式设置 DTR/RTS，也未发送力矩、运动或接管命令；这不能保证 USB 驱动打开设备时没有控制线变化。仅读取在协议层不发送运动，并不自动证明与原厂摇操并发兼容。正式采集仍需在 USB 与记录器均运行时确认六路正常跟随。

更新已有本地目录时，可下载 `dist/nexarm-act-factory-audit-v3.tar.gz` 并解压到 `~`，其根目录仍为 `nexarm-act-factory-v1`。包不包含 `configs/factory.local.json`、数据、固件或原始备份，保留现有本地配置和数据。

## 终端记录

```bash
bash tools/factory_collection.sh record \
  --root data/shoes-factory-pilot-v001 \
  --repo-id local/nexarm-shoes-factory-pilot-v001 \
  --operator liuyutong --shoe-id shoe01 --scene-id table01 --session-id pilot01
```

| 按键 | 行为 |
|---|---|
| Enter | 空闲时开始一集；录制时暂停，等待标记 |
| S / s | 停止记录，标记成功并保存 |
| F / f | 停止记录，标记失败并保存 |
| D / d | 丢弃本集；Enter 重新开始 |
| Q / q 或 Esc | 退出；未标记帧保存为未知结果 |
| Ctrl+C / 终端断开 | 尽量保存未知结果并释放设备 |

保存期间暂停采集；视频编码可能耗时。屏幕显示观察数、可保存帧数。空集或不足以构造动作标签的短集直接丢弃。读取/周期异常中止本集，已有有效帧存为未知结果，不插重复帧；默认训练只使用人工标记成功的集。

记录器不发送运动、接管、复位或软停止命令。**暂停、保存、丢弃和退出都不会停止原厂遥操作**；现场用主臂和实体电源控制机械臂。最好先 Enter 暂停，再摆放下一集的鞋子，避免把场景复位过程收入示范。

默认 5 Hz，`action_offset_frames=1`：`RGB_t,q_t → q_(t+1)`，六维原始 count。action 是未来实测位置代理标签，非原厂实际控制命令；每集末尾一帧没有未来标签，故不进入官方帧表。真实配对时间、相机时间域、帧号在 `meta/nexarm/*.timing.jsonl`，标签来源在 session/episode provenance。禁止与旧 PC-gated 命令标签混库；改变 offset 后新建数据集。

续采完整数据集时使用相同参数并增加 `--resume`。保持相机安装、序列号、帧率和标签偏移一致。检查与训练可在原有 ACT 服务器项目中执行：

```bash
python -m nexarm_act inspect --root /path/to/dataset --deep
```

通过后复制整个数据集（data、videos、meta）到服务器，修改原有 train 配置的 dataset_root/repo_id。ACT 训练会保留 provenance 中的标签来源。自主执行仍需另行验证控制后端、延迟和运动限制。

## 不接硬件先体验终端

```bash
bash tools/factory_collection.sh record --mock \
  --root data/factory-terminal-demo --repo-id local/factory-terminal-demo
```

按 Enter，等待几秒，按 S；再录一集用 D 丢弃，最后 Q 退出。此数据明确标记 simulation_only，不能代表真实示范或用于直接真机执行。
