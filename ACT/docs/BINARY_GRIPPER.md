> 历史协议/实现参考：目录拆分前的示例命令可能使用旧路径、相机或实验名。当前配置和运行入口见本组件 README.md。

> 2026-11-07：当前采集已原地改为D455第三视角+D435IF腕部，双路5Hz新目录。以[SERVER_COLLECTION.md](SERVER_COLLECTION.md)为准；本文单视角数据及训练/部署说明为历史记录。

# 5Hz ACT：二值夹爪数据、续采与实机运行

2026-11-04。51集、3366帧，保留LeRobot v2.1与5Hz时间合同。原始连续夹爪数据及旧权重保留。

## 标签规则与数据

- 新目录：`data/shoes-server-5hz-binary-gripper-v001`；原目录 `data/shoes-server-30hz-20261022-v001` 未改动。
- `observation.state`仍为六路实测count，包含夹爪反馈；图像与状态保持对应。
- `action[0:5]`仍为同集下一采样时刻的从臂count；`action[5]`名称为`gripper_closed`，闭合1、松开0。不是直接记录到的主臂目标。
- 用未来反馈的夹爪count **>1965为1，否则0**。原范围1194–2744，1951与1978之间是所有观测不同值的最大内部间隙（27count），取其附近中点1965划分。包含过渡段，不是说数据只有两个取值。
- 51集都恰好两次开合标签切换，顺序开→闭→开；开标签2154帧、闭标签1212帧，阈值±50内12帧，无来回抖动。仅代表位置推导的标签，不是接触或抓取成功真值。
- 视频由固定版本官方writer重新编码；逐帧对应检查通过，最大RGB均值绝对差约1.85/255。不是字节完全相同的视频。原始状态与前五路动作逐行完全一致。
- 核验记录：`meta/nexarm/binary_gripper_validation.json`与`binary_gripper_lineage.json`；规则审计在`outputs/binary-gripper-label-audit.json`。

模型仍使用官方ACT的L1+KL：夹爪学习0/1目标的回归分数，公开推理接口以0.5阈值输出严格0或1，分数不当作概率。前五轴count误差和夹爪准确率分别报告。

## 继续摇操采集

本地连接脚本无需变化：

```bash
bash ~/nexarm-act-server-link-v4/start_robot_link.sh
```

服务器：

```bash
cd /path/to/RoboShoes/ACT
bash tools/record_shoes.sh --check-only
bash tools/record_shoes.sh
```

入口已自动换到新目录并加resume，下一集编号51。原repo id仅是保留的历史标识，仍是`local/nexarm-shoes-server-30hz-20261022-v001`。不同schema、阈值、相机和帧率不允许混写。Enter开始/暂停，S成功保存，F失败保存，D丢弃，Q退出；最长600秒。保存时用下一帧反馈生成0/1标签，未获得未来反馈的尾帧不补标签。正式目录未写入测试episode；已在一次性完整副本用官方writer验证episode51可写。

## 本地Ubuntu下载安装部署执行包

先退出之前的采集/部署连接终端。主臂关机；从臂先上电启动再插USB，沿用之前验证过的顺序。

以下步骤在连接机械臂的笔记本执行。先在旧连接终端 Ctrl+C，再启动新包；只重跑服务器命令不会更新已运行的本地服务。

```bash
cd ~
scp -F /dev/null robot@YOUR_SERVER:/path/to/RoboShoes/ACT/dist/nexarm-act-deploy-5hz-binary-v2.tar.gz ./
scp -F /dev/null robot@YOUR_SERVER:/path/to/RoboShoes/ACT/dist/nexarm-act-deploy-5hz-binary-v2.tar.gz.sha256 ./
sha256sum -c nexarm-act-deploy-5hz-binary-v2.tar.gz.sha256
tar -xzf nexarm-act-deploy-5hz-binary-v2.tar.gz -C ~
bash ~/nexarm-act-deploy-5hz-binary-v2/tools/start_act_deploy_link.sh \
  --enable-motion --leader-off --skip-commissioning --enable-action-chunk
```

最后一个脚本保持运行。沿用现有Python、设备和token，不刷固件。服务版本`factory-deploy-5hz-v20-feedback-wait`，服务器18768→笔记本8767。端口占用先在旧连接终端Ctrl+C，不批量杀进程。

## 服务器调用新ACT

```bash
cd /path/to/RoboShoes/ACT
bash run_act.sh --execute --reset --chunks 1
```

默认已选择`checkpoints/act-4-5hz-binary-gripper`。确认效果后：

```bash
bash run_act.sh --execute --reset --chunks 10
```

`--reset`先回episode0第一帧`[2013,2345,1862,3075,1995,1194]`，包含夹爪；`--chunks 10`是10个动作块，每块10帧，动作5Hz，名义动作时间20秒，另加回位和块间推理通信。GPU默认3，可用`CUDA_VISIBLE_DEVICES=4 bash run_act.sh ...`覆盖。只读预测：`bash run_act.sh --chunks 1`。仅回位：`bash tools/deploy_act.sh reset --enable-motion`。

本地将0映射开位1197（原始动作count众数），1映射闭位2717（闭合段中位数）。映射端点集中配置在`configs/deploy.factory.5hz.local.json`的`pi_control.binary_gripper`，服务器同值在`configs/deploy.act.chunk.json`，不一致会拒绝执行。夹爪位置命令按每帧最多512count递进，速度200、加速度10未提高。

二值夹爪模式不再因鞋子挡住夹爪、未达到空载闭合位置而停住整条动作；仍读取并记录夹爪实测反馈，不声称接触检测或抓稳。前五轴限位、步长、跟踪误差、身份、心跳、串口和采样时效检查保留。旧连续count权重仍走旧协议，不能把第六路直接解释为0/1。Ctrl+C取消剩余动作；取消目标不等于物理急停。

## 2026-11-05 回位与关节滞后修复（v20）

- 初始目标仍为`[2013,2345,1862,3075,1995,1194]`。第1轴回位容差由6改为12 count；其余轴仍为20、60、20、10、8 count，仍需连续5次反馈确认。此前稳定误差7–8 count被6-count阈值反复拒绝。
- 下一帧前五轴目标超出实测位置512 count，但已下发目标仍在跟踪范围内时，保持上一目标并等待反馈；不发送更远目标，不重发、不跳帧。单次最多等待2秒，每块累计最多4秒，超时停止并要求显式回位。
- 实测与已下发目标的跟踪上限仍为512 count，心跳与反馈时效仍有效。夹爪仍按0/1执行，不等待空载闭合位置。
- 正常按5Hz发送；等待时会延长动作块时间，实际执行频率会下降。此措施不改变模型预测或训练数据。
- 服务器要求本地提供新等待能力；旧v19服务会在运动前被拒绝。旧服务锁存的回位故障需退出旧连接并启动v2包后恢复，不会后台自动清除或重试运动。

详细诊断和更新步骤见[DEPLOY_RECOVERY_20261105.md](DEPLOY_RECOVERY_20261105.md)。

## 重现训练与报告

训练冻结副本`outputs/act-shoes-v004-5hz-binary-gripper-data`不会随续采改变。

```bash
PYTHONPATH=src CUDA_VISIBLE_DEVICES=4 HF_HUB_OFFLINE=1 \
  .venv-gpu/bin/python -m nexarm_act.train \
  --config configs/train.shoes-v004-5hz-binary-gripper.json
```

已完成的输出目录拒绝覆盖；重训先复制配置并改成新的output_dir。训练10000步，seed43，41/5/5按集留出，训练集统计单独归一化，chunk10，从头初始化。报告脚本为`scripts/report_act_binary_5hz.py`，导出验证prior L1最优checkpoint，测试集不参与选权重。报告位于`checkpoints/act-4-5hz-binary-gripper/REPORT.md`。本次未自动实机运动，离线准确率不能当作抓取成功率。
