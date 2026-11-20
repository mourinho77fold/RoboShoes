# ACT：训练与部署

使用 LeRobot 0.3.3 的 ACT 实现，支持双视觉编码输入、六路反馈、5Hz 动作块和二元夹爪。训练入口为 `src/nexarm_act/train.py`，网络构建与归一化为 `policy.py`，部署入口为 `run_act_chunk.py`。

## 训练

在仓库根目录按主 README 安装依赖，将数据存入 `remote_control/data/shoes-rack-aurora-dual-5hz-v001`，或编辑 `configs/train.shoes-rack-aurora-5hz.json` 的 dataset_root。

```bash
# 从仓库根目录运行
CUDA_VISIBLE_DEVICES=2 bash ACT/tools/train_act.sh
```

模板沿用 30000 step、batch size 16、双视角 224×224、chunk size 10、BF16、按 episode 划分训练/验证/测试集和缓存图像的设置。`resume` 默认 null，避免误续旧实验；恢复训练需明确指定已有输出目录。配置中的相对路径以 ACT 目录为基准。

数据和训练输出不会提交到 Git。评估入口：`python -m nexarm_act evaluate --help`。安装 matplotlib 后，可用下面的命令绘制 loss 与验证曲线：

```bash
python ACT/scripts/plot_training.py --run ACT/checkpoints/act-rack-aurora-5hz-v1
```

scripts/report_act_v2.py 保留旧实验误差统计方法，使用前按参数指定自己的输出路径。

## 部署

1. 本地电脑按 `../local_control/README.md` 启动双相机和机械臂服务，默认转发到服务器 `127.0.0.1:18769`。
2. 把训练的 best 目录放入 `ACT/checkpoints/act-rack-aurora-5hz-v1/best`，或修改 `configs/deploy.act.chunk.dual-5hz.json` 的 checkpoint。
3. 在服务器从仓库根目录运行：

```bash
# 只读预测
CUDA_VISIBLE_DEVICES=2 bash ACT/run_act.sh --chunks 1
# 复位后执行，并保存 front/wrist 两个视角录像
CUDA_VISIBLE_DEVICES=2 bash ACT/run_act.sh --execute --reset --chunks 20
```

默认 CUDA；本地服务配置需启用 action chunk。当前复位文件为 `local_control/configs/initial_pose.rack-aurora.episode19.json`。执行日志与两个视角视频保存在 `ACT/outputs/deploy/`，不提交 Git。夹爪 0/1 在本地映射为 1197/2717，不等待夹住物体后无法到达的空载闭合位置。

原实验目录的代码、数据、环境和权重没有迁移到此 checkout。仓库仅保留训练及部署实现。
