# VLA：π0.5 / OpenPI 接入

这里整理原 pi05 的推理客户端、MessagePack/NumPy WebSocket 协议、观测转换、动作块及复位接入。模型服务需要另行启动；本仓库不包含 OpenPI 源码、训练环境或 VLA 模型权重。

服务器参数在 `configs/server.dual.shadow.json` 和 `configs/server.dual.execute.json`。按自己的模型服务修改 host、port、图像键、state/action 单位、维度、动作频率和夹爪协议。模板现指向本机 8005、双视角 5Hz、Aurora 腕部相机，并共享 local_control 的 episode19 复位文件。它是接口模板，不意味着旧 VLA 权重已适配新鞋架/Aurora 数据。

```bash
# 从仓库根目录运行，先查看参数
bash VLA/run.sh --help
bash VLA/run_pi.sh --help
# 模型服务及本地部署链路就绪后，先只读预测
bash VLA/run_pi.sh --config configs/server.dual.shadow.json --steps 1
# 确认模型协议与硬件配置一致后执行
bash VLA/run_pi.sh --config configs/server.dual.execute.json --execute --steps 10
```

相对配置路径以 VLA 为基准。硬件、串口与图像服务直接复用 local_control；不维护另一份相同实现。单视角和旧 count 接口的配置保留用于兼容，不作为当前双相机默认值。docs 中记录了服务协议及软件验证方式。
