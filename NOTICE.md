# 来源说明

ACT 模型实现通过依赖使用 LeRobot 0.3.3；VLA 客户端对接 OpenPI 协议。相关依赖使用其各自许可证，本仓库不捆绑这些项目的源码或模型。

Aurora930 取图适配器调用厂商 deptrum SDK。SDK 来源见 local_control/docs/AURORA_SDK_SOURCE.txt；SDK 头文件、动态库、驱动安装包均不随仓库提交，需按供应商许可另行获取。

local_control/sdk 中保留 NexArm 串口协议的 Python 接口，_factory_sdk.py 是现有原厂协议采集与执行适配使用的接口版本。设备协议说明引用记录保留于各模块文档。此整理不改变第三方代码或硬件供应商的原有权利，也没有替项目作者指定新的开源许可证。
