# 项目导读

主线：四路近端肌电包络与单枚上臂 IMU → 连续肘角估计 → 在线输出 → Gazebo 与 FR3 受约束运动。

推荐阅读顺序：根目录 README → SETUP → 模型实现 → GAZEBO → HERBERT → RESULTS。目录名保留了原工程的日期，以减少跨模块导入和启动依赖变化。

最终模型在 `model_training/training/src/train_newdata.py`，模态对照在 `train_newdata_modalities.py`。实际在线运行还涉及历史窗口、参考姿态、标定与滤波，见 `realtime_device_package`。Linux Gazebo 界面单独保留在 `gazebo_live/input_app`，因为部署依赖和模式与 Windows 不同。

Herbert 控制端在 `franka_live_20261120`，其中 `receiver.py` 收包、`trajectory_queue.h` 管理队列、`live_follow.cpp` 执行本地控制。`franka_control_20261119_v3` 是归零依赖，不是另一份重复的毕设主工程。

本次精简移除了旧的公开数据基线实验目录、重复导出、调试文档、缓存、二进制、完整视频、个人采集数据与权重。必要的模型继承依赖、采集库和离线测试保留。工作目录及原始实验归档没有删除。

网络默认地址已改为本地回环，蓝牙地址已清空。安装、硬件参数、权重与真实操作环境需要自行配置；不要把原作者的机械臂参考姿态当作可直接复用的安全零位。先运行离线检查，实机操作由现场人员确认。
