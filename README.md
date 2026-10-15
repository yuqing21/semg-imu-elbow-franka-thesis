# Four-channel sEMG–IMU elbow reconstruction and Franka simulation demo

硕士毕设工程：使用 **四路 sEMG（CH1、CH2、CH4、CH6）＋上臂 IMU 的三轴加速度、三轴角速度**重建上肢角度，提供 Windows 实时显示、独立 RGB-D 相机参考对比、离线轨迹整理及 ROS2 仿真接口。

这是 2026-10-15 整理的**源码发布快照**，不是可直接双击运行的 Windows 安装包。工作工程与已有 `.exe` 未被覆盖。

## 对比视频

[![Depth-camera / Gazebo comparison](media/demo_preview.jpg)](media/franka_depth_comparison_10_actions.mp4)

[下载/播放完整视频（75.3 秒）](media/franka_depth_comparison_10_actions.mp4)

视频为作者提供的深度相机与 Franka/Gazebo **离线对比演示**。“10 actions”是该视频的片段数量，不代表十种训练动作类别，也不证明实时机器人闭环控制、控制精度或安全性。

## 从哪里看

| 目录 | 内容与边界 |
|---|---|
| `model_training/` | 当前四通道模型的数据准备、完整 trial 训练、单模态对照、推理代码；保留训练配置和汇总指标，不含数据及权重。 |
| `realtime_device_package/` | 当前 Windows 实时程序源码：传感器输入、模型推理、IMU 参考姿态、肘角标定、滤波、三维示意及日志。 |
| `semg_franka_sim/` | Ubuntu 22.04 / ROS2 Humble 目标接口包；默认禁止发送关节命令，关节映射保留空模板。 |
| `offline_trajectory_tools/` | 既有日志切分、平滑和离线目标导出工具；真实轨迹文件未上传。 |
| `arm_motion_analysis/` | 对齐日志与相机参考，分别计算全段、上升和下落误差的分析程序。 |
| `semg_imu_recorder/`, `single_person_3d_recorder/`, `multimodal_dataset_recorder/` | 采集与相机参考工具；包含历史通用采集能力，不等同于当前模型的输入数量。 |
| `imu_quaternion_reader/`, `depth_ground_truth_validator/`, `recording_preflight_check/` | IMU 协议、相机参考验证及录制前质量检查。 |
| `cali/src/msc_cali/` | 采集/相机工具所依赖的一方代码；不包含外部机器人工作区、模型或标定结果。 |
| `NNtrain/` | 早期可复用训练框架与公开数据基线代码，**不要与当前 `model_training/` 的实验结果混用**。 |

先读 [复现与运行说明](docs/REPRODUCTION_ZH.md)，再看 [系统与模型说明](docs/ARCHITECTURE_ZH.md) 和 [发布范围与已知限制](docs/RELEASE_SCOPE_ZH.md)。

## 重要限制

- 不含原始/处理后个人数据、逐帧日志、真实轨迹、虚拟环境、临时构建、`.exe` 和训练权重；设备蓝牙地址已清空。需自行准备合法数据、可信 checkpoint 和设备配置。
- 当前 checkpoint 的训练配置为完整 trial、`causal=false`；实时端只取已观测历史窗口的最后一点，**不能据此称为经过因果训练的网络**。离线验证和实时演示指标不可混用。
- 相机参考有自身的置零、姿态估计和时间对齐误差，不应被当作无误差的实验室动作捕捉真值。默认预测不输入相机角度；相机辅助动态 90° 标定时会使用相机参考。
- 上臂固定时，仅靠上臂 IMU 不足以唯一观测肘部静态姿态；肌电在保持时衰减也会影响肘角。滤波不能恢复不存在的信息。
- **本机未找到视频所用 Ubuntu 端最终机器人映射、Gazebo world、URDF 及控制器配置。** 本仓库 ROS2 包是接口/安全处理模板，不是视频场景的一键复现包；需补充实际仿真工程。
- 腕部 XYZ 辅助输出在代码中保留，不宣称已经完成稳定任意三维运动重建；三维人体示意也不是全关节测量结果。

## 最小检查（不连接硬件）

Python 依赖环境准备好后，在仓库根目录执行：

```text
python scripts/verify_release.py
python scripts/check_core.py
python model_training/training/src/train_newdata.py --check
```

训练环境依赖见 `model_training/requirements-training.txt`；测试另需 `pytest`、`PyYAML`。Windows 实时端使用 Tkinter；相机需额外依赖及合法取得的姿态模型。上面的检查不代表真实设备、ROS2 或 Gazebo 已通过端到端验证。完整回归存在未解决的测试问题，见 [本次验证记录](docs/VALIDATION_ZH.md)；这不是全绿的稳定版发布。

## 使用与许可

这是私人研究仓库，尚未为整个仓库选择统一开源许可；不要默认获得对所有代码、视频及外部模型的再分发授权。保留各组件已有声明，第三方依赖不随仓库复制，见 [依赖说明](docs/THIRD_PARTY_NOTICES.md)。
