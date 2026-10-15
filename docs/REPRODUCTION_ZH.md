# 复现与运行说明

## 1. 环境与源码范围

建议用独立 Python 环境安装依赖；当前整理时沿用已有 Python 3.12 环境。PyTorch 的 CPU/CUDA 版本请按自己的系统选择；不要盲目复制另一台电脑的 CUDA 环境。数据与权重均不随本仓库提供。

```text
python -m pip install -r model_training/requirements-training.txt
python -m pip install -r realtime_device_package/requirements.txt
python -m pip install pytest PyYAML
```

相机可选依赖见 `multimodal_dataset_recorder/requirements-hardware.txt` 和 `cali/requirements-realsense.txt`，安装前检查各文件包含的可选后端。使用 YOLO 后端需要另行取得 `models/yolo26n-pose.pt` 并遵守其许可；使用其他后端需准备对应模型和依赖。仓库不分发这些文件。

## 2. 当前模型训练

当前入口是 `model_training/`，不是历史 `NNtrain/`。代码预期四个原始采集包位于 `model_training/newdata/trial_*`，每包含校验文件、事件、肌电、IMU 及深度骨架记录；详见 `prepare_newdata.py` 的字段和完整性断言。没有这些私有文件时**只能做模型结构自检，不能重新得到实验指标**。

```text
python model_training/training/src/train_newdata.py --check
python model_training/training/src/prepare_newdata.py
python model_training/training/src/train_newdata.py --name pooled_xyz_aux --modality imu_semg --seed 42 --epochs 120 --patience 20
python model_training/training/src/train_newdata_modalities.py --name imu_only --modality imu_only --seed 42 --epochs 120 --patience 20
python model_training/training/src/train_newdata_modalities.py --name semg_only --modality semg_only --seed 42 --epochs 120 --patience 20
```

程序会检查原有采集规模和划分：864 个训练 trial、216 个验证 trial。这些是**原实验的约束**，不是适用于任意新数据集的通用配置；新规模需要显式修改数据准备、断言和实验文档。划分是每个采集包/动作内部按 trial 划分，不是留一受试者测试；无独立测试集。源文件受试者标识重复，四人身份来自作者说明，需保留此限制。

`model_training/weights/{fusion,imu_only,semg_only}/config.json` 和 `metrics.json` 是既有训练产物的配置/汇总快照，并非本次重新训练结果。没有 checkpoint、原始数据和环境锁定，不能保证得到完全相同数值。

## 3. Windows 实时源码

1. 将可信训练 checkpoint 放在 `realtime_device_package/weights/fusion/model.pt`；单模态模型对应 `imu_only`、`semg_only` 子目录。checkpoint 必须包含与模型一致的权重、配置及训练归一化统计。**此处 PyTorch 加载使用 `weights_only=False`，禁止加载来源不明文件。**
2. 将 `device_config.example.json` 复制为同目录 `device_config.json`，填写本机串口、上臂 IMU 的真实蓝牙地址，核对单位、安装方向、采样率及通道顺序。示例中的设备型号字段是旧配置，必须与手头硬件核实。
3. 在仓库根目录启动：

```text
python realtime_device_package/realtime_viewer.py
```

源代码版的推理子进程使用当前解释器。相机子进程优先使用原工程 `NNtrain/.venv/Scripts/python.exe`，若不存在则用当前解释器（发布版仅做这一环境定位兼容；不改估计/标定算法）。请在该环境安装相机依赖。

右臂下垂、肘伸直是 IMU 参考姿态；肘角 0°/90° 标定是另一层处理。相机独立置零只影响相机参考，不自动修改模型。动态 90° 标定依赖有效相机参考确认姿态，不能仅把任意模型尖峰当作真实 90°。UI 的“跳过标定”用于看模型原值，不代表校准成功。

输入为四路肌电 + 上臂 acc/gyro；接收的四元数还用于显示姿态/IMU 参考，不作为十维网络输入。保持时肌电衰减、负角截断、平滑、校准偏移都会使显示值与原始模型值不同；比较误差时必须标明是哪一列。

日志保存在使用者本机；不要提交到本仓库。历史 `.exe` 依赖原电脑环境，不作为便携二进制发布。

## 4. Ubuntu 22.04 / ROS2 Humble

只将 `semg_franka_sim` 复制到工作区 `src` 中（不是把整个仓库当一个 ROS 包）。安装 ROS2 Humble 及对应控制器依赖，使用自己验证过的 Franka/Gazebo 仿真工程。

```bash
cd ~/ros2_ws
rosdep install --from-paths src --ignore-src -r -y
colcon build --packages-select semg_franka_sim
source install/setup.bash
ros2 launch semg_franka_sim pipeline.launch.py input_file:=/absolute/path/to/bridge.jsonl
```

默认只读，`enable_command=false`，映射 `enabled=false`；需要有效推进的 `/clock` 才会回放。接口输入是该实时桥的原始 JSONL，不是任意 CSV、视频或 `all_actions.json`。没有合法自有日志时此示例不能执行数据回放。

补齐实际关节名、符号、零位、范围、速度/加速度限值、控制器话题、启动顺序后，再在**仿真**中检查。时间有效性、标定、数据准入等约束同样需要满足；不要仅为看到运动而关闭它们。本仓库不提供真实机械臂控制/安全认证。

## 5. 离线数据分析与轨迹

`arm_motion_analysis/analyze.py` 需要用户自己提供配置（见该目录 README），分析原始、校准显示及相机对齐误差。`offline_trajectory_tools/` 是原日志导出脚本，读取布局和历史段落约束见源码；不自动还原 Ubuntu 视频场景。连续播放可用明确标注的短间隙修复与限速，但长断流不能伪装成可靠测量。保持角度下降不能用插值等同于正确识别。
