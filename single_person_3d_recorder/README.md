# 单人三维上肢数据集录制器

面向单人右臂录制的全屏向导。正式方案沿用：5通道 sEMG、前臂 IMU1、
大臂 IMU2、RealSense 深度相机肩/肘/腕三维 Ground Truth。操作者开始后只需
使用空格键，`Esc` 仅用于紧急停止。

## YOLO Pose GPU 稳定版采集算法

正式硬件配置使用已经实机调好的 YOLO26 Pose GPU 右臂跟踪：只输出右肩、
右肘、右腕，使用恒速 Kalman 平滑；短时漏检最多预测 6 帧用于保持身份，预测帧
只显示而不写成有效 Ground Truth。二维关节结合 RealSense 对齐深度恢复三维坐标，
随后继续使用深度连续性、骨长约束、三维 One-Euro 与角度滤波。

配置项 `pose_backend: yolo_pose` 启用该后端；模型路径由 `yolo_model_path`
指定。当前模型以 320 像素输入、CUDA 半精度运行，目标是降低 OpenPose CPU
版本的延迟。

## OpenPose 兼容后端

正式硬件配置现在使用 OpenPose BODY_25 自动提取关节点，原红点版本仍保留，设置
`pose_backend: red_marker` 即可回退。OpenPose 版采用以下稳定措施：

- 对右肩、右肘、右腕、双肩和双髋执行置信度门控；
- 根据上一帧的位置与速度锁定同一人，避免多人画面中身份切换；
- 超过 `openpose_maximum_jump_px` 的突跳整帧拒绝，不把漂移写成 Ground Truth；
- 二维关键点先做 5 帧中值滤波，再用稳健局部深度反投影到三维；
- 三维点继续通过深度连续性、骨长约束和 One-Euro 滤波，角度再滤波一次；
- 短时丢点标为无效，连续丢失后才允许重新锁定，不使用预测点伪造标签。

OpenPose 需以 `BUILD_PYTHON=ON` 编译，并在 `config.hardware.yaml` 中把
`openpose_model_folder` 改为实际安装目录下的 `models` 文件夹。还需确保
`pyopenpose` 可导入，并将 OpenPose 的 DLL 目录加入系统 `PATH`。

本机已安装官方 OpenPose v1.7.0 GPU 便携版时，也可以只启动独立摄像头程序：

```powershell
.\single_person_3d_recorder\run_openpose_camera.ps1
```

原红点后端直接复用现有实现：

- 相机工作器：`multimodal_dataset_recorder.red_marker_camera.RedMarkerDepthAngleWorker`
- 固定ID跟踪器：`multimodal_dataset_recorder.blue_marker_tracker.ManualFlowKalmanTracker`
- 点击顺序固定为：右肩红点 → 右肘红点 → 右腕红点。
- 跟踪组合局部红色候选、金字塔LK光流、逐点Kalman、CSRT及肢段长度约束。
- 预测点只用于短时维持身份；只要任一点来源为 `predicted`，该帧不能作为Ground Truth。
- 使用RealSense对齐深度反投影三维坐标，先平滑三维点，再计算角度并二次平滑。
- 自然下垂、肘伸直的3秒窗口同时为红点三维方向和两枚IMU置零。

IMU严格使用WT设备 `0x51` 寄存器返回的 `wxyz` 四元数：IMU1固定为前臂，
IMU2固定为大臂。先处理 `q/-q` 符号并归一化，再由自然下垂零位恢复两条肢段方向；
显示肩肘角复用 `multimodal_dataset_recorder.geometry.joint_angles_from_quaternions`，
绝不使用Euler角相减。三维训练输入仍保留两枚IMU的完整加速度、角速度和四元数。

具体阈值集中在 `acquisition_contract.py`，接真实硬件时不得静默改变。

## 当前版本

源码的 `config.yaml` 默认处于 `demo` 模式，便于不连接硬件测试流程；打包目录使用
`config.hardware.yaml`，默认连接 COM5、两枚既定地址的 IMU 和 RealSense。左上角
界面持续刷新 sEMG、两枚 IMU、深度相机的实时频率及标签有效性。任何 YOLO
低置信度或预测点、深度丢失、几何异常都会显示红色，而且该帧不会成为有效 Ground Truth。

保存到 CSV 的三维肩/肘/腕坐标已经经过稳健深度选择、骨长约束和三维 One-Euro
滤波；肩肘角由平滑后的三维向量计算后再次滤波。异常关节帧不会被伪造为标签。

## 立即运行界面测试

从工程根目录运行：

```powershell
.\NNtrain\.venv\Scripts\python.exe -m single_person_3d_recorder.app --demo
```

或者右键运行：

```powershell
.\single_person_3d_recorder\run_demo.ps1
```

按键：

- `Space`：开始、确认下一组。
- 设备检查失败页按 `Space`：重新扫描并连接全部硬件。
- `Esc`：紧急停止并保存已有事件。
- `F11`：切换全屏。

录制参数在 `config.yaml` 中设置。默认每个动作 2 组、每组 5 次，总计每类动作
10 次。

## 生成 EXE

只使用项目已有 `NNtrain\.venv`，不创建第二套环境。安装 PyInstaller 后执行：

```powershell
.\single_person_3d_recorder\build_exe.ps1
```

RealSense、YOLO Pose、BLE 等硬件依赖接入后建议发布为带 `.exe` 的便携文件夹，
不使用单文件解包模式，以降低驱动和模型资源加载失败概率。
