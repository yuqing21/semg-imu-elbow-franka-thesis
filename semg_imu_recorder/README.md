# sEMG + IMU 同步录制工程

`semg_imu_recorder` 只负责硬件检查、IMU 标定以及同步录制六通道包络
sEMG 和三台 WT9011DCL-BT50。它不包含神经网络、数据集预处理、分类训练或
XYZ 回归训练，也不参与 ULTRA-MoCap → `NNtrain` 的公开数据实验。

## 保留内容

```text
semg_imu_recorder/
├─ arduino/semg_stream/semg_stream.ino  # Arduino A0-A5，75 Hz
├─ channel_config.py                     # 六通道肌肉与记录格式
├─ check_semg.py                         # sEMG串口与电极质量检查
├─ check_imu.py                          # IMU扫描、标定、频率与姿态检查
├─ recorder.py                           # sEMG + 3 IMU同步录制
├─ formats.py                            # sEMG串口格式解析
├─ imu_calibration.py                    # 四元数与静态标定
├─ imu_pose_visualizer.py                # IMU姿态示意
├─ imu_roles.py                          # 上臂/前臂/手背固定顺序
├─ witmotion.py                          # WT901数据帧解析
├─ data/imu_checks/                      # 已有IMU检查和标定记录
├─ docs/semg_electrode_placement.md      # 电极放置SOP
└─ requirements-hardware.txt             # BLE和串口依赖
```

## 1. 安装硬件依赖

在 `.` 中执行：

```powershell
.\NNtrain\.venv\Scripts\python.exe -m pip install -r semg_imu_recorder\requirements-hardware.txt
```

## 2. 检查六通道 sEMG

上传固件：

```text
semg_imu_recorder/arduino/semg_stream/semg_stream.ino
```

固定通道顺序：

| CSV列/Arduino口 | 肌肉 |
|---|---|
| `emg_1` / A0 | 前束三角肌 |
| `emg_2` / A1 | 后束三角肌 |
| `emg_3` / A2 | 肱二头肌 |
| `emg_4` / A3 | 肱三头肌 |
| `emg_5` / A4 | 前臂屈肌群 |
| `emg_6` / A5 | 前臂伸肌群 |

图形检查：

```powershell
.\NNtrain\.venv\Scripts\python.exe -m semg_imu_recorder.check_semg --port COM5
```

无图形界面时：

```powershell
.\NNtrain\.venv\Scripts\python.exe -m semg_imu_recorder.check_semg --port COM5 --text --seconds 4
```

完整贴片和验收流程见
[`docs/semg_electrode_placement.md`](docs/semg_electrode_placement.md)。

## 3. 检查并标定三台 IMU

固定顺序：`IMU1=上臂`、`IMU2=前臂`、`IMU3=手背`。

扫描设备：

```powershell
.\NNtrain\.venv\Scripts\python.exe -m semg_imu_recorder.check_imu --list --scan-timeout 15
```

按固定顺序检查：

```powershell
.\NNtrain\.venv\Scripts\python.exe -m semg_imu_recorder.check_imu `
  --address "上臂设备地址" `
  --address "前臂设备地址" `
  --address "手背设备地址"
```

追加 `--visual` 可打开三段上肢姿态示意。只生成标定文件时追加
`--calibration-only`。设备重启、重新绑扎或发生滑动后必须重新标定。

## 4. 同步录制

`--task` 是自由文本，只写入 `metadata.yaml`，不再限制为七种分类标签；工程也
不再要求 `train/val/test` 划分。

```powershell
.\NNtrain\.venv\Scripts\python.exe -m semg_imu_recorder.recorder `
  --serial-port COM5 `
  --subject 1 --session 1 --trial 1 `
  --task "free_reaching" --duration 10 `
  --imu-address "上臂设备地址" `
  --imu-address "前臂设备地址" `
  --imu-address "手背设备地址"
```

输出结构：

```text
semg_imu_recorder/data/raw/subject_001/session_001/trial_001/
├─ semg.csv
├─ imu.csv
└─ metadata.yaml
```

两个 CSV 的 `timestamp_s` 都来自同一台电脑的单调时钟。BLE 路径采用软件
同步，不是硬件触发同步。本工程当前不录制深度相机；如以后恢复自采 XYZ
实验，需要另行开发深度相机同步通道。

## 5. 测试

```powershell
.\NNtrain\.venv\Scripts\python.exe -m pytest -q semg_imu_recorder\tests
```
