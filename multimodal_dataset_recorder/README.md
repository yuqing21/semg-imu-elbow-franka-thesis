# 肩肘 sEMG–双IMU–深度相机同步数据集工程

本工程录制右上肢固定躯干、平面肩肘屈伸运动，并直接打包成 `NNtrain` 的
`prepared_npz` 格式。设备固定映射：

| 数据 | 固定含义 |
|---|---|
| IMU1 | 前臂 |
| IMU2 | 大臂 |
| sEMG有效通道 | CH1胸大肌、CH2前臂屈肌、CH3肱二头肌、CH4肱三头肌、CH6三角肌前束；CH5丢弃 |
| 深度标签 | 右肩屈曲角、右肘屈曲角 |

IMU关节角不做Euler角相减。程序读取WT9011DCL-BT50的`0x51`直接四元数，在右臂自然下垂、肘伸直阶段标定两个肢段长轴，采用：

```text
肩部：大臂相对自然下垂零位方向的夹角
肘部：大臂、前臂相对自然下垂零位方向的倾角差（固定躯干YZ平面）
```

这种平面倾角算法会排除前臂旋前/旋后、肢段轴向自转和两台磁力计的航向差，避免把它们误写成肩肘屈伸角。它只适用于本项目规定的固定躯干前向平面运动。

深度相机代码复用 `cali/src/msc_cali` 中已实现的RealSense D435f采集、对齐深度和
MediaPipe关节点跟踪。处理采用两级平滑：先对每个三维关节点做One-Euro滤波，再用
平滑关节点计算角度并对肩角、肘角分别做第二次One-Euro滤波。滤波前还会拒绝关节点
单帧三维跳变及肩—肘、肘—腕长度突变；深度优先采用接近上一有效帧的局部值。
CSV同时保留原始角和最终平滑角，训练Ground Truth只使用平滑角；IMU角度是模型输入。

## 硬性条件

不满足以下条件的trial会标为失败，不能进入训练manifest：

| 流 | 硬件/请求设置 | 最低实测值 | 说明 |
|---|---:|---:|---|
| 5通道包络sEMG | 总采样450 Hz | 总采样420 Hz | 单通道等效约75 Hz；程序丢弃CH5 |
| 两台IMU默认运动包 | 50 Hz | 每台45 Hz | 必须在维特上位机设50 Hz并保存配置 |
| 两台IMU直接四元数 | 请求40 Hz | 每台20 Hz | 双BLE链路最低验收线；直接读取0x51寄存器，不使用RPY反算 |
| IMU融合时间轴 | 40 Hz | 38 Hz | 最大允许姿态年龄80 ms；打包时插值到网络50 Hz时间轴 |
| RealSense D435f | 请求30 Hz | 处理后角度20 Hz | RGB和深度均为640×480；以CSV真实时间戳为准 |
| 有效骨架比例 | — | 90% | 六个肩/肘/腕/髋关节点均有效 |
| 有效骨架最大断档 | — | 0.15 s | 适配约20–22 Hz实测处理率；更长断档拒绝 |

全部CSV的 `timestamp_s` 来自同一台采集电脑的单调时钟。蓝牙属于软件同步，正式
实验前应连续试录60秒检查两台IMU的实际频率、丢包和温漂。

受试者要求原地站立、躯干固定；每次trial开始前保持标准姿势3秒：右臂自然下垂、
肘伸直。设备重启、绑带移动或重新佩戴后必须重新标定。相机预览阶段显示人体几何
绝对角；按Enter后预览窗口进入3秒置零倒计时，此时必须保持标准姿势。程序取这3秒
有效三维肢段方向的中位数作为相机零位，成功后预览切换为DELTA角度并接近0°/0°。
肩角由当前肩→肘向量与零位肩→肘向量的三维夹角得到；肘角先计算当前肩→肘与
肘→腕向量的三维夹角，再扣除三秒零位中同样计算得到的固定夹角偏差。因此自然下垂
标定后肩肘均从0°开始；这里没有使用二维坐标或Euler角相减。正式CSV中的raw角和平滑
Ground Truth均使用这套三维向量算法。

## 安装

只能使用 `NNtrain` 的Python环境：

```powershell
Set-Location .
.\NNtrain\.venv\Scripts\python.exe -m pip install -r .\multimodal_dataset_recorder\requirements-hardware.txt
.\NNtrain\.venv\Scripts\python.exe -m pip install -e ".\cali[realsense,tracking]"
```

确认 `cali/models/pose_landmarker_full.task` 已存在。

## 录制一个YZ平面trial

先在维特上位机把两台IMU设为50 Hz并执行“保存配置”。参数顺序不可交换：

```powershell
.\NNtrain\.venv\Scripts\python.exe -m multimodal_dataset_recorder.record `
  --serial-port COM5 `
  --subject 1 --session 1 --trial 1 `
  --split train
```

默认按动作完成次数录制，不用固定秒数截断。三组依次为：肩前平举完整往返3次、
屈肘完整往返3次、肩肘联合完整往返3次。角度达到至少60°后回到不高于25°才计为
一个完整动作；终端实时显示肩角、肘角和完成次数。相机就绪后程序会等待按 Enter，
再倒计时3秒完成置零；每组动作开始前也必须按 Enter并经过3秒倒计时。
三组之间的按键等待不会进入训练数据，录制结束后程序自动裁出三组有效动作并首尾
拼接成一段连续轨迹。`--maximum-action-seconds`只是识别异常时的安全超时，不是动作
结束标准。
全程原地站立、固定躯干，在YZ平面缓慢运动；肩部阶段肘伸直，屈肘阶段大臂贴近
躯干。若只需自由录制，使用 `--protocol free --duration 秒数`。

程序已默认绑定 `WT901BLE67`（``）为前臂 IMU1，
`WT901BLE67_2`（``）为大臂 IMU2。更换设备时可用
`--imu1-address`、`--imu2-address` 覆盖。

正式跨受试者划分中，同一个subject只能属于一个split。建议至少使用不同受试者构成
train、val、test，不能把同一个人的重叠窗口随机分散到三个集合。

## 单独验证红色肩肘腕标记点（不使用MediaPipe）

在肩峰、肘外侧和腕外侧布置三个高饱和红色标记后启动：

```powershell
.\NNtrain\.venv\Scripts\python.exe -m multimodal_dataset_recorder.blue_marker_tracker
```

画面左侧是RGB追踪结果，右侧是红色分割掩膜。在左侧依次点击肩、肘、腕三个红色标记，
点击顺序直接确定身份。随后程序组合局部红色重捕获、金字塔LK光流、逐点Kalman预测、
二维及三维肢段长度约束；背景上的红色不会参与远距离匹配。红色标记短暂丢失最多使用2帧
光流结果，继续丢失则写为无效而不伪造坐标。右臂自然下垂、肘伸直时按 `R` 将肩肘角
置零；按 `C` 或鼠标右键重新选择，按 `Q` 或 `Esc` 结束。CSV自动保存像素坐标、
追踪来源、原始/平滑相机三维坐标及肩肘角度到
`multimodal_dataset_recorder/results/red_marker/`。背景和衣服仍应尽量避免红色。

## 单独预览纯MediaPipe关节点

如果相机距离合适时MediaPipe已经足够稳定，使用下列入口。它不读取蓝点，绿色三点与
连线直接来自MediaPipe，三维坐标由对齐深度恢复并继续使用原有两级平滑：

```powershell
.\NNtrain\.venv\Scripts\python.exe -m multimodal_dataset_recorder.mediapipe_joint_preview
```

预览打开后，保持右臂自然下垂、肘伸直并在终端按Enter；画面执行3秒置零，成功后
由ABS角度切换为DELTA角度并开始写CSV。观察完成后回终端按Enter退出；CSV同时保留
绝对人体几何角、置零raw角和最终平滑角，保存在
`multimodal_dataset_recorder/results/mediapipe_preview/`。

原始输出：

```text
NNtrain/data/raw/self_recorded_shoulder_elbow/
├─ dataset_manifest.csv
└─ subject_001/session_001/trial_001/
   ├─ semg.csv          # 75 Hz包络sEMG；列为emg_1,2,3,4,6
   ├─ imu_raw.csv       # 两台IMU直接四元数、加速度、角速度和诊断RPY
   ├─ imu_fused.csv     # 40 Hz双IMU特征和四元数关节角
   ├─ depth_angles.csv  # 约20–30 Hz平滑三维关节点、原始角及二次平滑肩肘角
   ├─ depth_video.mp4   # 深度伪彩画面，叠加关节点、状态和肩肘角
   └─ metadata.yaml     # 设备映射、频率、标定和质量报告
```

预览和视频文件只显示、保存对齐后的深度画面，不保存RGB视频。MediaPipe仍在后台读取
RGB完成姿态识别，因为当前模型不能直接以深度图作为输入；RGB帧不会写入数据集。

## 打包成NNtrain数据集

默认使用过去500 ms的数据预测未来100 ms的深度相机肩肘角：

```powershell
.\NNtrain\.venv\Scripts\python.exe -m multimodal_dataset_recorder.package_dataset
```

输出：

```text
NNtrain/data/processed/self_recorded_shoulder_elbow/shoulder_elbow_fusion_v1.npz
```

NPZ严格包含网络读取的：

```text
semg_train/val/test    [样本, 25, 5]
imu_train/val/test     [样本, 25, 22]
target_train/val/test  [样本, 2]
```

标准化器只在train受试者上拟合。`target`顺序固定为肩屈曲角、肘屈曲角，单位为度。
打包时会线性补齐内部1–2帧的短缺失；长缺失保留为无效并拒绝该trial，不跨越缺口
伪造动作。录制开始前尚未入镜和结束后离开画面的连续无效首尾帧会自动裁掉。

## 直接训练

```powershell
Set-Location .\NNtrain
.\.venv\Scripts\python.exe scripts\train.py --config configs\self_recorded_shoulder_elbow.yaml
```

## 测试

```powershell
Set-Location .
.\NNtrain\.venv\Scripts\python.exe -m pytest -q .\multimodal_dataset_recorder\tests
```
