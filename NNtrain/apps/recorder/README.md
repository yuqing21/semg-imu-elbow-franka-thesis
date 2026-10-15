# 硬件录制程序位置

真实设备同步录制程序已经放在仓库根目录的
`multimodal_dataset_recorder/`。它复用 `cali` 的D435f关节点跟踪，读取两台
WT9011DCL-BT50的直接四元数和六通道包络sEMG，并打包成NNtrain可直接读取的NPZ。

拿到设备信息后，录制程序应同时获取sEMG、IMU和深度骨架数据，为每个样本写入统一实验时间 `timestamp_s`，并直接生成 `data/raw/self_recorded/subject/session/trial` 所需的三个CSV和metadata。

设备频率、安装顺序、命令和质量门槛见
`multimodal_dataset_recorder/README.md`。
