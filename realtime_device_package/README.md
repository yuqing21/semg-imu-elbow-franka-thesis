# Windows 实时角度显示源码

此发布副本包含现有实时程序源文件、硬件接收协议、运行模型、标定/滤波、三维手臂示意、独立相机比较和本机日志功能。**不含 `.exe`、checkpoint、设备私有配置或样例个人数据。**

启动前请先读仓库根目录 [复现说明](../docs/REPRODUCTION_ZH.md)。准备可信的 `weights/fusion/model.pt`，将 `device_config.example.json` 复制为 `device_config.json` 并填写硬件参数，在仓库根目录运行：

```text
python realtime_device_package/realtime_viewer.py
```

当前模型输入固定四路 `CH1/CH2/CH4/CH6` 加上臂 acc/gyro；相机不进入日常模型输入。相机动态参考标定是可选的独立流程，不等于完全不使用相机的标定。

其他中文说明和日志文档保留了功能迭代背景；**具体 UI 和源码为当前快照，历史说明中的目录、样例及打包状态并非本发布包保证**。所有新录制数据仅保存在使用者本机，不应提交 Git。
