# 2026-10-15 源码发布验证

## 已完成

- 发布文件范围、敏感凭据模式与 Python 语法检查通过；文件总数以运行 `scripts/verify_release.py` 的结果为准。
- `python scripts/check_core.py`：**60 passed**。范围为滤波、几何、输出目标约束、肘角标定、动态参考、相机匹配、日志、ROS 包的纯逻辑处理。
- `python -m pytest -q arm_motion_analysis/test_analysis.py`：**2 passed**。
- `train_newdata.py --check` 与 `train_newdata_modalities.py --check` 均通过输入选择不变性、IMU 编码维度、padding 不变性及有限反向梯度自检；没有重新训练。
- `semg_franka_sim/setup.py --name` 可读取包元数据；原本缺少的 README 已在发布副本补齐。此项不是 ROS2 构建/运行测试。

## 完整回归不是全绿

运行以下测试时，排除异步接收测试后的结果为 **74 passed / 5 failed**：

```text
python -m pytest -q realtime_device_package/tests semg_franka_sim/tests --ignore=realtime_device_package/tests/test_bridge_inference.py
```

失败项：

1. `test_decoder_batch.py::test_invalid_frame_inside_batch_resets_history_even_when_last_frame_valid`：旧测试要求一帧无效立即重置，但当前 decoder 有显式短间隙保持机制；本次不修改该策略或测试使其“变绿”。
2. `test_device_bridge.py::test_example_config_matches_the_trained_input_contract`：发布版清空私人 BLE 地址后，`load_device_config` 正确拒绝不完整示例，而旧测试仍假设完整可用硬件配置。填入用户实际地址后应单独验证；不能为了测试把私人地址重新发布。
3. `test_viewer_calibration.py` 中 `test_uncalibrated_preview_preserves_model_amplitude`、`test_skip_is_raw_and_does_not_start_actual_duration_during_setup`、`test_recovery_never_turns_warmup_into_zero`：测试通过 `__new__` 构造的旧 UI fixture 未设置当前代码使用的 `elbow_control`。这不等于证明真实 UI 正确，只表明这些测试尚不能有效覆盖当前 UI 路径。

完整测试在 `test_bridge_inference.py` 阶段出现长时间无进展，已中断；未宣称异步接收通过。需要后续单独定位线程/执行环境与现有测试的兼容性。

这次仅打包、脱敏、整理文档及增加相机解释器定位回退，没有修正上述估计算法或隐藏失败。原始测试保留，便于后续追踪。

## 未验证

未连接传感器/深度相机；未启动原位置 `.exe`；未在 Ubuntu 执行 colcon、ROS2 或 Gazebo；未重跑指标；未证明视频中机器人实际关节跟踪精度。本仓库应被称为带已知问题的研究源码快照，而不是便携、全通过的产品安装包。
