# Depth Ground Truth Validator

独立验证 RealSense + YOLO Pose 是否能为八类右臂动作提供稳定三维 Ground Truth。

程序不连接 sEMG 或 IMU。每个动作执行 5 次，结束后输出：

- `depth_angles.csv`：逐帧三维关节点与肩肘角度
- `depth_video.mp4`：深度画面
- `action_segments.csv`：八个动作时间段
- `depth_gt_action_summary.csv`：逐动作质量结果
- `depth_gt_validation_report.json`：机器可读报告

通过条件默认为：相机帧率不低于 15 Hz、有效率不低于 90%、最长连续无效不超过 0.5 秒，并且录到足够动作幅度。

