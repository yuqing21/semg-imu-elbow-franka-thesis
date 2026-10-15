# 日志误差分析源码

`analyze.py` 实现日志切分、时间对齐、全段/上升/下落误差统计及报告；`test_analysis.py` 使用人工构造记录测试分析逻辑。本发布不含私人 logs、原分段数据集和结果。

运行 `python analyze.py --help` 查看参数。自行准备配置：`source_directory` 为日志目录，`source_log` 为文件名 stem，`ground_truth_directory` 为参考目录，另需 `relative_time_origin_s`、`alignment_max_s`、`max_contiguous_gap_s`、`return_drop_deg`、`return_velocity_deg_s` 与 `segments`。每段指定 `id`、`action`（`elbow` 或 `combined`）、`start_s`、`end_s`，必须以自己的记录为准，不直接套用另一段录制的时间。

程序按显示驱动角的峰值界定上升，并依赖相机下降判断下落；保持/不确定段单独标记。这是有假设的描述性误差分析，不是自动得到独立真值。输出报告、CSV 和图保存在本机，不提交到 Git。
