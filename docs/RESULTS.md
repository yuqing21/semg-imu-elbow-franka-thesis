# Evaluation definitions

All angles below are in degrees. MAE is the mean absolute difference between the two explicitly named signals.

- **RQ1:** fusion/IMU/sEMG elbow MAE = 3.60/4.03/14.77 on 216 complete validation trials (43,987 frames). Participants also occur in training. In the combined shoulder–elbow task, IMU-to-fusion error drops from 5.84 to 4.37. The baselines are separately trained and do not have identical parameter counts.
- **RQ2:** with the same weights, reference and 41,542 scored frames, full context gives 3.60 and observed history gives 9.70. The repeated rounded 3.60 does not mean this is the same frame set as RQ1. Online calibration, filtering and selected-output policies are additional stages.
- **Stored replay:** two motion categories, five replays each, all ten completed. Camera-to-robot shoulder/elbow MAE = 5.10/12.63.
- **Live Gazebo:** A01–A03 full-interval robot/camera elbow MAE = 7.77/10.50/16.93. Across A01–A04, robot/bridge-target elbow MAE = 1.46–2.98. A04 illustrates that the planar mapping lacks an independent azimuth command. Auxiliary XYZ coordinates are signed but do not drive Cartesian control.
- **Physical FR3:** S01 combined motion, S02 isolated elbow and S03 elevated-shoulder elbow completed buffered execution. Robot/buffered-goal elbow MAE = 2.65/2.96/3.00. Selected-output/camera MAE = 8.88/7.01/7.44 under each declared reference policy. These are different error layers.
- **Phase dependence:** the physical reference-flexion ≥10° subsets have selected-output/camera errors of 14.87–32.23, larger than the full-interval averages. S03 is a selected representative recording, not an unbiased repetition estimate.
- **Timing:** S01's source backlog reaches 47.75 s. This measures source/playback separation, not network transit latency. S02 full-interval retimed camera-to-robot error is not estimated because source correspondence coverage is insufficient; its camera/output comparison remains available.

The final thesis supplies the detailed pairing, reference, calibration and interval definitions. No unseen-participant result, Cartesian tracking accuracy, or synchronous low-latency physical following claim is made. Aggregate configurations remain in `model_training/weights`; participant-level data and time series are not distributed here.
