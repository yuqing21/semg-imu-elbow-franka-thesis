import json
import math
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from one_button import ActionFlow,source_is_neutral
from multimodal_dataset_recorder.camera import DepthAngleWorker
from realtime_device_package.ground_truth_worker import begin_uncalibrated_reference


class NoCameraZeroTests(unittest.TestCase):
    def test_ready_camera_begins_without_zero_event_or_request(self):
        camera=SimpleNamespace(ready_event=threading.Event(),begin=Mock(),
                               zero_ready_event=threading.Event(),request_zero_calibration=Mock())
        with tempfile.TemporaryDirectory() as path:
            output=Path(path);emit=Mock()
            self.assertFalse(begin_uncalibrated_reference(camera,output,emit))
            camera.begin.assert_not_called()
            camera.ready_event.set()
            self.assertTrue(begin_uncalibrated_reference(camera,output,emit))
            camera.begin.assert_called_once_with(0.)
            camera.request_zero_calibration.assert_not_called()
            self.assertFalse(camera.zero_ready_event.is_set())
            self.assertFalse((output/'zero').exists())
            self.assertFalse(json.loads((output/'reference_mode.json').read_text())['camera_zero_applied'])

    def test_no_zero_elbow_retains_original_segment_angle(self):
        v=SimpleNamespace(use_zero_calibration=False,baseline_upper_direction=(1,0,0),
                          baseline_forearm_direction=(0,1,0))
        angle=math.radians(20.)
        points=dict(right_shoulder=(0,0,0),right_elbow=(0,1,0),
                    right_wrist=(math.sin(angle),1+math.cos(angle),0))
        shoulder,elbow=DepthAngleWorker.reference_angles(v,points)
        self.assertAlmostEqual(shoulder,0.)
        self.assertAlmostEqual(elbow,20.)  # No subtraction of a recorded camera pose.

    def test_camera_absence_does_not_block_combined_start_or_finish(self):
        flow=ActionFlow(0,walk_seconds=0)
        flow.tick(0);flow.tick(1,imu_ready=True);flow.tick(2,zero_ready=True)
        for now in (3,5,8):
            neutral=source_is_neutral(dict(timestamp_s=now-.1,mapping_valid=True,
                                          mapping_shoulder_deg=0.,mapping_elbow_deg=0.),now)
            action=flow.tick(now,neutral=neutral,robot_ready=True)
        self.assertEqual(action,'start_stream')
        flow.tick(9,controller_state='following',motion=True)
        flow.tick(10,controller_state='following',neutral=True)
        self.assertEqual(flow.tick(13,controller_state='following',neutral=True),'seal')
        self.assertFalse(source_is_neutral(dict(timestamp_s=1,mapping_valid=True,
                                                mapping_shoulder_deg=0,mapping_elbow_deg=0),10))
