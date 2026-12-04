import json
from pathlib import Path
import tempfile
import unittest
from receiver import read_controller_status


class FeedbackTests(unittest.TestCase):
    def test_concurrent_new_status_is_evaluated_after_read(self):
        row=dict(controller_state='following',monotonic_s=100.001,feedback_monotonic_s=100.001)
        row.update({k:1. for k in ('actual_j4_rad','actual_j6_rad','target_j4_rad','target_j6_rad','zero_j4_rad','zero_j6_rad')})
        class ConcurrentFile:
            def read_text(self):return json.dumps(row)
        # The status writer runs between timestamp capture and file read.
        state,feedback=read_controller_status(ConcurrentFile(),100.,True,clock=lambda:100.002)
        self.assertEqual(state,'following');self.assertIsNotNone(feedback)
        state,feedback=read_controller_status(ConcurrentFile(),100.,True,clock=lambda:101.)
        self.assertEqual(state,'controller_status_stale');self.assertIsNone(feedback)

    def test_preview_does_not_invent_robot_feedback(self):
        self.assertEqual(read_controller_status(None,100.,False),('preview_only',None))

    def test_fresh_status_cannot_refresh_stale_actual_joint_feedback(self):
        row=dict(controller_state='following',monotonic_s=100.,feedback_monotonic_s=98.)
        row.update({k:1. for k in ('actual_j4_rad','actual_j6_rad','target_j4_rad','target_j6_rad','zero_j4_rad','zero_j6_rad')})
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'status.json';p.write_text(json.dumps(row))
            self.assertEqual(read_controller_status(p,100.1,True),('following',None))
            row['feedback_monotonic_s']=100.;p.write_text(json.dumps(row))
            self.assertIsNotNone(read_controller_status(p,100.1,True)[1])
            self.assertEqual(read_controller_status(p,101.,True),('controller_status_stale',None))
