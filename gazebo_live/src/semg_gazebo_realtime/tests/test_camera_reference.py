"""Camera reference/calibration logic without camera SDK, GUI, GPU or ROS."""
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
import unittest

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'input_app'))
sys.path.insert(0,str(ROOT/'camera_support'))
from camera_reference import capture_start_reference, capture_display_start_reference, CameraStartReference
from dynamic_reference import select_dynamic_ninety
from elbow_calibration import CalibrationAnchor
from linux_viewer import LinuxViewer
from multimodal_dataset_recorder.camera import camera_frame_source


class ReferenceTests(unittest.TestCase):
    def samples(self):
        return [dict(timestamp_s=10+i*.05,valid=True,shoulder_deg=30.,elbow_deg=25.) for i in range(30)]

    def test_reference_keeps_nonzero_camera_offset(self):
        reference=capture_start_reference(self.samples(),10.,11.5)
        self.assertIsNotNone(reference)
        self.assertEqual(reference.elbow_deg,25.)
        self.assertFalse(reference.as_record()['anatomical_angle_accuracy_verified'])

    def test_invalid_or_stale_suffix_cannot_supply_start_reference(self):
        samples=self.samples();samples[-2]['valid']=False
        self.assertIsNone(capture_start_reference(samples,10.,11.5))
        self.assertIsNone(capture_start_reference(self.samples(),10.,12.1))

    def test_slow_display_reference_uses_only_the_confirmed_hold(self):
        samples = [dict(timestamp_s=10 + i*.48, valid=True, shoulder_deg=32., elbow_deg=27.)
                   for i in range(5)]
        samples.append(dict(timestamp_s=12.1, valid=True, shoulder_deg=70., elbow_deg=80.))
        self.assertIsNone(capture_start_reference(samples, 10., 12.))
        reference = capture_display_start_reference(samples, 10., 12.)
        self.assertEqual((reference.shoulder_deg, reference.elbow_deg), (32., 27.))
        self.assertLessEqual(reference.end_s, 12.)
        samples[2]['valid'] = False
        self.assertIsNone(capture_display_start_reference(samples, 10., 12.))

    def test_rgb_capture_continues_while_pose_consumer_is_idle(self):
        recorded = []
        recorded_ten = threading.Event()
        stop = threading.Event()

        class Camera:
            frame = 0

            def capture(self):
                time.sleep(.002)
                self.frame += 1
                return SimpleNamespace(rgb=None, frame_number=self.frame, camera_timestamp_ms=self.frame)

        def record(rgb, timestamp, frame, camera_timestamp):
            recorded.append(frame)
            if frame >= 10:
                recorded_ten.set()

        with camera_frame_source(Camera(), SimpleNamespace(add=record), stop) as read:
            self.assertTrue(recorded_ten.wait(1))
            frame, timestamp = read()
            self.assertGreaterEqual(frame.frame_number, 9)
            self.assertGreater(timestamp, 0)
            stop.set()
            self.assertIsNone(read())
        self.assertEqual(recorded, list(range(1, len(recorded) + 1)))

    def test_relative90_accepts_large_raw_offset_and_records_shoulder(self):
        record=dict(timestamp_s=20.,model_elbow_deg=62.,gt_elbow_deg=115.,
                    gt_elbow_relative_deg=90.,gt_shoulder_deg=30.,alignment_delta_s=.02,valid=True)
        anchor,evidence=select_dynamic_ninety([record],shoulder_field=None,elbow_field='gt_elbow_relative_deg')
        self.assertEqual(anchor.model_deg,62.)
        self.assertEqual(evidence['upper_arm_policy'],'record_only_fixed_robot_shoulder')
        with self.assertRaises(ValueError):select_dynamic_ninety([record],shoulder_field=None)
        record['alignment_delta_s']=.1
        with self.assertRaises(ValueError):select_dynamic_ninety([record],shoulder_field=None,elbow_field='gt_elbow_relative_deg')

    def test_camera_fit_uses_model_peak_and_exports_relative_reference(self):
        obj=LinuxViewer.__new__(LinuxViewer)
        obj.ninety_reference='camera';obj.dynamic_ninety=True
        obj.dynamic_shoulder_field=None;obj.dynamic_elbow_field='gt_elbow_relative_deg'
        obj.dynamic_pairs=[dict(timestamp_s=20+i*.03,model_elbow_deg=m,gt_elbow_deg=115.,
            gt_elbow_relative_deg=90.,gt_shoulder_deg=30.,alignment_delta_s=.02,valid=True) for i,m in enumerate((60.,62.))]
        obj.elbow_zero_anchor=CalibrationAnchor(35.,40,1.5,2.,10.)
        obj.camera_zero=CameraStartReference(30.,25.,30,10.,11.5,1.,1.)
        obj.calibration_revision=0;obj.imu_zero_vector=(0,0,9.8);obj.orientation_zero=None
        obj.dynamic_start=19.;obj.dynamic_end=40.;obj.display_log_path=None
        obj.calibration_var=type('Variable',(),{'set':lambda self,x:None})()
        obj.status_var=obj.calibration_var
        obj.elbow_filter=type('Filter',(),{'reset':lambda self:None})()
        records=[];obj._write_display_log=records.append;obj._update_calibration_buttons=lambda:None
        obj._finish_dynamic_ninety()
        self.assertEqual(obj.phase,'return_ready')
        self.assertAlmostEqual(obj.elbow_calibration.apply(35.),0.)
        self.assertAlmostEqual(obj.elbow_calibration.apply(62.),90.)
        self.assertEqual(records[0]['reference']['source'],'stationary_start_and_camera_relative90_dynamic')
        self.assertEqual(records[0]['dynamic_evidence']['selected_model_deg'],62.)


if __name__=='__main__':unittest.main()
