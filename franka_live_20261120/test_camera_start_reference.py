import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock
from types import SimpleNamespace
from camera_reference import CameraStartReference,capture_start_reference,relative_comparison
from dynamic_reference import select_dynamic_ninety
from multimodal_dataset_recorder.camera import DepthAngleWorker
from realtime_device_package.ground_truth_worker import apply_preview_reference


class CameraStartTests(unittest.TestCase):
    def samples(self):
        return [dict(timestamp_s=10+i*.05,valid=True,shoulder_deg=25.,elbow_deg=30.) for i in range(31)]

    def test_stationary_nonzero_start_is_preserved_as_reference(self):
        rows=self.samples();before=copy.deepcopy(rows)
        reference=capture_start_reference(rows,10.,11.5)
        self.assertEqual(reference.elbow_deg,30.);self.assertEqual(reference.shoulder_deg,25.)
        self.assertEqual(rows,before)
        self.assertFalse(reference.as_record()['anatomical_angle_accuracy_verified'])

    def test_invalid_stale_or_moving_samples_never_define_a_zero(self):
        self.assertIsNone(capture_start_reference(self.samples(),10.,12.2))
        rows=self.samples();rows[20]['valid']=False
        self.assertIsNone(capture_start_reference(rows,10.,11.5))
        rows=self.samples()
        for i,row in enumerate(rows):row['elbow_deg']=i
        self.assertIsNone(capture_start_reference(rows,10.,11.5))
        self.assertIsNone(capture_start_reference(self.samples(),11.,11.5))

    def test_relative_fields_do_not_overwrite_raw_measurement_or_errors(self):
        zero=capture_start_reference(self.samples(),10.,11.5)
        record=dict(gt_elbow_deg=120.,gt_shoulder_deg=40.,selected_elbow_deg=89.,model_elbow_error_deg=-50.)
        before=dict(record);out=relative_comparison(record,zero)
        self.assertEqual(record,before);self.assertEqual(out['gt_elbow_deg'],120.)
        self.assertEqual(out['gt_elbow_relative_deg'],90.)
        self.assertEqual(out['gt_shoulder_relative_deg'],15.)
        self.assertEqual(out['mapped_minus_camera_relative_deg'],-1.)
        self.assertEqual(out['model_elbow_error_deg'],-50.)

    def test_relative90_triggers_at_raw120_not_raw90(self):
        zero=capture_start_reference(self.samples(),10.,11.5)
        def row(original):
            return relative_comparison(dict(timestamp_s=12.,valid=True,model_elbow_deg=50.,
                gt_elbow_deg=original,gt_shoulder_deg=25.,alignment_delta_s=.01),zero)
        with self.assertRaises(ValueError):
            select_dynamic_ninety([row(90.)],shoulder_field=None,elbow_field='gt_elbow_relative_deg')
        anchor,evidence=select_dynamic_ninety([row(120.)],shoulder_field=None,elbow_field='gt_elbow_relative_deg')
        self.assertEqual(anchor.model_deg,50.)
        self.assertEqual(evidence['camera_elbow_reference_field'],'gt_elbow_relative_deg')
        self.assertEqual(evidence['selected_frames'][0]['gt_elbow_deg'],120.)

    def test_preview_subtraction_does_not_change_camera_geometry(self):
        camera=DepthAngleWorker.__new__(DepthAngleWorker);camera.use_zero_calibration=False
        camera.preview_start_reference=None
        camera.set_preview_start_reference(25.,30.)
        self.assertEqual(camera.preview_angles(25.,120.),(0.,90.,'START-REL'))
        points=dict(right_shoulder=(0,0,0),right_elbow=(0,1,0),right_wrist=(0,2,0))
        self.assertEqual(camera.reference_angles(points),(0.,0.))
        with self.assertRaises(ValueError):camera.set_preview_start_reference(float('nan'),30.)

    def test_preview_reference_file_is_explicit_and_display_only(self):
        reference=capture_start_reference(self.samples(),10.,11.5)
        camera=SimpleNamespace(set_preview_start_reference=Mock());emit=Mock()
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            self.assertFalse(apply_preview_reference(camera,root,emit))
            (root/'camera_relative_reference.json').write_text(json.dumps(reference.as_record()),encoding='utf-8')
            self.assertTrue(apply_preview_reference(camera,root,emit))
            camera.set_preview_start_reference.assert_called_once_with(25.,30.)
            metadata=json.loads((root/'preview_reference_mode.json').read_text())
            self.assertEqual(metadata['measurement'],'original camera geometry preserved')


if __name__=='__main__':unittest.main()
