import copy
import unittest
from experiment_mapping import ExperimentMapping,MappingComparison,SINGLE,COMBINED,DIRECT,RELATIVE


class MappingTests(unittest.TestCase):
    def frame(self):
        return dict(valid=True,filtered_shoulder_deg=30.,model_elbow_deg=65.,filtered_elbow_deg=90.)

    def test_single_uses_calibrated_display_without_remapping_model(self):
        row=self.frame();before=copy.deepcopy(row)
        out=ExperimentMapping(SINGLE).apply(row,20.)
        self.assertEqual(out['mapping_elbow_deg'],90.);self.assertEqual(row,before)
        self.assertEqual(out['mapping_shoulder_deg'],0.)
        self.assertEqual(out['human_shoulder_deg'],30.)
        self.assertEqual(out['shoulder_control_policy'],'fixed_robot_zero')

    def test_combined_direct_keeps_raw_including_offset(self):
        out=ExperimentMapping(COMBINED,DIRECT).apply(self.frame(),20.)
        self.assertEqual(out['mapping_elbow_deg'],65.)
        self.assertEqual(out['mapping_id'],'combined_model_direct')

    def test_combined_relative_uses_measured_not_fixed_offset(self):
        p=ExperimentMapping(COMBINED,RELATIVE)
        self.assertEqual(p.apply(self.frame(),20.)['mapping_elbow_deg'],45.)
        self.assertEqual(p.apply(self.frame(),27.)['mapping_elbow_deg'],38.)
        row=self.frame();row['model_elbow_deg']=27.
        self.assertEqual(p.apply(row,27.)['mapping_elbow_deg'],0.)

    def test_missing_zero_invalid_data_and_nan_do_not_make_targets(self):
        for profile in (ExperimentMapping(),ExperimentMapping(COMBINED,DIRECT),ExperimentMapping(COMBINED,RELATIVE)):
            self.assertFalse(profile.apply(self.frame(),None)['mapping_valid'])
            self.assertFalse(profile.apply(dict(self.frame(),valid=False),20.)['mapping_valid'])
            self.assertFalse(profile.apply(dict(self.frame(),model_elbow_deg=float('nan')),20.)['mapping_valid'])

    def test_mapping_is_immutable(self):
        from dataclasses import FrozenInstanceError
        p=ExperimentMapping()
        with self.assertRaises(FrozenInstanceError):p.mode=COMBINED

    def test_selected_mapping_gt_error_preserves_original_error(self):
        class Base:
            samples=[]
            def compare(self,*args):return dict(valid=True,gt_elbow_deg=70.,model_elbow_error_deg=-5.,display_elbow_error_deg=20.)
        cache={10.:dict(ExperimentMapping(COMBINED,RELATIVE).apply(self.frame(),20.))}
        cache[10.]['raw_shoulder_deg']=7.
        out=MappingComparison(Base(),cache).compare(10.,{},None)
        self.assertEqual(out['selected_elbow_deg'],45.)
        self.assertEqual(out['selected_elbow_error_deg'],-25.)
        self.assertEqual(out['model_elbow_error_deg'],-5.)
        self.assertEqual(out['display_elbow_error_deg'],20.)
        self.assertEqual(out['imu_shoulder_deg'],7.)
