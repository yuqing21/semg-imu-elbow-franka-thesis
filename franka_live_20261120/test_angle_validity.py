import math
import tkinter as tk
import unittest
from unittest.mock import patch
import windows_viewer as viewer
from elbow_calibration import CalibrationAnchor


class NoNetwork:
    def __init__(self):self.frames=[]
    def submit(self,record,*args,**kwargs):self.frames.append(dict(record))


class Silent:
    def say(self,text):pass


class AngleValidityTests(unittest.TestCase):
    def setUp(self):
        self.root=tk.Tk();self.root.withdraw()
        with patch.object(viewer,'Sender',NoNetwork),patch.object(viewer,'VoiceCues',Silent):
            self.app=viewer.NetworkViewer(self.root)
        v=self.app;v.phase='running';v.session_demo=False
        v.active_mapping=viewer.ExperimentMapping(viewer.COMBINED,viewer.RELATIVE)
        v.elbow_zero_anchor=CalibrationAnchor(20.,30,1.5,1.,90.)
        v.zero_only_ready=True;v.calibration_revision=1
        v.imu_zero_vector=(0.,-9.80665,0.);v.orientation_zero=(1.,0.,0.,0.)

    def tearDown(self):self.root.destroy()

    def message(self):
        return dict(timestamp_s=100.,result_latency_ms=80.,imu_orientation_wxyz=None,
                    features={f'acc_{a}_m_s2_2':-9.80665 if a=='y' else 0. for a in 'xyz'},
                    result=dict(valid=True,buffer_frames=200,elbow_deg=35.,inference_ms=45.,wrist_rel_xyz_m=[0,0,0]))

    def test_missing_visual_quaternion_keeps_valid_angle_mapping(self):
        self.app._handle_message(self.message())
        mapped=[r for r in self.app.sender.frames if r.get('mapping_valid')]
        self.assertTrue(mapped)
        self.assertAlmostEqual(mapped[-1]['mapping_elbow_deg'],15.)
        self.assertTrue(any(r.get('event')=='3d_orientation_missing' for r in self.app.sender.frames))
        pose=[r for r in self.app.sender.frames if r.get('event')=='3d_pose'][-1]
        self.assertFalse(pose['orientation_valid'])
        self.assertEqual(pose['source'],'angle_based_planar_fallback')

    def test_invalid_acceleration_still_rejects_control_mapping(self):
        m=self.message();m['features']['acc_x_m_s2_2']=None
        self.app._handle_message(m)
        self.assertFalse(any(r.get('mapping_valid') for r in self.app.sender.frames))
        self.assertTrue(any(r.get('valid') is False for r in self.app.sender.frames))
