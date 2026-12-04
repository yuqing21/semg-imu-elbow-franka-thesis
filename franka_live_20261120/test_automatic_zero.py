import unittest
from unittest.mock import patch
from types import SimpleNamespace
from windows_viewer import NetworkViewer


class AutomaticZeroTests(unittest.TestCase):
    def viewer(self):
        v=NetworkViewer.__new__(NetworkViewer)
        v.capture_after_timestamp=0.;v.capture_samples=[];v.elbow_zero_anchor=None;v.phase='capture_zero'
        v.calibration_var=SimpleNamespace(set=lambda text:None)
        v.rows=[];v._write_display_log=v.rows.append
        return v

    def message(self,t):
        features={f'gyro_{a}_deg_s_2':0. for a in 'xyz'}
        features.update({f'acc_{a}_m_s2_2':9.80665 if a=='y' else 0. for a in 'xyz'})
        return dict(timestamp_s=t,result_latency_ms=150.,features=features,
                    result=dict(valid=True,buffer_frames=200,elbow_deg=10.))

    def test_stable_150ms_outputs_create_measured_ten_degree_baseline(self):
        v=self.viewer()
        for i in range(32):
            m=self.message(5.+i*.05)
            with patch('windows_viewer.time.monotonic',return_value=m['timestamp_s']+.15):
                v._collect_automatic_zero(m)
            if v.elbow_zero_anchor:break
        self.assertIsNotNone(v.elbow_zero_anchor)
        self.assertEqual(v.elbow_zero_anchor.model_deg,10.)
        self.assertEqual(v.phase,'calibration_ninety_ready')

    def test_stale_or_moving_windows_reset_without_advancing(self):
        for stale in (True,False):
            v=self.viewer();v.capture_samples=[(5.,10.)]
            m=self.message(5.05)
            if not stale:m['features']['gyro_x_deg_s_2']=15.
            with patch('windows_viewer.time.monotonic',return_value=5.05+(.3 if stale else .1)):
                v._collect_automatic_zero(m)
            self.assertFalse(v.capture_samples)
            self.assertIsNone(v.elbow_zero_anchor)
            self.assertEqual(v.phase,'capture_zero')
