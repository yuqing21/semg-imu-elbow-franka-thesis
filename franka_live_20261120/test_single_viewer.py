import tkinter as tk
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
import windows_viewer as viewer
from network_sender import HELLO_INTERVAL_S
from elbow_calibration import CalibrationAnchor,TwoPointElbowCalibration
from camera_reference import CameraStartReference


class OfflineSender:
    status='offline';feedback=None;feedback_received=0.;controller_received=0.;controller_state=None
    def new_trial(self):pass
    def submit(self,*args,**kwargs):pass
    def seal(self,return_to_zero=False):self.sealed=return_to_zero
    def finish_completed(self):self.completed=True
    def close(self):pass


class SingleViewerTests(unittest.TestCase):
    def setUp(self):
        self.root=tk.Tk();self.root.withdraw()
        with patch.object(viewer,'Sender',OfflineSender),patch.object(viewer,'VoiceCues',lambda:SimpleNamespace(say=Mock())):
            self.app=viewer.NetworkViewer(self.root)
        self.app.experiment_var.set('单独屈肘：标定显示值')
        self.app.reference_var.set('相机动态90°');self.app.settings_changed()
        self.app._write_display_log=Mock();self.app._start_gt=Mock();self.app._stop_gt=Mock()

    def tearDown(self):self.root.destroy()

    def start(self):
        def acquisition_stub(app):
            app.process=SimpleNamespace(poll=lambda:None)
            app.session_demo=False
        with patch.object(viewer.RealtimeViewer,'start',acquisition_stub),patch.object(viewer.messagebox,'askyesno') as confirm:
            self.app.start();confirm.assert_not_called()

    def test_one_click_starts_camera_and_flow_with_default_one_repetition(self):
        self.start();app=self.app
        self.assertIsInstance(app.auto_flow,viewer.SingleElbowFlow)
        self.assertIsNone(app.auto_flow.record_seconds)
        self.assertTrue(app.auto_flow.one_repetition)
        self.assertEqual(app.duration_var.get(),'600')
        self.assertIn('单屈肘',str(app.top_start_button['text']))
        self.assertIn('单屈肘',str(app.start_button['text']))
        app._start_gt.assert_called_once()

    def test_gui_preparation_stream_and_timer_complete_without_more_clicks(self):
        app=self.app;self.start()
        app.auto_flow=viewer.SingleElbowFlow(0,walk_seconds=0)
        app.gt_process=SimpleNamespace(poll=lambda:None)
        def tick(now,state=None):
            app.sender.controller_state=state;app.sender.controller_received=now
            app.sender.feedback=dict(actual_j4_rad=0.,actual_j6_rad=0.,zero_j4_rad=0.,zero_j6_rad=0.)
            if app.last_mapped:app.last_mapped['timestamp_s']=now
            with patch('windows_viewer.time.monotonic',return_value=now):app._automatic_tick()
        tick(0);self.assertEqual(app.phase,'zeroing')
        app.phase='calibration_zero_ready'
        tick(1);self.assertEqual(app.phase,'capture_zero')
        app.elbow_zero_anchor=CalibrationAnchor(10.,31,1.5,1.,7.5)
        app.phase='calibration_ninety_ready';app.last_gt=dict(valid=True,timestamp_s=8.)
        for i in range(31):app.gt_matcher.add(dict(valid=True,timestamp_s=6.5+i*.05,shoulder_deg=25.,elbow_deg=30.))
        with patch.object(viewer.messagebox,'askyesno') as confirm:
            tick(8);confirm.assert_not_called()
        self.assertEqual(app.phase,'capture_ninety')
        self.assertEqual(app.camera_zero.elbow_deg,30.)
        self.assertEqual(app.dynamic_elbow_field,'gt_elbow_relative_deg')
        self.assertEqual(app.dynamic_start,13.);self.assertEqual(app.dynamic_end,33.)
        self.assertIsNone(app.dynamic_shoulder_field)
        tick(13);self.assertEqual(app.auto_flow.stage,'ninety_move')
        app.elbow_calibration=TwoPointElbowCalibration.fit(app.elbow_zero_anchor,CalibrationAnchor(50.,1,0.,0.,20.),allow_single_ninety=True)
        app.calibration_revision=1;app.phase='return_ready';app.dynamic_ninety=False
        app.last_mapped=dict(timestamp_s=34.,mapping_valid=True,mapping_shoulder_deg=0.,mapping_elbow_deg=0.,filtered_shoulder_deg=0.)
        for now in (34,36,39):tick(now,'holding_zero_waiting_windows')
        self.assertEqual(app.phase,'running')
        tick(40,'following');self.assertEqual(app.auto_flow.record_started,40.)
        tick(50,'following');tick(60,'following')
        self.assertEqual(app.phase,'draining');self.assertTrue(app.sender.sealed)
        tick(61,'settling_completed_path')
        self.assertEqual(app.auto_flow.stage,'drain')
        tick(62,'completed_path')
        self.assertEqual(app.auto_flow.stage,'done');self.assertTrue(app.sender.completed)
        self.assertIn('已完成',app.status_var.get())
        self.assertGreaterEqual(app._stop_gt.call_count,2)

    def test_gui_one_rep_uses_camera_for_finish_and_preserves_mapping(self):
        self.start();app=self.app
        app.auto_flow.stage='stream';app.phase='running'
        app.camera_zero=CameraStartReference(25.,30.,31,1.,2.,0.,0.)
        app.sender.controller_state='following'
        def tick(now,angle,mapped):
            app.sender.controller_received=now
            app.last_gt=dict(valid=True,timestamp_s=now,elbow_deg=angle+30.)
            app.last_mapped=dict(timestamp_s=now,mapping_valid=True,mapping_shoulder_deg=0.,
                                 mapping_elbow_deg=mapped,filtered_shoulder_deg=0.)
            with patch('windows_viewer.time.monotonic',return_value=now):app._automatic_tick()
        tick(10.,0.,0.)
        for i in range(5):tick(11.+i*.1,60.,50.)
        for i in range(20):tick(12.+i*.1,60.,0.)
        self.assertEqual(app.phase,'running')  # Model decay while held is not a return.
        for i in range(20):tick(15.+i*.1,0.,0.)
        self.assertEqual(app.phase,'draining');self.assertTrue(app.sender.sealed)
        self.assertEqual(app.auto_flow.finish_reason,'camera_cycle_complete')
        self.assertTrue(app.auto_flow.decoded_motion_seen)

    def test_locked_mapping_does_not_hide_upper_arm_motion_in_start_gate(self):
        self.start();app=self.app
        app.auto_flow.stage='ready'
        app.elbow_calibration=object()
        app.last_mapped=dict(timestamp_s=10.,mapping_valid=True,mapping_shoulder_deg=0.,mapping_elbow_deg=0.,filtered_shoulder_deg=20.)
        app.sender.controller_state='holding_zero_waiting_windows';app.sender.controller_received=10.
        app.sender.feedback=dict(actual_j4_rad=0.,actual_j6_rad=0.,zero_j4_rad=0.,zero_j6_rad=0.)
        with patch('windows_viewer.time.monotonic',return_value=10.):app._automatic_tick()
        self.assertEqual(app.auto_flow.stage,'ready');self.assertIsNone(app.auto_flow.since)

    def test_combined_preparation_countdown_survives_status_poll_latency(self):
        app=self.app
        app.experiment_var.set('肩肘联合：模型原值');app.settings_changed();self.start()
        app.auto_flow.stage='ready';app.zero_only_ready=True
        app.sender.controller_state='holding_zero_waiting_windows'
        app.sender.feedback=dict(actual_j4_rad=0.,actual_j6_rad=0.,zero_j4_rad=0.,zero_j6_rad=0.)
        # Worst-phase arrival plus100ms network delay. Status cadence must leave
        # room inside the freshness gate for a full neutral countdown.
        for i in range(52):
            now=10+i*.1
            app.sender.controller_received=now-HELLO_INTERVAL_S-.1
            app.last_mapped=dict(timestamp_s=now-.1,mapping_valid=True,mapping_shoulder_deg=0.,mapping_elbow_deg=0.)
            with patch('windows_viewer.time.monotonic',return_value=now):app._automatic_tick()
        self.assertEqual(app.phase,'running')

    def camera_capture(self):
        app=self.app;app.active_mapping=app.selected_mapping();app.active_reference='相机动态90°'
        app.auto_flow=viewer.SingleElbowFlow(0)
        app.imu_zero_vector=(0.,-9.80665,0.);app.orientation_zero=(1.,0.,0.,0.)
        app.elbow_zero_anchor=CalibrationAnchor(10.,31,1.5,1.,7.5)
        app.camera_zero=CameraStartReference(25.,30.,31,6.,7.5,0.,0.)
        app._begin_automatic_ninety(8.)
        return app

    def camera_pair(self,model=40.,elbow=90.,timestamp=14.):
        return dict(timestamp_s=timestamp,valid=True,model_elbow_deg=model,gt_elbow_deg=elbow+30.,gt_elbow_relative_deg=elbow,
                    gt_shoulder_deg=25.,imu_shoulder_deg=20.,alignment_delta_s=.01)

    def test_camera90_records_immediately_without_hold_or_upper_arm_gate(self):
        app=self.camera_capture();app.dynamic_pairs=[self.camera_pair()]
        with patch('windows_viewer.time.monotonic',return_value=14.):app._try_camera_ninety_capture()
        self.assertEqual(app.phase,'return_ready')
        self.assertAlmostEqual(app.elbow_calibration.ninety.model_deg,40.)
        self.assertFalse(app.dynamic_ninety)
        events=[call.args[0]['event'] for call in app._write_display_log.call_args_list]
        self.assertIn('camera_ninety_observed',events);self.assertIn('camera_ninety_auto_capture',events)
        self.assertLess(14.,app.dynamic_end)  # No wait until the maximum20second window.

    def test_detected90_does_not_create_gain_from_tiny_model_span(self):
        app=self.camera_capture();app.dynamic_pairs=[self.camera_pair(model=11.)]
        app._try_camera_ninety_capture()
        self.assertIsNone(app.elbow_calibration);self.assertEqual(app.phase,'capture_ninety')
        self.assertTrue(app.auto_ninety_observed)
        app.dynamic_pairs.append(self.camera_pair(model=35.,timestamp=15.))
        app._try_camera_ninety_capture()
        self.assertEqual(app.phase,'return_ready');self.assertAlmostEqual(app.elbow_calibration.gain,3.6)

    def test_camera_angle_outside90_band_never_auto_captures(self):
        app=self.camera_capture();app.dynamic_pairs=[self.camera_pair(elbow=70.)]
        app._try_camera_ninety_capture()
        self.assertFalse(app.auto_ninety_observed);self.assertIsNone(app.elbow_calibration)


if __name__=='__main__':unittest.main()
