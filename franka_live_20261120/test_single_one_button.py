"""Single-person calibration and end-of-trial regressions; no device connection."""
import unittest
from one_button import SingleElbowFlow


class SingleFlowTests(unittest.TestCase):
    def prepare(self,record_seconds=60.):
        f=SingleElbowFlow(0,record_seconds=record_seconds)
        self.assertIsNone(f.tick(14))
        self.assertEqual(f.tick(15),'start_imu')
        self.assertEqual(f.tick(16,imu_ready=True),'capture_zero')
        self.assertIsNone(f.tick(23,zero_ready=True))
        self.assertEqual(f.stage,'reference_wait')
        self.assertEqual(f.tick(24,reference_ready=True),'capture_ninety')
        self.assertEqual(f.stage,'ninety_prepare')
        f.tick(28);self.assertEqual(f.stage,'ninety_prepare')
        f.tick(29);self.assertEqual(f.stage,'ninety_move')
        f.tick(50,ninety_ready=True);self.assertEqual(f.stage,'ready')
        return f

    def start_follow(self,f):
        f.tick(60,neutral=True,robot_ready=True)
        f.tick(62,neutral=True,robot_ready=True)
        self.assertEqual(f.stage,'countdown')
        self.assertEqual(f.tick(65,neutral=True,robot_ready=True),'start_stream')
        for t in (66,70,100):f.tick(t,controller_state='holding_zero_waiting_windows')
        self.assertIsNone(f.record_started)
        f.tick(101,controller_state='following')
        self.assertEqual(f.record_started,101)

    def test_one_click_calibrate_follow_60seconds_drain_complete(self):
        f=self.prepare();self.start_follow(f)
        # Holding-induced model drop is never an end-of-movement detector.
        for t in range(102,150):
            self.assertIsNone(f.tick(t,neutral=True,controller_state='following'))
        self.assertEqual(f.tick(151,controller_state='following'),'finish_warning')
        self.assertIsNone(f.tick(160,controller_state='following'))
        self.assertEqual(f.tick(161,controller_state='following'),'seal')
        self.assertEqual(f.stage,'drain')
        self.assertIsNone(f.tick(165,controller_state='finishing_buffer'))
        self.assertIsNone(f.tick(170,controller_state='settling_completed_path'))
        self.assertEqual(f.tick(171,controller_state='completed_path'),'complete')

    def test_missing_camera_aborts_without_streaming(self):
        f=SingleElbowFlow(0,walk_seconds=0)
        f.tick(0);f.tick(1,imu_ready=True);f.tick(2,zero_ready=True)
        self.assertIsNone(f.tick(31))
        self.assertEqual(f.tick(32),'abort')
        self.assertEqual(f.stage,'failed')
        self.assertIn('参考相机',f.failure_reason)
        self.assertIsNone(f.tick(40,reference_ready=True))

    def test_failed_ninety_never_streams_and_never_auto_retries(self):
        f=SingleElbowFlow(0,walk_seconds=0)
        f.tick(0);f.tick(1,imu_ready=True)
        f.tick(2,zero_ready=True,reference_ready=True)
        self.assertEqual(f.tick(16,calibration_failed=True),'abort')
        self.assertIsNone(f.tick(17,ninety_ready=True,neutral=True,robot_ready=True))

    def test_calibration_or_initial_pose_never_drives_robot(self):
        f=self.prepare()
        for t in range(51,80):
            self.assertIsNone(f.tick(t,neutral=False,robot_ready=True))
        self.assertEqual(f.stage,'ready')
        self.assertIsNone(f.record_started)
        f.tick(80,neutral=True,robot_ready=True);f.tick(82,neutral=True,robot_ready=True)
        f.tick(83,neutral=False,robot_ready=True)
        self.assertEqual(f.stage,'ready')

    def test_fault_during_drain_still_aborts(self):
        f=self.prepare();f.stage='drain'
        self.assertEqual(f.tick(50,controller_state='braking_latched'),'abort')

    def test_slow_ninety_reference_can_arrive_after_old_eight_second_window(self):
        f=SingleElbowFlow(0,walk_seconds=0)
        f.tick(0);f.tick(1,imu_ready=True)
        self.assertEqual(f.tick(2,zero_ready=True,reference_ready=True),'capture_ninety')
        f.tick(7);self.assertEqual(f.stage,'ninety_move')
        self.assertIsNone(f.tick(22))  #15seconds of motion, still inside new window.
        f.tick(28,ninety_ready=True)
        self.assertEqual(f.stage,'ready')

    def test_manual_end_is_opt_in_and_timer_options_are_validated(self):
        f=self.prepare(record_seconds=None);self.start_follow(f)
        self.assertIsNone(f.tick(500,neutral=True,controller_state='following'))
        for value in (0.,float('nan'),301.):
            with self.assertRaises(ValueError):SingleElbowFlow(0,record_seconds=value)

    def one_rep(self):
        f=SingleElbowFlow(0,record_seconds=None,one_repetition=True)
        f.stage='stream';f.tick(10,controller_state='following')
        return f

    def observe(self,f,t,angle,neutral=True,motion=False):
        return f.tick(t,controller_state='following',camera_relative_elbow=angle,
                      camera_timestamp=t,neutral=neutral,motion=motion)

    def test_one_repetition_waits_for_real_return_not_model_decay(self):
        f=self.one_rep()
        for i in range(5):self.observe(f,11+i*.1,70,motion=True)
        self.assertEqual(f.rep_stage,'waiting_return')
        for i in range(50):self.assertIsNone(self.observe(f,12+i*.1,70))
        self.assertEqual(f.stage,'stream')
        for i in range(15):self.assertIsNone(self.observe(f,18+i*.1,3))
        self.assertEqual(self.observe(f,19.6,3),'seal')
        self.assertEqual(f.finish_reason,'camera_cycle_complete')
        self.assertTrue(f.decoded_motion_seen)

    def test_idle_and_calibration_frames_do_not_complete_a_repetition(self):
        f=self.one_rep()
        self.assertIsNone(f.tick(11,controller_state='following',camera_relative_elbow=90,camera_timestamp=9))
        for i in range(100):self.assertIsNone(self.observe(f,12+i*.1,3))
        self.assertEqual(f.rep_stage,'waiting_flexion')
        self.assertEqual(f.tick(130,controller_state='following'),'seal')
        self.assertEqual(f.finish_reason,'incomplete_repetition_timeout')

    def test_camera_spike_and_stale_or_repeated_frames_cannot_complete(self):
        f=self.one_rep();self.observe(f,11,90);self.observe(f,11.1,0)
        self.assertEqual(f.rep_stage,'waiting_flexion')
        for i in range(5):self.observe(f,12+i*.1,60)
        self.observe(f,13,0)
        for i in range(20):
            self.assertIsNone(f.tick(13+i*.1,controller_state='following',neutral=True,
                camera_relative_elbow=0,camera_timestamp=13))
        self.assertEqual(f.stage,'stream')
        # A tracking gap breaks return stability; it does not bridge missing data.
        self.assertIsNone(self.observe(f,16,0))
        for i in range(14):self.assertIsNone(self.observe(f,16.1+i*.1,0))
        self.assertEqual(self.observe(f,17.6,0),'seal')


if __name__=='__main__':unittest.main()
