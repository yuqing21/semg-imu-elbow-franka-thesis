import copy
import json
import math
from pathlib import Path
import unittest
import os
import socket
import sys
import time
from unittest.mock import patch
from semg_gazebo_realtime.core import LiveInput,Slew,load_mapping,map_angles,map_spatial_angles

ROOT=Path(__file__).resolve().parents[1]


def packet(**overrides):
    p=dict(schema='semg-gazebo-angles/v1',session='a',sequence=1,mode='LIVE',
           timestamp_s=10.,sent_monotonic_s=10.05,phase='running',valid=True,
           filtered_shoulder_deg=50.,filtered_elbow_deg=80.,model_elbow_deg=45.)
    p.update(overrides);return p


class InputTests(unittest.TestCase):
    def test_manual_peak_reference_is_labelled_and_keeps_zero(self):
        sys.path.insert(0,str(ROOT.parents[1]/'input_app'))
        from linux_viewer import LinuxViewer
        from elbow_calibration import CalibrationAnchor
        obj=LinuxViewer.__new__(LinuxViewer)
        obj.dynamic_ninety=True;obj.dynamic_pairs=[(2+i*.1,60+i) for i in range(11)]
        obj.elbow_zero_anchor=CalibrationAnchor(20.,40,1.5,2.,1.)
        obj.calibration_revision=0;obj.imu_zero_vector=(0,0,9.8);obj.display_log_path=None
        obj.calibration_var=type('Variable',(),{'set':lambda self,x:None})()
        records=[];obj._write_display_log=records.append;obj._update_calibration_buttons=lambda:None
        obj._finish_dynamic_ninety()
        self.assertAlmostEqual(obj.elbow_calibration.gain,1.8)
        self.assertEqual(obj.phase,'return_ready')
        self.assertEqual(records[0]['reference']['source'],'user_confirmed_dynamic_peak_no_camera')
        self.assertFalse(records[0]['reference']['measured_by_imu'])

    def test_actual_loopback_sender_to_validator(self):
        sys.path.insert(0,str(ROOT.parents[1]/'input_app'))
        from sim_udp import SimulationSender
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as receiver:
            receiver.bind(('127.0.0.1',0));receiver.settimeout(1)
            with patch.dict(os.environ,{'SEMG_SIM_PORT':str(receiver.getsockname()[1])}):sender=SimulationSender()
            try:
                p=packet(timestamp_s=time.monotonic())
                sender.send(p)
                self.assertIsNone(sender.last_error)
                data,_=receiver.recvfrom(8192)
                x=LiveInput();self.assertTrue(x.accept(json.loads(data),time.monotonic()))
                self.assertEqual(x.latest['elbow_deg'],80)
            finally:sender.socket.close()

    def test_sources_are_explicit(self):
        for source,expected in [('display',80),('model_raw',45)]:
            x=LiveInput(source);self.assertTrue(x.accept(packet(),10.1));self.assertEqual(x.latest['elbow_deg'],expected)

    def test_invalid_or_preparation_never_commands(self):
        for p in (packet(valid=False),packet(phase='capture_ninety'),packet(filtered_elbow_deg=float('nan')),
                  packet(timestamp_s=8.),packet(timestamp_s=11.),packet(sequence=True)):
            self.assertFalse(LiveInput().accept(p,10.1))

    def test_stale_or_lost_input_expires(self):
        x=LiveInput();x.accept(packet(),10.1);self.assertIsNone(x.current(10.6))

    def test_mapped_combined_uses_explicit_zero_relative_target(self):
        x=LiveInput('mapped',experiment_mode='shoulder_elbow')
        p=packet(experiment_mode='shoulder_elbow',mapping_ready=True,
                 mapping_id='combined_model_zero_relative',mapping_shoulder_deg=30.,mapping_elbow_deg=5.)
        self.assertTrue(x.accept(p,10.1))
        self.assertEqual(x.latest['elbow_deg'],5.)
        self.assertEqual(x.latest['shoulder_deg'],30.)

    def test_mode_or_mapping_reference_mismatch_never_commands(self):
        for changes in (dict(mapping_ready=False),dict(experiment_mode='single_elbow'),dict(mapping_id='single_display')):
            p=packet(experiment_mode='shoulder_elbow',mapping_ready=True,
                     mapping_id='combined_model_zero_relative',mapping_shoulder_deg=30.,mapping_elbow_deg=5.)
            p.update(changes)
            self.assertFalse(LiveInput('mapped',experiment_mode='shoulder_elbow').accept(p,10.1))

    def test_single_elbow_locks_shoulder_target(self):
        x=LiveInput('mapped',experiment_mode='single_elbow')
        self.assertTrue(x.accept(packet(experiment_mode='single_elbow',mapping_ready=True,
            mapping_id='single_display',mapping_shoulder_deg=70.,mapping_elbow_deg=80.),10.1))
        self.assertEqual(x.latest['shoulder_deg'],0.)

    def test_replay_is_separately_enabled_and_never_live(self):
        p=packet(mode='REPLAY',experiment_mode='shoulder_elbow',mapping_ready=True,
            mapping_id='recorded_human_targets',mapping_shoulder_deg=20.,mapping_elbow_deg=80.)
        self.assertFalse(LiveInput('mapped',allow_demo=True,experiment_mode='shoulder_elbow').accept(p,10.1))
        x=LiveInput('mapped',allow_replay=True,experiment_mode='shoulder_elbow')
        self.assertTrue(x.accept(p,10.1));self.assertEqual(x.reason,'REPLAY')

    def test_total_source_age_expires_even_with_new_send_time(self):
        self.assertFalse(LiveInput().accept(packet(timestamp_s=9.,sent_monotonic_s=10.05),10.1))

    def test_reordered_packet_invalidates_latest(self):
        x=LiveInput();x.accept(packet(),10.1);self.assertFalse(x.accept(packet(sequence=0),10.11));self.assertIsNone(x.current(10.11))

    def test_old_session_cannot_reappear(self):
        x=LiveInput();x.accept(packet(),10.1);x.accept(packet(session='b'),10.11)
        self.assertFalse(x.accept(packet(sequence=9),10.12))

    def test_demo_must_be_explicit(self):
        self.assertFalse(LiveInput().accept(packet(mode='DEMO'),10.1))
        self.assertTrue(LiveInput(allow_demo=True).accept(packet(mode='DEMO'),10.1))

    def test_spatial_input_requires_fresh_unit_direction_and_matching_mode(self):
        mode = 'spatial_shoulder_elbow'
        x = LiveInput('mapped', experiment_mode=mode)
        p = packet(experiment_mode=mode, mapping_ready=True, mapping_shoulder_deg=40.,
                   mapping_elbow_deg=60., mapping_id='spatial_imu_forward_reference_model_zero')
        self.assertFalse(x.accept(p, 10.1))
        self.assertFalse(x.accept(dict(p, sequence=2, mapping_upper_arm_xyz=[0., 0., 0.]), 10.1))
        self.assertTrue(x.accept(dict(p, sequence=3, mapping_upper_arm_xyz=[0., 0., -1.]), 10.1))
        self.assertEqual(x.latest['upper_arm_xyz'], [0., 0., -1.])
        self.assertIsNone(x.current(10.6))
        self.assertFalse(x.accept(dict(p, sequence=4, mode='DEMO'), 10.1))


class MappingTests(unittest.TestCase):
    def mapping(self,name):return load_mapping(json.loads((ROOT/'config'/name).read_text()))

    def test_original_video_mapping_kept(self):
        m=self.mapping('gazebo_video_mapping.json');q,_=map_angles(m,90,90)
        self.assertAlmostEqual(q[1],0);self.assertAlmostEqual(q[3],math.pi/2)

    def test_spatial_mapping_preserves_planar_forward_motion_and_moves_j1_laterally(self):
        m = self.mapping('gazebo_video_mapping.json')
        home = m['robot_home_positions_rad']
        q, clipped = map_spatial_angles(m, (0., .5, -math.sqrt(.75)), 45., home)
        self.assertFalse(clipped)
        for actual, expected in zip(q, map_angles(m, 30., 45.)[0]):
            self.assertAlmostEqual(actual, expected)
        side, _ = map_spatial_angles(m, (.3, .5, -math.sqrt(.66)), 45., q)
        self.assertLess(side[0], 0.)
        self.assertAlmostEqual(side[3], q[3])
        forward, _ = map_spatial_angles(m, (0., 1., 0.), 45., side)
        self.assertAlmostEqual(forward[0], side[0])

    def test_spatial_forward_alignment_keeps_raise_and_zero(self):
        sys.path.insert(0, str(ROOT.parents[1] / 'input_app'))
        from arm_geometry import align_forward, forward_heading
        forward = (.5, 0., -math.sqrt(.75))
        heading = forward_heading(forward)
        aligned = align_forward(forward, heading)
        self.assertAlmostEqual(aligned[0], 0.)
        self.assertAlmostEqual(aligned[1], .5)
        self.assertEqual(align_forward((0., 0., -1.), heading), (0., 0., -1.))
        with self.assertRaises(ValueError):
            forward_heading((0., 0., -1.))

    def test_j4j6_cap_and_other_five_fixed(self):
        m=self.mapping('fr3_j4_j6_mapping.json');q,clipped=map_angles(m,100,110)
        self.assertAlmostEqual(math.degrees(q[3]),-80);self.assertAlmostEqual(math.degrees(q[5]),255)
        self.assertIn('elbow_joint_limit',clipped)
        self.assertIn('shoulder_human_range',clipped)
        self.assertIn('elbow_human_range',clipped)
        for j in (0,1,2,4,6):self.assertEqual(q[j],m['robot_home_positions_rad'][j])

    def test_negative_targets_do_not_move_past_home(self):
        m=self.mapping('gazebo_video_mapping.json');self.assertEqual(map_angles(m,-30,-30)[0],m['robot_home_positions_rad'])

    def test_step_changes_have_bounded_velocity_and_braking_hold(self):
        m=self.mapping('gazebo_video_mapping.json');x=Slew(m,m['robot_home_positions_rad'])
        target,_=map_angles(m,90,90)
        for _ in range(100):
            before=x.q[:];v=x.v[:];x.step(target,.02)
            for j in range(7):
                self.assertLessEqual(abs(x.q[j]-before[j]),m['robot_velocity_limits_rad_s'][j]*.02+1e-9)
                self.assertLessEqual(abs(x.v[j]-v[j]),m['robot_acceleration_limits_rad_s2'][j]*.02+1e-9)
        for _ in range(100):x.step(None,.02)
        self.assertEqual(x.v,[0.]*7)
        before=x.q[:];x.step(None,10.);self.assertEqual(x.q,before)

    def test_mapping_requires_simulation_flag(self):
        m=self.mapping('gazebo_video_mapping.json');m['simulation_only']=False
        with self.assertRaises(ValueError):load_mapping(m)
