import threading
import unittest
from collections import deque
from network_sender import Sender
from protocol import Gate,SCHEMA
from experiment_mapping import ExperimentMapping,COMBINED,RELATIVE
from one_button import ActionFlow


def sender():
    s=Sender.__new__(Sender);s.lock=threading.RLock();s.frames=deque()
    s.new_trial();s.status='';s.feedback=None;s.feedback_received=0.
    return s


def row(source,angle=0.):
    r=dict(valid=True,phase='running',timestamp_s=source,model_elbow_deg=20+angle,
           filtered_shoulder_deg=angle,filtered_elbow_deg=20+angle,
           calibration_revision=1,mapping_reference_mode='camera')
    r.update(ExperimentMapping(COMBINED,RELATIVE).apply(r,20.))
    return r


class BufferedTests(unittest.TestCase):
    def test_queued_challenges_use_newest_nonce_after_processing_ack(self):
        s=sender();g=Gate()
        s.submit(row(100.),False,True,False,True)
        s.submit(row(100.05,30.),False,True,False,True)
        _,_,ack=self.exchange(s,g,100.06,10.)
        ack.update(schema=SCHEMA,session=s.session)
        old=g.challenge(s.session,10.01);new=g.challenge(s.session,10.1)
        challenge,acked=s.ingest_replies([new,ack,old],100.11)
        self.assertTrue(acked);self.assertEqual(challenge['nonce'],new['nonce'])
        packet=s.next_packet(challenge['nonce'],100.12)
        self.assertEqual(packet['source_timestamp_s'],100.05)
        self.assertEqual(packet['elbow_deg'],30.)
        self.assertEqual(g.accept(packet,10.105)['elbow_deg'],30.)

    def exchange(self,s,g,windows_now,linux_now):
        c=g.challenge(s.session,linux_now)
        packet=s.next_packet(c['nonce'],windows_now)
        frame=g.accept(packet,linux_now+.005)
        ack=dict(type='ack',ack_sequence=packet['sequence'],status='accepted',controller_state='following')
        return packet,frame,ack

    def test_lost_ack_retries_same_packet_without_dropping_peak(self):
        s=sender();g=Gate()
        for t,a in ((100.,0),(100.025,70),(100.05,0)):
            s.submit(row(t,a),False,True,False,True)
        first,_,ack=self.exchange(s,g,100.06,10.)
        retry,frame,_=self.exchange(s,g,100.08,10.02)
        self.assertEqual(first['sequence'],retry['sequence']);self.assertTrue(frame['duplicate'])
        s.acknowledge(ack,100.09)
        peak,_,ack=self.exchange(s,g,100.10,10.04)
        self.assertEqual(peak['elbow_deg'],70.)
        s.acknowledge(ack,100.11)
        last,_,ack=self.exchange(s,g,100.12,10.06)
        self.assertEqual(last['elbow_deg'],0.)

    def test_finish_drains_all_frames_then_fresh_heartbeats(self):
        s=sender();g=Gate()
        for i in range(12):s.submit(row(100.+i*.01),False,True,False,True)
        s.seal()
        for i in range(12):
            p,_,ack=self.exchange(s,g,100.12+i*.005,10.+i*.005)
            self.assertEqual(p['type'],'angles');s.acknowledge(ack,100.13)
        p,f,ack=self.exchange(s,g,100.19,10.08)
        self.assertEqual(f['kind'],'END');s.acknowledge(ack,100.20)
        p,f,ack=self.exchange(s,g,101.,11.)
        self.assertEqual(f['kind'],'HEARTBEAT');s.acknowledge(ack,101.)
        s.submit(row(102.,90),False,True,False,True)
        self.assertEqual(len(s.frames),0)

    def test_old_accepted_retry_is_acknowledged_without_reenqueue_and_stop_cancels_queue(self):
        s=sender();g=Gate();s.submit(row(100.),False,True,False,True)
        self.exchange(s,g,100.02,10.)
        _,frame,_=self.exchange(s,g,101.,10.02)
        self.assertTrue(frame['duplicate'])
        self.assertEqual(g.accepted_count,1)
        s.stop_following()
        packet,frame,_=self.exchange(s,g,101.,10.04)
        self.assertEqual(frame['kind'],'STOP');self.assertFalse(s.frames)

    def test_unaccepted_old_source_is_still_rejected(self):
        s=sender();g=Gate();s.submit(row(100.),False,True,False,True)
        with self.assertRaisesRegex(ValueError,'stale'):
            self.exchange(s,g,101.,10.)

    def test_overflow_stops_instead_of_dropping_oldest(self):
        s=sender()
        for i in range(257):s.submit(row(100.+i*.001),False,True,False,True)
        self.assertTrue(s.abort_requested);self.assertEqual(len(s.frames),256)

    def test_unsealed_heartbeat_and_non_neutral_finish_rejected(self):
        g=Gate();c=g.challenge('s',10.)
        with self.assertRaisesRegex(ValueError,'fresh_live_source'):
            g.accept(dict(schema=SCHEMA,type='heartbeat',session='s',nonce=c['nonce'],sequence=0),10.01)
        s=sender();g=Gate()
        for i in range(12):
            s.submit(row(100.+i*.01,90),False,True,False,True)
            _,_,ack=self.exchange(s,g,100.+i*.01+.01,10.+i*.01);s.acknowledge(ack,100.)
        s.seal()
        with self.assertRaisesRegex(ValueError,'neutral'):
            self.exchange(s,g,100.15,10.15)


class FlowTests(unittest.TestCase):
    def ready(self):
        f=ActionFlow(0)
        self.assertIsNone(f.tick(14))
        self.assertEqual(f.tick(15),'start_imu')
        self.assertEqual(f.tick(16,imu_ready=True),'capture_zero')
        f.tick(23,zero_ready=True)
        self.assertEqual(f.stage,'ready')
        return f

    def test_invalid_model_neutral_never_starts(self):
        f=self.ready()
        for now in range(24,100):f.tick(now,neutral=False,robot_ready=True)
        self.assertEqual(f.stage,'ready')

    def test_lost_readiness_cancels_countdown(self):
        f=self.ready();f.tick(24,neutral=True,robot_ready=True)
        f.tick(26,neutral=True,robot_ready=True);self.assertEqual(f.stage,'countdown')
        f.tick(27,neutral=False,robot_ready=True);self.assertEqual(f.stage,'ready')

    def test_one_action_then_drain_not_immediate_stop(self):
        f=self.ready()
        for now in (24,26):f.tick(now,neutral=True,robot_ready=True)
        self.assertEqual(f.tick(29,neutral=True,robot_ready=True),'start_stream')
        f.tick(30,controller_state='following',motion=True)
        f.tick(31,controller_state='following',neutral=True)
        self.assertEqual(f.tick(34,controller_state='following',neutral=True),'seal')
        self.assertIsNone(f.tick(40,controller_state='finishing_buffer'))
        self.assertEqual(f.tick(50,controller_state='completed_path'),'complete')

    def test_fault_aborts_without_auto_restart(self):
        f=self.ready();self.assertEqual(f.tick(25,controller_state='fault'),'abort')
        self.assertIsNone(f.tick(30,neutral=True,robot_ready=True));self.assertEqual(f.stage,'failed')

    def test_normal_final_settling_waits_for_completed_receipt(self):
        f=ActionFlow(0);f.stage='drain'
        self.assertIsNone(f.tick(25,controller_state='settling_completed_path'))
        self.assertEqual(f.stage,'drain')
        self.assertEqual(f.tick(26,controller_state='completed_path'),'complete')
        fault=ActionFlow(0);fault.stage='drain'
        self.assertEqual(fault.tick(25,controller_state='braking_latched'),'abort')
