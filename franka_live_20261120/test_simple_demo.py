import unittest
from protocol import Gate,SCHEMA
from test_buffered_flow import sender,row
from one_button import ActionFlow


class SimpleDemoTests(unittest.TestCase):
    def test_delayed_data_admission_and_live_lease_have_different_limits(self):
        s=sender();g=Gate(max_age=.25,max_source_age=1.)
        s.submit(row(100.),False,True,False,True)
        nonce=g.challenge(s.session,10.)['nonce']
        frame=g.accept(s.next_packet(nonce,100.8),10.005)
        self.assertGreater(frame['age_upper_s'],.8)
        self.assertAlmostEqual(frame['lease_age_s'],.005)
        # A fresh transport heartbeat is insufficient if sensor/model output is stale.
        nonce=g.challenge(s.session,10.02)['nonce']
        p=dict(schema=SCHEMA,type='heartbeat',session=s.session,nonce=nonce,
               sequence=2**52,source_live_valid=True,latest_source_age_s=.3)
        with self.assertRaisesRegex(ValueError,'fresh_live_source'):g.accept(p,10.025)
        p.update(nonce=g.challenge(s.session,10.04)['nonce'],latest_source_age_s=.08)
        self.assertEqual(g.accept(p,10.045)['kind'],'HEARTBEAT')
        self.assertEqual(g.accepted_count,1)

    def test_live_heartbeat_does_not_acknowledge_pending_data(self):
        s=sender();s.live_heartbeats=True;s.last_acked_source=99.9
        s.submit(row(100.),False,True,False,True)
        hb=s.next_packet('nonce',100.05)
        self.assertEqual(hb['type'],'heartbeat')
        p=s.next_packet('nonce2',100.06)
        self.assertEqual(p['type'],'angles')
        s.acknowledge(dict(type='ack',ack_sequence=hb['sequence'],status='accepted'),100.07)
        self.assertEqual(len(s.frames),1)

    def test_explicit_end_can_close_a_nonzero_path(self):
        s=sender();g=Gate(max_source_age=1.)
        for i in range(12):
            s.submit(row(100+i*.01,70),False,True,False,True)
            p=s.next_packet(g.challenge(s.session,10+i*.01)['nonce'],100+i*.01+.02)
            g.accept(p,10+i*.01+.005)
            s.acknowledge(dict(type='ack',ack_sequence=p['sequence'],status='accepted'),100+i*.01+.03)
        s.seal(return_to_zero=True)
        p=s.next_packet(g.challenge(s.session,10.2)['nonce'],100.21)
        self.assertEqual(g.accept(p,10.205)['kind'],'END')

    def test_simple_demo_does_not_auto_finish_on_model_drop(self):
        f=ActionFlow(0,auto_finish=False);f.stage='stream'
        f.tick(1,motion=True,controller_state='following')
        for t in range(2,15):self.assertIsNone(f.tick(t,neutral=True,controller_state='following'))
        self.assertEqual(f.stage,'stream')
