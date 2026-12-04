import unittest
from receiver import forwarding_message


class LeaseRegressionTests(unittest.TestCase):
    def test_isolated_rejected_heartbeat_neither_stops_nor_renews_lease(self):
        self.assertIsNone(forwarding_message(None,'heartbeat_requires_fresh_live_source',10,1.1))
        self.assertIsNone(forwarding_message(None,'heartbeat_requires_fresh_live_source',11,1.4))

    def test_real_invalid_data_and_explicit_stop_remain_hard_stops(self):
        for reason in ('invalid_angle','preparing_or_invalid_or_demo','stale_frame','mapping_formula_mismatch'):
            self.assertTrue(forwarding_message(None,reason,10,1.1).rstrip().endswith(' STOP'))
        self.assertTrue(forwarding_message(dict(kind='STOP',age_upper_s=.01),'accepted',10,1.1).rstrip().endswith(' STOP'))

    def test_duplicate_data_does_not_refresh_lease_and_new_data_does(self):
        frame=dict(kind='DATA',age_upper_s=.2,lease_age_s=.01,source_timestamp_s=100.,shoulder_deg=1.,elbow_deg=2.)
        self.assertIsNone(forwarding_message(dict(frame,duplicate=True),'already_accepted',10,1.1))
        message=forwarding_message(frame,'accepted',11,1.14).split()
        self.assertEqual(message[-1],'DATA');self.assertEqual(float(message[3]),.01)


if __name__=='__main__':unittest.main()
