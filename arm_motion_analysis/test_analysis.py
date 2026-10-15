import unittest
from analyze import metrics, phases

class AnalysisTests(unittest.TestCase):
    def test_metrics(self):
        m=metrics([-3,4]); self.assertEqual(m['mae_deg'],3.5); self.assertEqual(m['bias_deg'],.5)
        self.assertEqual(metrics([])['n'],0); self.assertIsNone(metrics([])['mae_deg'])

    def test_hold_decay_is_not_return(self):
        rows=[{'timestamp_s':i*.05,'relative_s':i*.05,'display_elbow_deg':min(i*5,90) if i<20 else 0,
               'gt_elbow_deg':90.,'gt_valid':True,'gap_before_s':.05} for i in range(80)]
        result=phases(rows,'elbow',{'max_contiguous_gap_s':.15,'return_drop_deg':15,'return_velocity_deg_s':-15})
        self.assertIsNone(result['fall_start_s'])
        self.assertFalse(result['return_confirmed'])

if __name__=='__main__': unittest.main()
