import math
import unittest
from endpoint_demo import make_demo
from test_planner import config


class EndpointTests(unittest.TestCase):
    def test_one_exact_hold_and_safe_continuous_quintic_phases(self):
        c=config();c.update(signs_J4_J6=[1,1],gains_J4_J6=[1,1],max_robot_delta_deg_J4_J6=[90,85])
        c['physical_max_rad'][5]=4.5169;c['session_max_rad'][5]=4.5
        ref={'q_rad':[0,0,0,math.radians(-170),0,math.radians(170),0]}
        doc={'kind':'unmapped_human_angles','units':{'angle':'radian','time':'second'},'points':[
            {'time_s':t,'human_shoulder_target_rad':s,'human_elbow_target_rad':e}
            for t,s,e in [(0,0,0),(2,1.5,1.6),(5,0,0)]]}
        rows,cert,audit=make_demo(doc,ref,c)
        self.assertEqual(len(rows),4)
        self.assertEqual(rows[1][1],rows[2][1])
        self.assertAlmostEqual(rows[2][0]-rows[1][0],1)
        self.assertEqual(rows[0][1],rows[-1][1])
        self.assertLessEqual(math.degrees(rows[1][1][5])+.001*180/math.pi,255)
        self.assertFalse(audit['raw_samples_replayed'])
        for (ta,qa),(tb,qb) in zip(rows,rows[1:]):
            for k in range(7):
                d=abs(qb[k]-qa[k]);T=tb-ta
                self.assertLessEqual(1.875*d/T,c['max_velocity_rad_s'][k]+1e-9)
                self.assertLessEqual(10/math.sqrt(3)*d/T**2,c['max_acceleration_rad_s2'][k]+1e-9)
                self.assertLessEqual(60*d/T**3,c['max_jerk_rad_s3'][k]+1e-9)
