import copy
import math
import unittest
from planner import human_points, map_points, certify, vector

Q0 = [.0933902529508,.185770128088,.0432769118107,-2.82381610453,-2.84142230685,3.30548001312,.717095313327]


def config():
    # Synthetic TEST bounds, not any robot's specifications. Never deploy these.
    return dict(robot_model_verified=True, robot_system_limits_verified=True, onsite_envelope_verified=True, limits_source='SYNTHETIC UNIT TEST ONLY',
                physical_min_rad=[-4.]*7, physical_max_rad=[4.]*7, physical_margin_rad=.03,
                session_min_rad=[-3.9]*7, session_max_rad=[3.9]*7,
                max_velocity_rad_s=[.1]*7,max_acceleration_rad_s2=[.25]*7,
                max_jerk_rad_s3=[1.]*7,minimum_time_scale=2.)


class Tests(unittest.TestCase):
    def rows(self):
        return map_points([(0,0,0),(1,.2,.2),(2,0,0)],Q0,[1,-1],[.2,.2])

    def test_anchor_not_clamped_to_old_minus_270(self):
        self.assertEqual(self.rows()[0][1],Q0)
        self.assertLess(self.rows()[0][1][3],-2.70)

    def test_only_j4_j6_change(self):
        r=self.rows()[1][1]
        for j in (0,1,2,4,6): self.assertEqual(r[j],Q0[j])
        self.assertAlmostEqual(r[3],Q0[3]+.04)
        self.assertAlmostEqual(r[5],Q0[5]-.04)

    def test_old_envelope_blocks_not_silently_widens(self):
        c=config();c['session_min_rad'][3]=-2.70
        with self.assertRaisesRegex(ValueError,'J4'):certify(self.rows(),c)

    def test_inward_session_from_anchor_can_pass_mathematically(self):
        c=config();c['session_min_rad'][3]=Q0[3]-.001;c['session_max_rad'][3]=Q0[3]+.05
        certify(self.rows(),c)

    def test_outward_motion_is_rejected(self):
        c=config();c['session_min_rad'][3]=Q0[3]-.01
        rows=map_points([(0,0,0),(1,.2,0),(2,0,0)],Q0,[-1,-1],[.2,.2])
        with self.assertRaises(ValueError):certify(rows,c)

    def test_physical_bound_overrides_session(self):
        c=config();c['physical_min_rad'][3]=-2.80
        with self.assertRaises(ValueError):certify(self.rows(),c)

    def test_physical_margin_blocks_start(self):
        c=config();c['physical_min_rad'][3]=Q0[3]-.01
        with self.assertRaises(ValueError):certify(self.rows(),c)

    def test_unverified_gates_block(self):
        for flag in ('robot_model_verified','onsite_envelope_verified','limits_source'):
            c=config();c[flag]=False
            with self.assertRaises(ValueError):certify(self.rows(),c)

    def test_null_direction_rejected(self):
        with self.assertRaises(ValueError):map_points([(0,0,0),(1,0,0)],Q0,None,[.2,.2])

    def test_nonfinite_and_bool_rejected(self):
        for bad in (None,True,float('nan'),float('inf')):
            with self.assertRaises(ValueError):vector([bad],1,'test')

    def test_derivative_analytic_extrema_after_retime(self):
        c=config();rows=self.rows();out,lo,hi,v,a,j,f=certify(rows,c)
        for (ta,qa),(tb,qb) in zip(out,out[1:]):
            T=tb-ta
            for k in range(7):
                d=abs(qb[k]-qa[k])
                self.assertLessEqual(1.875*d/T,v[k]+1e-10)
                self.assertLessEqual(10/math.sqrt(3)*d/T**2,a[k]+1e-10)
                self.assertLessEqual(60*d/T**3,j[k]+1e-10)

    def test_endpoints_unchanged_by_retime(self):
        rows=self.rows();out,*_=certify(rows,config())
        self.assertEqual(out[0][1],Q0);self.assertEqual(out[-1][1],Q0)
        self.assertGreater(out[-1][0],rows[-1][0])

    def test_one_short_interval_does_not_stretch_every_interval(self):
        rows=[(0,Q0[:]),(.001,Q0[:]),(1,Q0[:])]
        rows[1][1][3]+=.01
        out,*_=certify(rows,config())
        self.assertLess(out[-1][0],5)
        self.assertEqual([q for _,q in out],[q for _,q in rows])

    def test_source_neutral_and_timing_checks(self):
        d=dict(kind='unmapped_human_angles',units=dict(angle='radian',time='second'),points=[
            dict(time_s=0,human_shoulder_target_rad=0,human_elbow_target_rad=0),
            dict(time_s=1,human_shoulder_target_rad=0,human_elbow_target_rad=0)])
        human_points(d)
        for key,value in [('time_s',0),('human_elbow_target_rad',float('nan'))]:
            bad=copy.deepcopy(d);bad['points'][1][key]=value
            with self.assertRaises(ValueError):human_points(bad)
        bad=copy.deepcopy(d);bad['points'][0]['human_elbow_target_rad']=.2
        with self.assertRaises(ValueError):human_points(bad)


if __name__=='__main__':unittest.main()
