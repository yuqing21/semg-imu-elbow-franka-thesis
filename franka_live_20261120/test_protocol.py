import unittest
from protocol import Gate,SCHEMA


class GateTests(unittest.TestCase):
    def packet(self,g,**overrides):
        c=g.challenge('a',10.)
        p=dict(schema=SCHEMA,type='angles',session='a',nonce=c['nonce'],sequence=1,
            valid=True,mode='LIVE',phase='running',source_age_s=.05,source_timestamp_s=100000.,
            shoulder_zeroed=True,elbow_calibrated=True,
            shoulder_deg=0.,elbow_deg=40.,elbow_source='display')
        p.update(mapping_id='single_display',zero_model_deg=20.,calibration_revision=1,
                 reference_mode='camera',raw_model_elbow_deg=50.,display_elbow_deg=40.)
        p.update(overrides);return p

    def test_independent_clock_origins(self):
        g=Gate();f=g.accept(self.packet(g),10.02);self.assertAlmostEqual(f['age_upper_s'],.07)

    def test_replay_nonce_cannot_be_reused(self):
        g=Gate();p=self.packet(g);g.accept(p,10.02)
        with self.assertRaises(ValueError):g.accept(p,10.03)

    def test_old_invalid_demo_preparing_nonfinite(self):
        for extra in ({'source_age_s':.3},{'valid':False},{'mode':'DEMO'},
                      {'phase':'capture_ninety'},{'shoulder_deg':float('nan')},
                      {'shoulder_zeroed':False},{'elbow_calibrated':False}):
            g=Gate()
            with self.assertRaises(ValueError):g.accept(self.packet(g,**extra),10.02)

    def test_delayed_response_rejected(self):
        g=Gate()
        with self.assertRaisesRegex(ValueError,'stale'):g.accept(self.packet(g),10.3)

    def test_duplicate_source_does_not_refresh_watchdog(self):
        g=Gate();g.accept(self.packet(g),10.02)
        p=self.packet(g,sequence=2)
        with self.assertRaisesRegex(ValueError,'duplicate'):g.accept(p,10.03)

    def test_changed_mode_or_calibration_cannot_continue_same_trial(self):
        for overrides in (dict(mapping_id='combined_model_direct',elbow_deg=50.),
                          dict(zero_model_deg=21.),dict(calibration_revision=2),dict(reference_mode='manual')):
            g=Gate();g.accept(self.packet(g),10.02)
            p=self.packet(g,sequence=2,source_timestamp_s=100001.,**overrides)
            with self.assertRaisesRegex(ValueError,'mapping_changed'):g.accept(p,10.03)

    def test_formula_mismatch_rejected(self):
        g=Gate()
        p=self.packet(g,mapping_id='combined_model_zero_relative',elbow_deg=50.)
        with self.assertRaisesRegex(ValueError,'formula'):g.accept(p,10.02)

    def test_single_rejects_shoulder_motion_instead_of_driving_j4(self):
        g=Gate()
        with self.assertRaisesRegex(ValueError,'fixed_shoulder'):
            g.accept(self.packet(g,shoulder_deg=2.),10.02)

    def test_relative_mode_verified_and_new_trial_can_change_mode(self):
        g=Gate();g.accept(self.packet(g),10.02)
        c=g.challenge('b',10.1)
        p=self.packet(g,mapping_id='combined_model_zero_relative',elbow_deg=30.)
        c=g.challenge('b',10.1);p.update(session='b',nonce=c['nonce'])
        self.assertEqual(g.accept(p,10.12)['elbow_deg'],30.)


if __name__=='__main__':unittest.main()
