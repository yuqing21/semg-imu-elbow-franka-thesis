import copy
import io
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch
from planner import map_points, mapping_audit, certify
from workflow import analyze_path
from test_planner import config

ROOT=Path(__file__).resolve().parent


class NewMappingTests(unittest.TestCase):
    def setUp(self):
        self.c=json.loads((ROOT/'session_config.json').read_text())
        self.ref=json.loads((ROOT/'home_reference.json').read_text())
        self.points=[(0,0,0),(1,math.radians(102.54),math.radians(102.76)),(2,0,0)]

    def test_new_zero_not_old_zero(self):
        q=self.ref['q_rad']
        self.assertAlmostEqual(math.degrees(q[3]),-170)
        self.assertAlmostEqual(math.degrees(q[5]),170)
        # Five retained joints from the recorded reference, kept as a fixture
        # rather than depending on the private robot-session archive.
        expected={0:-0.0356755877556,1:0.0156874482647,2:-0.11088052622,
                  4:-0.0738906284653,6:0.723628304103}
        for j,value in expected.items():self.assertEqual(q[j],value)

    def mapped(self):
        return map_points(self.points,self.ref['q_rad'],self.c['signs_J4_J6'],self.c['gains_J4_J6'],self.c['max_robot_delta_deg_J4_J6'])

    def test_new_directions_positive_and_cap(self):
        q=self.mapped()[1][1]
        self.assertAlmostEqual(math.degrees(q[3]),-80)
        self.assertAlmostEqual(math.degrees(q[5]),255)

    def test_other_five_stay_fixed(self):
        for _,q in self.mapped():
            for j in (0,1,2,4,6):self.assertEqual(q[j],self.ref['q_rad'][j])

    def test_raw_input_unchanged(self):
        before=copy.deepcopy(self.points);self.mapped();self.assertEqual(self.points,before)

    def test_cap_points_are_audited(self):
        report=mapping_audit(self.points,self.mapped(),self.c)
        self.assertEqual(report['capped_point_count'],1)
        for actual,cap in zip(report['capped_points'][0]['limited_robot_increment_deg'],self.c['max_robot_delta_deg_J4_J6']):
            self.assertAlmostEqual(actual,cap)
        self.assertAlmostEqual(report['raw_human_peaks_deg'][1],102.76)

    def test_return_to_same_zero(self):
        r=self.mapped();self.assertEqual(r[0][1],r[-1][1])

    def test_unit_gain_requires_cap(self):
        with self.assertRaises(ValueError):map_points(self.points,self.ref['q_rad'],[1,1],[1,1])

    def test_cannot_set_more_than_90_cap(self):
        with self.assertRaises(ValueError):map_points(self.points,self.ref['q_rad'],[1,1],[1,1],[90,100])

    def test_default_unverified_system_blocks_real_plan(self):
        with self.assertRaisesRegex(ValueError,'system version'):certify(self.mapped(),self.c)

    def test_absolute_ceiling_applies_even_with_legacy_90_increment(self):
        c=config();c['physical_max_rad'][5]=math.radians(258.8)
        legacy=map_points(self.points,self.ref['q_rad'],[1,1],[1,1],[90,90])
        self.assertAlmostEqual(math.degrees(legacy[1][1][5]),255)

    def test_absolute_ceiling_with_changed_zero_and_audit(self):
        ref=self.ref['q_rad'][:];ref[5]=math.radians(180)
        rows=map_points(self.points,ref,[1,1],[1,1],[90,90])
        c=copy.deepcopy(self.c);c['max_robot_delta_deg_J4_J6']=[90,90]
        audit=mapping_audit(self.points,rows,c)
        self.assertAlmostEqual(math.degrees(rows[1][1][5]),255)
        self.assertAlmostEqual(audit['capped_points'][0]['limited_robot_increment_deg'][1],75)

    def test_zero_above_absolute_ceiling_is_rejected(self):
        ref=self.ref['q_rad'][:];ref[5]=math.radians(256)
        with self.assertRaisesRegex(ValueError,'255deg'):
            map_points(self.points,ref,[1,1],[1,1],[90,90])

    def test_reference_inside_unverified_public_table_is_not_execution_permission(self):
        public=json.loads((ROOT/'limits_reference_NOT_ACTIVE.json').read_text())
        for _,q in self.mapped():
            self.assertTrue(all(a<x<b for a,x,b in zip(public['q_min_rad'],q,public['q_max_rad'])))
        self.assertFalse(self.c['robot_system_limits_verified'])


if __name__=='__main__':unittest.main()
