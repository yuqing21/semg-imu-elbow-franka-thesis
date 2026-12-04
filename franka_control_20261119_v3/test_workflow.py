import copy
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
from planner import home_points
from test_planner import Q0, config
from workflow import build_candidate, check_at_home, main, operation, read_state


def state(q=None):
    return {'q':list(Q0 if q is None else q),'dq':[0.]*7,
            'current_errors_empty':True,'last_motion_errors_empty':True}


class WorkflowTests(unittest.TestCase):
    def test_home_uses_complete_recorded_pose(self):
        actual=[x+.01 for x in Q0]
        rows=home_points(state(actual),{'q_rad':Q0})
        self.assertEqual(rows[0][1],actual)
        self.assertEqual(rows[-1][1],Q0)

    def test_bad_robot_status_blocks_home(self):
        for key in ('current_errors_empty','last_motion_errors_empty'):
            s=state();s[key]=False
            with self.assertRaises(ValueError):home_points(s,{'q_rad':Q0})

    def test_moving_robot_blocks_home(self):
        s=state();s['dq'][0]=.01
        with self.assertRaises(ValueError):home_points(s,{'q_rad':Q0})

    def test_home_path_gate(self):
        c=config()
        with self.assertRaisesRegex(ValueError,'home path'):build_candidate('home',state(),{'q_rad':Q0},c)
        c['home_path_verified']=True
        rows, checked=build_candidate('home',state(),{'q_rad':Q0},c)
        self.assertEqual(rows[-1][1],Q0)

    def test_replay_requires_current_home(self):
        actual=Q0[:];actual[1]+=.1
        with self.assertRaisesRegex(ValueError,'not at recorded zero'):
            check_at_home(state(actual),{'q_rad':Q0})

    def test_replay_path_gate(self):
        c=config()
        with self.assertRaisesRegex(ValueError,'replay path'):
            build_candidate('replay',state(),{'q_rad':Q0},c,{'points':[]})

    def test_offline_state_cannot_enable_motion(self):
        with self.assertRaises(ValueError):read_state(SimpleNamespace(offline_state=Path('anything'),allow_motion=True))

    def test_preview_never_invokes_executor_or_creates_plan(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            c=config();c['home_path_verified']=True
            for name,data in [('config.json',c),('ref.json',{'q_rad':Q0}),('state.json',state())]:
                (folder/name).write_text(json.dumps(data))
            opts=SimpleNamespace(config=folder/'config.json',reference=folder/'ref.json',
                                 offline_state=folder/'state.json',allow_motion=False)
            with patch('workflow.subprocess.run') as subprocess_mock, patch('sys.stdout',new=io.StringIO()):
                self.assertFalse(operation(opts,'home'))
                subprocess_mock.assert_not_called()
            self.assertFalse(list(folder.glob('*.plan')))

    def test_play_menu_requires_successful_home(self):
        with patch('builtins.input',side_effect=['2','0']), patch('workflow.operation') as op, patch('sys.stdout',new=io.StringIO()):
            self.assertEqual(main([]),0)
            op.assert_not_called()

    def test_preview_does_not_mark_home_completed(self):
        with patch('builtins.input',side_effect=['1','2','0']),patch('workflow.operation',return_value=False) as op,patch('sys.stdout',new=io.StringIO()):
            self.assertEqual(main([]),0)
            self.assertEqual(op.call_count,1)


if __name__=='__main__':unittest.main()
