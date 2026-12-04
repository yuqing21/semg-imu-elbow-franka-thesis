"""Exercise compiled inspect mode only; never connect to a robot."""
import copy
from pathlib import Path
import subprocess
import sys
import tempfile
from planner import certify, write_plan
from test_planner import Q0, config


def main():
    binary = str(Path(sys.argv[1]).resolve())
    c = config()  # SYNTHETIC ONLY, never a physical robot configuration.
    rows = [(0., Q0[:]), (1., Q0[:])]
    with tempfile.TemporaryDirectory(prefix='franka_inspect_test_') as temp:
        plan = Path(temp) / 'synthetic_inspect_only.plan'
        write_plan(plan, rows, c, certify(rows, c), {'purpose': 'SYNTHETIC INSPECT MODE ONLY'})
        payload = plan.read_text()
        def run(path, expected):
            r = subprocess.run([binary, '--inspect', str(path)], capture_output=True, text=True, timeout=5)
            if (r.returncode == 0) != expected:
                raise AssertionError(r.stdout + r.stderr)
            if expected and 'no robot connection, no motion' not in r.stdout:
                raise AssertionError('Missing inspect-only confirmation')
        run(plan, True)
        home = Path(temp) / 'synthetic_home_inspect_only.plan'
        home_rows = [(0., Q0[:]), (5., [x+.01 for x in Q0])]
        write_plan(home, home_rows, c, certify(home_rows,c), {'purpose':'SYNTHETIC INSPECT ONLY'}, kind='home')
        run(home, True)
        wrong_mode = Path(temp) / 'home_disguised_as_replay.plan'
        wrong_mode.write_text(home.read_text().replace('FRANKA_HOME_V1','FRANKA_OFFLINE_V1',1))
        run(wrong_mode, False)
        lines = payload.splitlines()
        corruptions = []
        bad = lines[:];bad[0] = 'GAZEBO';corruptions.append(bad)
        bad = lines[:];bad[1] = bad[1].replace(bad[1].split()[0], 'nan', 1);corruptions.append(bad)
        bad = lines[:];bad[7] = '0';corruptions.append(bad)
        bad = lines[:];bad[-1] = bad[-1].replace(bad[-1].split()[0], '0', 1);corruptions.append(bad)
        bad = lines[:];values=bad[-1].split();values[1]='0.5';bad[-1]=' '.join(values);corruptions.append(bad)
        bad = lines[:];bad.append('untrusted trailing data');corruptions.append(bad)
        # V3 replay must independently reject an old negative-direction target.
        bad=lines[:];values=bad[-1].split();values[4]=str(Q0[3]-.0001);bad[-1]=' '.join(values);corruptions.append(bad)
        # Even if physical/session bounds permit it, >90deg increments are forbidden.
        bad=lines[:];values=bad[-1].split();values[4]=str(Q0[3]+1.6);bad[-1]=' '.join(values);corruptions.append(bad)
        # Absolute ceiling must hold even for a home plan with a permissive envelope.
        bad=home.read_text().splitlines()
        values=bad[3].split();values[5]='5.0';bad[3]=' '.join(values)
        for idx in (1,8,9):
            values=bad[idx].split();values[5 if idx==1 else 6]='4.46';bad[idx]=' '.join(values)
        corruptions.append(bad)
        for index, bad in enumerate(corruptions):
            path = Path(temp) / ('invalid_%d.plan' % index)
            path.write_text('\n'.join(bad)+'\n')
            run(path, False)
    print('PASS: 2 synthetic inspect (home/replay) + 10 invalid/mode/direction/cap rejections including absolute J6 ceiling; zero robot connections')


if __name__ == '__main__':main()
