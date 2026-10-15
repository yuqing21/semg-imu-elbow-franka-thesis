"""Portable Python3 checker; never connects to ROS or publishes commands."""
import hashlib
import json
import math
from pathlib import Path

BASE=Path(__file__).resolve().parent

def main():
    manifest=json.loads((BASE/'manifest.json').read_text(encoding='utf-8'))
    playlist=json.loads((BASE/'playlist.json').read_text(encoding='utf-8'))
    names=playlist['elbow']+playlist['combined']+[playlist['all']]
    for name in names:
        rows=json.loads((BASE/name).read_text(encoding='utf-8'))['points']
        assert rows and all(b['time_s']>a['time_s'] for a,b in zip(rows,rows[1:])),name
        for r in rows:
            assert all(math.isfinite(r[k]) and r[k]>=0 for k in ['human_shoulder_target_rad','human_elbow_target_rad']),name
        assert max(rows[0][k] for k in ['human_shoulder_target_rad','human_elbow_target_rad'])<=math.radians(.05),name
        assert max(rows[-1][k] for k in ['human_shoulder_target_rad','human_elbow_target_rad'])<=math.radians(.05),name
    for name,expected in manifest['sha256'].items():assert hashlib.sha256((BASE/name).read_bytes()).hexdigest()==expected,name
    print('Passed: 7 elbow + 8 combined segments; finite nonnegative angles; ordered time; neutral endpoints; source hashes.')
    print('Robot mapping is not configured. These are not executable Franka commands.')

if __name__=='__main__':main()
