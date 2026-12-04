"""Prepare explicit seven-joint home; execute only a reviewed prepared snapshot.

Never starts the telemetry receiver or realtime follower.
"""
import argparse
from datetime import datetime,timezone
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from run_realtime import ROOT,OFFLINE,session_config


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute-prepared',type=Path)
    p.add_argument('--onsite-confirmed',action='store_true')
    p.add_argument('--cpu',type=int,help='Pin this operation and child executor to an observed available CPU')
    args=p.parse_args()
    if args.cpu is not None:
        if args.cpu not in os.sched_getaffinity(0):p.error('Requested CPU is not available')
        os.sched_setaffinity(0,{args.cpu})
    sys.path.insert(0,str(OFFLINE))
    from workflow import read_state,operation,check_at_home
    from planner import home_points
    options=SimpleNamespace(robot_ip='172.16.0.2',offline_state=None,allow_motion=False,
        state_reader=Path('/opt/semg-fr3/bin/robot_state_once'),
        reference=ROOT/'zero_reference.json',binary=OFFLINE/'build/franka_offline_replay',session_dir=ROOT/'logs')
    reference=json.loads(options.reference.read_text());state=read_state(options)
    if args.execute_prepared:
        if not args.onsite_confirmed:p.error('Current full home path requires explicit onsite confirmation')
        prepared=json.loads(args.execute_prepared.read_text())
        if reference!=prepared['reference']:raise ValueError('Zero changed; prepare a new reviewed home')
        if max(abs(a-b) for a,b in zip(state['q'],prepared['state']['q']))>.01:
            raise ValueError('Robot moved since preparation; review a new path')
        c=prepared['config'];c.update(onsite_envelope_verified=True,home_path_verified=True,execution_cpu=args.cpu)
        stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ')
        options.config=ROOT/'logs'/('home_only_config_'+stamp+'.json')
        with options.config.open('x') as f:json.dump(c,f,indent=2)
        options.allow_motion=True
        operation(options,'home',ask=lambda prompt:'CONFIRM_HOME')
        check_at_home(read_state(options),reference)
        print('HOME ONLY COMPLETED; no realtime follower/receiver started',flush=True)
        return
    rows=home_points(state,reference);c=session_config(state,reference,20)
    c.update(onsite_envelope_verified=False,home_path_verified=False,
             note='Numerically prepared HOME ONLY. Await current onsite full7-joint path confirmation; no execution yet.')
    duration=10.
    for j in range(7):
        for _,q in rows:
            if not c['physical_min_rad'][j]+.03<=q[j]<=c['physical_max_rad'][j]-.03:
                raise ValueError('Prepared endpoint outside conservative limits')
        d=abs(rows[1][1][j]-rows[0][1][j])
        duration=max(duration,1.875*d/.1,math.sqrt(10/math.sqrt(3)*d/.25),(60*d)**(1/3))
    if max(q[5] for _,q in rows)>math.radians(255):raise ValueError('J6 exceeds255deg')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ');options.session_dir.mkdir(exist_ok=True)
    path=options.session_dir/('prepared_home_'+stamp+'.json')
    result=dict(state=state,reference=reference,config=c,kind='home_only',
        approximate_duration_s=duration*1.01,
        start_deg=[math.degrees(x) for x in state['q']],target_deg=[math.degrees(x) for x in reference['q_rad']],
        delta_deg=[math.degrees(b-a) for a,b in zip(state['q'],reference['q_rad'])],onsite_confirmation=False)
    with path.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(dict(prepared_file=str(path),**{k:result[k] for k in ('kind','approximate_duration_s','start_deg','target_deg','delta_deg','onsite_confirmation')}),indent=2),flush=True)


if __name__=='__main__':main()
