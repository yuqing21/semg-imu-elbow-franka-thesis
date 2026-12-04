"""Explicit user-requested 0 -> 90/90 -> hold 1s -> source end -> home demo.

This reconstructs endpoint motion; it is NOT sampled-trajectory replay or model
accuracy evidence. Default prepares/inspects only, without a robot connection.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
from types import SimpleNamespace

from planner import certify, human_points, map_points, write_plan, J6_MAX_RAD
from workflow import read_json, operation, read_state, check_at_home

ROOT = Path(__file__).resolve().parent


def make_demo(document, reference, config):
    source = human_points(document)
    anchor = reference['q_rad']
    # Source only supplies end angles and nominal phase durations. The user
    # explicitly requested a 90/90 target, which need not occur in one raw frame.
    index = min(range(1, len(source)-1),
                key=lambda i: sum((source[i][k]-math.pi/2)**2 for k in (1, 2)))
    peak_time = source[index][0]
    nominal = [(0., 0., 0.), (peak_time, math.pi/2, math.pi/2),
               (source[-1][0], source[-1][1], source[-1][2])]
    mapped = map_points(nominal, anchor, config['signs_J4_J6'],
                        config['gains_J4_J6'], config['max_robot_delta_deg_J4_J6'])
    peak = mapped[1][1][:]
    # Executor can apply at most .001rad initial-pose compensation. Reserve
    # .0011rad here so that compensation cannot cross the absolute 255deg cap.
    peak[5] = min(peak[5], J6_MAX_RAD - .0011)
    up = certify([(0., anchor), (max(.1, peak_time), peak)], config)
    down = certify([(0., peak), (max(.1, source[-1][0]-peak_time), mapped[-1][1])], config)
    up_end = up[0][-1][0]
    rows = [(0., anchor), (up_end, peak), (up_end+1., peak),
            (up_end+1.+down[0][-1][0], mapped[-1][1])]
    # Both movement phases separately satisfy exact quintic derivative limits;
    # the constant 1-second hold has zero velocity/acceleration/jerk.
    if rows[-1][0] > 300:
        raise ValueError('Endpoint demo exceeds 300s limit')
    certified = (rows, *up[1:6], rows[-1][0]/source[-1][0])
    audit = dict(mode='user_requested_endpoint_reconstruction',
                 raw_source_unchanged=True, raw_samples_replayed=False,
                 requested_human_peak_deg=[90.,90.],
                 robot_peak_deg=[math.degrees(peak[3]),math.degrees(peak[5])],
                 source_timing_reference_index=index, source_timing_reference=source[index],
                 source_final_point=source[-1], hold_seconds=1.,
                 up_seconds=up_end, down_seconds=down[0][-1][0],
                 duration_seconds=rows[-1][0],
                 absolute_j6_ceiling_deg=255., compensation_headroom_rad=.0011,
                 note='Endpoint demonstration; intermediate raw data are not replayed. Not reconstruction accuracy evidence.')
    return rows, certified, audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--execute-user-verified-session', action='store_true')
    args = p.parse_args()
    config = read_json(args.config)
    reference_path = ROOT/'home_reference.json'
    reference = read_json(reference_path)
    source = read_json(args.source)
    rows, certified, audit = make_demo(source, reference, config)
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)
    if not args.execute_user_verified_session:
        print('PREVIEW ONLY; no robot connection', flush=True)
        return
    if not all(config.get(flag) is True for flag in (
            'robot_system_limits_verified','onsite_envelope_verified',
            'home_path_verified','replay_path_verified')):
        raise ValueError('Onsite/limits verification missing')
    options = SimpleNamespace(config=args.config.resolve(),reference=reference_path,
            robot_ip='172.16.0.2',state_reader=Path('/opt/semg-fr3/bin/robot_state_once'),
            binary=ROOT/'build/franka_offline_replay',session_dir=ROOT/'sessions',
            allow_motion=True,offline_state=None)
    # User explicitly authorized zero then playback and stated onsite validation.
    # No recovery/retry/enable operations are performed by this entry point.
    operation(options, 'home', ask=lambda prompt:'CONFIRM_HOME')
    if read_json(args.config) != config or read_json(reference_path) != reference or read_json(args.source) != source:
        raise ValueError('Configuration/source changed; stop after home')
    check_at_home(read_state(options), reference)
    options.session_dir.mkdir(exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ')
    plan=options.session_dir/('endpoint_demo_'+stamp+'.plan')
    provenance=dict(audit,source_path=str(args.source.resolve()),
        source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
        user_authorization='User requested startup, confirmed onsite verification, then requested one 1s top hold and final return to zero')
    report=write_plan(plan,rows,config,certified,provenance)
    # write_plan's generic retiming note is superseded for this explicit hold demo.
    report['retiming_method']='Two independently limited quintic movements and exactly 1s hold'
    plan.with_suffix('.audit.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    subprocess.run([str(options.binary),'--inspect',str(plan)],check=True)
    subprocess.run([str(options.binary),'--execute',options.robot_ip,str(plan),
                    str(plan.with_suffix('.feedback.csv')),
                    'I_CONFIRM_PHYSICAL_LIMITS_MAPPING_AND_CLEAR_WORKSPACE','--confirm-onsite'],check=True)
    state=read_state(options)
    try:
        check_at_home(state,reference)
        print('Final recorded point is zero; feedback confirms zero, no redundant move needed.',flush=True)
    except ValueError:
        operation(options,'home',ask=lambda prompt:'CONFIRM_HOME')
    print('COMPLETED: home -> endpoint90/90 -> hold1s -> final source point -> verified home',flush=True)


if __name__=='__main__':
    main()
