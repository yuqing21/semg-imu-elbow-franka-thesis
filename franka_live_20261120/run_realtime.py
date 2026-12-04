"""Control-computer orchestration. Default is offline summary, never movement.

Explicit execution: home all7 -> verify -> local follower holds zero -> wait for
Windows calibration/start+1s neutral -> follow only J4/J6 -> latch stop on loss.
"""
import argparse
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parent
OFFLINE=ROOT.parent/'franka_control_20261119_v3'


def session_config(state,reference,maximum):
    q=state['q'];zero=reference['q_rad']
    targets=zero[:];targets[3]+=math.radians(maximum);targets[5]=min(math.radians(255),targets[5]+math.radians(maximum))
    return dict(robot_model='FR3',robot_model_verified=True,robot_system_limits_verified=True,
        robot_system_version='Protocol7/libfranka0.13.3; exact patch not inferred',
        onsite_envelope_verified=True,home_path_verified=True,replay_path_verified=False,
        limits_source='Conservative common range of published old/current FR3 limits; current onsite home/realtime path confirmation required by launcher',
        physical_min_rad=[-2.7437,-1.7837,-2.9007,-3.0421,-2.8065,.5445,-3.0159],
        physical_max_rad=[2.7437,1.7837,2.9007,-.1518,2.8065,4.5169,3.0159],
        physical_margin_rad=.03,session_min_rad=[min(a,b)-.01 for a,b in zip(q,zero)],
        session_max_rad=[max(a,b,c)+.01 for a,b,c in zip(q,zero,targets)],
        max_velocity_rad_s=[.1]*7,max_acceleration_rad_s2=[.25]*7,max_jerk_rad_s3=[1.]*7,minimum_time_scale=2.,
        note='New per-run config only after explicit --execute --onsite-confirmed. No reuse of yesterday onsite confirmation; no auto recovery. Only home plan uses this file.')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true');p.add_argument('--onsite-confirmed',action='store_true')
    p.add_argument('--max-increment-deg',type=float,default=90.)
    p.add_argument('--seconds',type=float,default=600.)
    args=p.parse_args(argv)
    if not math.isfinite(args.max_increment_deg) or not 0<args.max_increment_deg<=90:p.error('max increment must be (0,90]')
    if not math.isfinite(args.seconds) or not 10<=args.seconds<=600:p.error('seconds must be [10,600]')
    reference=json.loads((ROOT/'zero_reference.json').read_text())
    print(json.dumps(dict(mode='EXPLICIT_EXECUTION_REQUEST' if args.execute else 'OFFLINE_SUMMARY_NO_ROBOT_CONNECTION',
        zero_deg=[round(math.degrees(q),3) for q in reference['q_rad']],
        workflow=['home_verify','hold_zero_wait_windows_calibration','user_starts_following',
                  '1s_neutral_fresh_input','J4_J6_follow','loss_or_stop_latches_brake_no_auto_return'],
        first_test_max_increment_deg=args.max_increment_deg,J6_absolute_ceiling_deg=255.,
        maximum_velocity_rad_s=.1,maximum_acceleration_rad_s2=.25,maximum_jerk_rad_s3=1.),indent=2),flush=True)
    if not args.execute:return 0
    if not args.onsite_confirmed:p.error('Current home and realtime path require --onsite-confirmed; no robot connected')
    # Refuse before moving if another preview/service occupies the network port.
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as probe:
        probe.bind(('127.0.0.1',50160))
    sys.path.insert(0,str(OFFLINE))
    from workflow import operation,read_state,check_at_home
    logs=ROOT/'logs';logs.mkdir(exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ')
    config_path=logs/('home_config_'+stamp+'.json')
    options=SimpleNamespace(config=config_path,reference=ROOT/'zero_reference.json',robot_ip='172.16.0.2',
        state_reader=Path('/opt/semg-fr3/bin/robot_state_once'),binary=OFFLINE/'build/franka_offline_replay',
        session_dir=logs,allow_motion=True,offline_state=None)
    state=read_state(options)
    with config_path.open('x') as f:json.dump(session_config(state,reference,args.max_increment_deg),f,indent=2)
    # Caller explicitly confirmed this run; helper still checks all7 pose/status/limits.
    operation(options,'home',ask=lambda prompt:'CONFIRM_HOME')
    check_at_home(read_state(options),reference)
    zero_file=logs/('zero_'+stamp+'.rad')
    with zero_file.open('x') as f:f.write(' '.join(format(x,'.17g') for x in reference['q_rad'])+'\n')
    csv=logs/('realtime_'+stamp+'.csv');controller=None;receiver=None
    try:
        receiver=subprocess.Popen(['taskset','-c','3',sys.executable,'-u',str(ROOT/'receiver.py'),'--forward-local',
            '--output',str(logs/('network_'+stamp+'.jsonl')),'--duration',str(args.seconds+30),
            '--controller-status',str(csv)+'.status.json'])
        time.sleep(.3)
        if receiver.poll() is not None:raise RuntimeError('Receiver did not start; do not start follower')
        controller=subprocess.Popen([str(ROOT/'build/live_follow'),'--execute',options.robot_ip,
            str(zero_file),str(csv),'I_CONFIRM_ONSITE_REALTIME_PATH',str(args.seconds),str(args.max_increment_deg)])
        try:code=controller.wait()
        except KeyboardInterrupt:
            controller.send_signal(signal.SIGINT)
            print('Stopping via jerk-limited braking; no automatic return.',flush=True)
            code=controller.wait()
        if code:raise RuntimeError('Follower stopped/failed; no automatic retry or return. Review logs.')
        # Keep the receiver available for terminal status acknowledgements.
        time.sleep(2.)
    finally:
        if controller is not None and controller.poll() is None:
            controller.send_signal(signal.SIGINT);controller.wait()
        if receiver is not None and receiver.poll() is None:
            receiver.terminate();receiver.wait()
    return 0


if __name__=='__main__':raise SystemExit(main())
