"""Tailscale-only telemetry receiver; preview unless --forward-local is explicit.

Does not import libfranka, recover, home, enable, or start robot control.
"""
import argparse
import json
import math
from pathlib import Path
import socket
import time
from protocol import Gate,SCHEMA


def forwarding_message(frame,status,sequence,now):
    """A rejected heartbeat must not revoke OR renew an existing valid lease.

    The C++ consumer still expires the last accepted lease after500ms. Invalid
    angle frames, explicit STOP, and other protocol failures remain hard stops.
    """
    if frame and frame.get('duplicate'):return None
    if frame is None and status=='heartbeat_requires_fresh_live_source':return None
    valid=frame is not None
    sh=frame.get('shoulder_deg',0.) if frame else 0.;el=frame.get('elbow_deg',0.) if frame else 0.
    age=frame.get('lease_age_s',frame['age_upper_s']) if frame else 999.
    source=frame.get('source_timestamp_s',0.) if frame else 0.
    kind=frame.get('kind','DATA') if frame else 'STOP'
    return f'FRANKA_QUEUE_V2 {sequence} {now:.9f} {age:.9f} {sh:.8f} {el:.8f} {int(valid)} {source:.9f} {kind}\n'


def read_controller_status(path,now,forwarding,clock=None):
    state='waiting_controller' if forwarding else 'preview_only';feedback=None
    if not path:return state,feedback
    try:
        controller=json.loads(path.read_text())
        # Evaluate freshness AFTER reading the concurrently replaced status file.
        # A timestamp captured before the read can precede a newly written file.
        if clock is not None:now=clock()
        if not 0<=now-controller.get('monotonic_s',0)<.5:
            terminal=controller.get('controller_state')
            return (terminal,None) if terminal in ('completed_path','finished','fault') else ('controller_status_stale',None)
        state=controller['controller_state']
        if 0<=now-controller.get('feedback_monotonic_s',0)<.5:
            fields=('actual_j4_rad','actual_j6_rad','target_j4_rad','target_j6_rad','zero_j4_rad','zero_j6_rad')
            if all(type(controller[k]) in (float,int) and math.isfinite(controller[k]) for k in fields):
                feedback={k:controller[k] for k in fields}
                feedback['queue_points']=controller.get('queue_points',0)
                feedback['queue_delay_s']=controller.get('queue_delay_s',0.)
    except (OSError,ValueError,TypeError,KeyError):pass
    return state,feedback


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--bind',default='127.0.0.1');a.add_argument('--port',type=int,default=50160)
    a.add_argument('--allowed-peer',default='127.0.0.1');a.add_argument('--output',type=Path,required=True)
    a.add_argument('--forward-local',action='store_true');a.add_argument('--duration',type=float,default=3600.)
    a.add_argument('--controller-status',type=Path)
    a.add_argument('--verbose',action='store_true',help='Print frame logs in addition to the durable JSONL file')
    args=a.parse_args();args.output.parent.mkdir(parents=True,exist_ok=True)
    gate=Gate(max_age=.5,max_source_age=1.);peer=None;last_challenge=0.;seq=0;last_print=0.;start=time.monotonic()
    with args.output.open('x',encoding='utf-8',buffering=1) as log, socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s, socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as local:
        s.bind((args.bind,args.port));s.settimeout(.02)
        print(json.dumps(dict(event='listening',bind=args.bind,port=args.port,allowed_peer=args.allowed_peer,
                              mode='forward_to_separate_controller' if args.forward_local else 'PREVIEW_ONLY',robot_motion_started=False,
                              network_timeout_ms=500)),flush=True)
        while time.monotonic()-start<args.duration:
            now=time.monotonic()
            if peer is not None and now-last_challenge>=.02:
                s.sendto(json.dumps(gate.challenge(gate.session,now)).encode(),peer);last_challenge=now
            try:data,address=s.recvfrom(8192)
            except socket.timeout:continue
            if address[0]!=args.allowed_peer:continue
            p=None
            try:
                p=json.loads(data)
                if not isinstance(p,dict) or p.get('schema')!=SCHEMA:continue
                if p.get('type')=='hello':
                    if not isinstance(p.get('session'),str) or len(p['session'])!=32:continue
                    peer=address
                    s.sendto(json.dumps(gate.challenge(p['session'],time.monotonic())).encode(),peer)
                    state,feedback=read_controller_status(args.controller_status,time.monotonic(),args.forward_local,clock=time.monotonic)
                    s.sendto(json.dumps(dict(schema=SCHEMA,type='hello_ack',session=gate.session,
                        status='connected_waiting_calibration',controller_state=state,robot_feedback=feedback)).encode(),peer)
                    continue
                if address!=peer:continue
                frame=gate.accept(p,time.monotonic());status='already_accepted' if frame.get('duplicate') else 'accepted';valid=True
            except (ValueError,TypeError,UnicodeDecodeError) as exc:
                frame=None;status=str(exc);valid=False
            now=time.monotonic();seq+=1
            line=forwarding_message(frame,status,seq,now)
            record=dict(received_monotonic_s=now,status=status,valid=valid,
                        forwarding=args.forward_local,frame=frame,
                        local_action=('forward' if line else 'drop_without_lease_refresh'),
                        packet_type=p.get('type') if isinstance(p,dict) else None)
            if isinstance(p,dict) and p.get('type')=='heartbeat':
                age=p.get('latest_source_age_s')
                record['heartbeat_source_age_s']=age if type(age) in (int,float) and math.isfinite(age) else None
                record['heartbeat_source_live_valid']=p.get('source_live_valid') is True
            log.write(json.dumps(record,allow_nan=False)+'\n')
            if args.forward_local and line is not None:
                local.sendto(line.encode(),('127.0.0.1',50161))
            controller_state,feedback=read_controller_status(args.controller_status,now,args.forward_local,clock=time.monotonic)
            log.write(json.dumps(dict(event='controller_status_reply',received_monotonic_s=time.monotonic(),
                controller_state=controller_state,source_sequence=p.get('sequence'),
                robot_feedback_available=feedback is not None),allow_nan=False)+'\n')
            s.sendto(json.dumps(dict(schema=SCHEMA,type='ack',session=gate.session,status=status,ack_sequence=p.get('sequence') if isinstance(p,dict) else None,controller_state=controller_state,robot_feedback=feedback,
                                    age_ms=frame['age_upper_s']*1000 if frame else 0.)).encode(),address)
            if args.verbose and now-last_print>=1:
                print(json.dumps(record,allow_nan=False),flush=True);last_print=now


if __name__=='__main__':main()
