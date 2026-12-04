"""Replay RECORDED human targets into the local simulation bridge, never as LIVE."""
import argparse
import bisect
import json
import math
from pathlib import Path
import socket
import time
import uuid


def load(path, mode_override=None):
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('kind') != 'unmapped_human_angles' or data.get('simulation_only') is not True:
        raise ValueError('Require simulation-only unmapped human angles, not robot joint coordinates')
    if data.get('units') != dict(angle='radian', time='second'):
        raise ValueError('Expected radians and seconds')
    mode = mode_override or data.get('experiment_mode')
    if mode is None:
        mode = 'single_elbow' if path.parent.name == 'elbow' else 'shoulder_elbow' if path.parent.name == 'combined' else None
    if mode not in ('single_elbow', 'shoulder_elbow'):
        raise ValueError('Select --mode single_elbow or --mode shoulder_elbow')
    points = data['points']
    if not points:
        raise ValueError('Empty trajectory')
    previous = -math.inf
    for p in points:
        values = [p[k] for k in ('time_s','human_shoulder_target_rad','human_elbow_target_rad')]
        if not all(type(x) in (float,int) and math.isfinite(x) for x in values) or values[0] < 0 or values[0] <= previous:
            raise ValueError('Nonfinite angles or nonincreasing time')
        previous = values[0]
    return data, mode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trajectory', type=Path)
    parser.add_argument('--mode', choices=('single_elbow','shoulder_elbow'))
    parser.add_argument('--port', type=int, default=50150)
    parser.add_argument('--check-only', action='store_true', help='Read metadata only, no socket')
    a = parser.parse_args()
    data, mode = load(a.trajectory, a.mode)
    points = data['points']; times = [p['time_s'] for p in points]
    print(json.dumps(dict(input_mode='REPLAY', experiment_mode=mode, frames=len(points),
        duration_s=times[-1], max_interval_s=max((b-a for a,b in zip(times,times[1:])),default=0.),
        note='Recorded human targets; original gaps retained; live model is not executed.'), ensure_ascii=False), flush=True)
    if a.check_only:
        return
    session=uuid.uuid4().hex; sequence=0; skipped=0
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
        def send(point=None):
            nonlocal sequence
            now=time.monotonic()
            packet=dict(schema='semg-gazebo-angles/v1',session=session,sequence=sequence,mode='REPLAY',
                phase='running',valid=point is not None,sent_monotonic_s=now,timestamp_s=now,
                experiment_mode=mode,mapping_ready=point is not None,mapping_id='recorded_human_targets',
                recording_name=a.trajectory.name)
            if point is not None:
                packet.update(mapping_shoulder_deg=math.degrees(point['human_shoulder_target_rad']),
                    mapping_elbow_deg=math.degrees(point['human_elbow_target_rad']),
                    recorded_time_s=point['time_s'],recorded_source_timestamp_s=point.get('source_timestamp_s'),
                    recorded_processing=point.get('processing'))
            sock.sendto(json.dumps(packet,allow_nan=False).encode('utf-8'),('127.0.0.1',a.port))
            sequence+=1
        print('Bridge must allow_replay and have completed homing. Ctrl+C stops replay.', flush=True)
        start=time.monotonic(); i=0
        try:
            while i<len(points):
                remaining=start+times[i]-time.monotonic()
                if remaining>0:
                    time.sleep(min(remaining,.02));continue
                # If the sender stalls, skip overdue targets instead of bursting a backlog.
                due=max(i,bisect.bisect_right(times,time.monotonic()-start)-1)
                skipped+=due-i; i=due
                send(points[i]); i+=1
        except KeyboardInterrupt:
            print('Replay interrupted.', flush=True)
        finally:
            send()  # Invalid end marker -> decelerate/hold, never force a zero step.
            print(f'Replay ended; skipped overdue points={skipped}; request home separately.', flush=True)


if __name__=='__main__':
    main()
