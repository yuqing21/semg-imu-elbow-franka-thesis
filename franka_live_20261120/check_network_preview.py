"""Explicit PREVIEW ONLY integration check; never forwards to local controller."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from network_sender import Sender
from experiment_mapping import ExperimentMapping,COMBINED,RELATIVE


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--serve',action='store_true');p.add_argument('--send',action='store_true')
    args=p.parse_args()
    if args.serve:
        root=Path(__file__).resolve().parent;log=root/'logs'/('preview_queue_'+str(time.time_ns()))
        with log.with_suffix('.stdout').open('w') as output:
            process=subprocess.Popen([sys.executable,'-u',str(root/'receiver.py'),
                '--output',str(log.with_suffix('.jsonl')),'--duration','30'],
                stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(pid=process.pid,log=str(log.with_suffix('.jsonl')),forwarding=False)))
    elif args.send:
        s=Sender();profile=ExperimentMapping(COMBINED,RELATIVE)
        try:
            time.sleep(.5)
            for i in range(100):
                # A complete synthetic neutral -> peak -> neutral trajectory.
                a=0. if i<20 or i>=80 else max(0.,60*(1-abs(i-50)/30))
                r=dict(valid=True,phase='running',timestamp_s=time.monotonic(),
                       model_elbow_deg=20+a,filtered_elbow_deg=20+a,filtered_shoulder_deg=a,
                       calibration_revision=1,mapping_reference_mode='synthetic_preview_only')
                r.update(profile.apply(r,20.));s.submit(r,False,True,False,True)
                time.sleep(.025)
            s.seal();deadline=time.monotonic()+3
            while not s.end_acked and time.monotonic()<deadline:time.sleep(.02)
            if not s.end_acked or s.abort_requested:raise RuntimeError('Preview queue handshake failed: '+s.status)
            time.sleep(.3)
            print(json.dumps(dict(preview_completed=True,queued_remaining=len(s.frames),
                end_acked=s.end_acked,controller_state=s.controller_state,robot_motion=False)))
            if s.controller_state!='preview_only':raise RuntimeError('Expected preview receiver only')
        finally:s.close()
    else:print('No action. Choose --serve or --send for PREVIEW ONLY network check.')


if __name__=='__main__':main()
