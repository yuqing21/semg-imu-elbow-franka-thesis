"""Linux-only full software chain with a simulated plant; NO physical controller."""
import json
import argparse
from pathlib import Path
import subprocess
import sys
import time
from network_sender import Sender
from experiment_mapping import ExperimentMapping,SINGLE,COMBINED,RELATIVE


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inject-stale-heartbeat',action='store_true')
    parser.add_argument('--sustained-stale-heartbeats',action='store_true')
    parser.add_argument('--single',action='store_true',help='Exercise the calibrated elbow mapping with fixed shoulder')
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    directory=root/'logs'/('full_chain_'+str(time.time_ns()));directory.mkdir()
    handles=[];processes=[];sender=None
    try:
        def launch(args,name):
            handle=(directory/name).open('w');handles.append(handle)
            p=subprocess.Popen(args,stdout=handle,stderr=subprocess.STDOUT);processes.append(p);return p
        simulated=launch([str(root/'build/live_follow'),'--network-dry-run-single' if args.single else '--network-dry-run',str(directory/'status.json')],'simulator.stdout')
        bridge=launch(['taskset','-c','3',sys.executable,'-u',str(root/'receiver.py'),
            '--bind','127.0.0.1','--allowed-peer','127.0.0.1','--forward-local',
            '--controller-status',str(directory/'status.json'),'--output',str(directory/'network.jsonl'),
            '--duration','65'],'receiver.stdout')
        time.sleep(.5)
        if simulated.poll() is not None or bridge.poll() is not None:raise RuntimeError('Dry-run startup failed')
        sender=Sender(host='127.0.0.1');profile=ExperimentMapping(SINGLE if args.single else COMBINED,RELATIVE)
        original_next=sender.next_packet;injected=[];injection_start=time.monotonic()+2.
        def inject(nonce,now):
            packet=original_next(nonce,now)
            if (packet and packet.get('type')=='heartbeat' and now>=injection_start
                and (args.sustained_stale_heartbeats or (args.inject_stale_heartbeat and not injected))):
                packet=dict(packet,latest_source_age_s=.251,source_live_valid=False);injected.append(now)
            # Sustained failure also stops angle updates, so no other packet can
            # renew the last good lease. This branch has no physical robot API.
            if args.sustained_stale_heartbeats and now>=injection_start and packet and packet.get('type')=='angles':return None
            return packet
        sender.next_packet=inject
        for i in range(160):
            # Neutral1.5s, up to20deg, hold, return, then neutral.
            value=0. if i<30 else (min(20.,(i-30)*.5) if i<90 else max(0.,20-(i-90)*.5))
            row=dict(valid=True,phase='running',timestamp_s=time.monotonic(),
                model_elbow_deg=15+value,filtered_elbow_deg=value if args.single else 15+value,filtered_shoulder_deg=value,
                calibration_revision=1,mapping_reference_mode='synthetic_no_robot')
            row.update(profile.apply(row,15.));sender.submit(row,False,True,args.single,not args.single)
            if args.sustained_stale_heartbeats and simulated.poll() is not None:
                records=[json.loads(line) for line in (directory/'network.jsonl').read_text().splitlines()]
                rejected=[r for r in records if r.get('status')=='heartbeat_requires_fresh_live_source']
                if simulated.returncode==0 or not rejected:raise RuntimeError('Continuous stale input did not stop safely')
                output=dict(passed=True,robot_connected=False,expected_stale_input_stop=True,
                            injected_heartbeats=len(injected),log_directory=str(directory))
                (directory/'result.json').write_text(json.dumps(output,indent=2));print(json.dumps(output),flush=True);return
            if sender.abort_requested:raise RuntimeError('Sender aborted: '+sender.status)
            time.sleep(.05)
        sender.seal(return_to_zero=True)
        deadline=time.monotonic()+45
        while time.monotonic()<deadline:
            if sender.controller_state=='completed_path':break
            if sender.abort_requested or simulated.poll() not in (None,0):raise RuntimeError('Dry-run failed')
            time.sleep(.05)
        else:raise RuntimeError('Dry-run completion acknowledgement timed out')
        if simulated.wait(timeout=3)!=0:raise RuntimeError('Simulated controller failed')
        sender.finish_completed()
        if args.inject_stale_heartbeat:
            records=[json.loads(line) for line in (directory/'network.jsonl').read_text().splitlines()]
            rejected=[r for r in records if r.get('status')=='heartbeat_requires_fresh_live_source']
            if len(injected)!=1 or len(rejected)!=1 or rejected[0].get('local_action')!='drop_without_lease_refresh':
                raise RuntimeError('Stale heartbeat injection was not exercised exactly once')
        output=dict(passed=True,robot_connected=False,log_directory=str(directory),end_acked=sender.end_acked,
                    injected_heartbeats=len(injected),mapping_id=profile.identity)
        (directory/'result.json').write_text(json.dumps(output,indent=2))
        print(json.dumps(output),flush=True)
    except Exception:
        print('Dry-run logs: '+str(directory),flush=True)
        raise
    finally:
        if sender:sender.close()
        for p in reversed(processes):
            if p.poll() is None:p.terminate();p.wait(timeout=5)
        for handle in handles:handle.close()


if __name__=='__main__':main()
