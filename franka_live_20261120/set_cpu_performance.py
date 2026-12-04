"""Administrator helper: temporary CPU governor setting, NO robot/network calls.

Run locally: sudo python3 set_cpu_performance.py
Restore: sudo python3 set_cpu_performance.py --restore logs/cpu_governors_....json
"""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import socket


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--restore',type=Path);a=p.parse_args()
    if socket.gethostname().split('.')[0]!='herbert':raise SystemExit('This helper is for Herbert only')
    if os.geteuid()!=0:raise SystemExit('Run with sudo locally; do not send the password to chat')
    base=Path('/sys/devices/system/cpu/cpufreq').resolve()
    policies=sorted(base.glob('policy*/scaling_governor'))
    if not policies:raise SystemExit('No CPU governor controls found')
    # Refuse while one of our physical controllers is running.
    for proc in Path('/proc').glob('[0-9]*/cmdline'):
        try:args=proc.read_bytes().split(b'\0')
        except (PermissionError,FileNotFoundError,ProcessLookupError):continue
        if args and Path(args[0].decode(errors='replace')).name in ('live_follow','franka_offline_replay'):
            raise SystemExit('Controller is running; no settings changed')
    if a.restore:
        desired=json.loads(a.restore.read_text())['governors']
        for name,value in desired.items():
            target=Path(name)
            if target.resolve() not in [x.resolve() for x in policies]:raise SystemExit('Restore path outside CPU governor controls')
            allowed=(target.parent/'scaling_available_governors').read_text().split()
            if value not in allowed:raise SystemExit('Unsupported restored governor')
    else:
        for target in policies:
            if 'performance' not in (target.parent/'scaling_available_governors').read_text().split():
                raise SystemExit('Performance governor unavailable; no changes made')
        old={str(x):x.read_text().strip() for x in policies}
        logs=Path(__file__).resolve().parent/'logs';logs.mkdir(exist_ok=True)
        backup=logs/('cpu_governors_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ')+'.json')
        with backup.open('x') as f:json.dump(dict(governors=old),f,indent=2)
        print('Backup:',backup,flush=True)
        desired={str(x):'performance' for x in policies}
    for name,value in desired.items():Path(name).write_text(value+'\n')
    print(json.dumps({str(x):x.read_text().strip() for x in policies},indent=2))
    print('Temporary CPU settings only. No robot motion, network settings, or boot configuration changed.')


if __name__=='__main__':main()
