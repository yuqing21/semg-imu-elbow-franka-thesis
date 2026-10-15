"""JSON lines in/out, optional UDP output to a simulator. No device driver assumed."""
import argparse
import json
import socket
import sys
import torch
from runtime.decoder import Decoder

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['fusion', 'imu_only', 'semg_only'], default='fusion')
    p.add_argument('--device', default='cpu')
    p.add_argument('--window', type=int, default=200)
    p.add_argument('--warmup', type=int, default=12)
    p.add_argument('--smooth-ms', type=float, default=50)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--udp-host', default=None)
    p.add_argument('--udp-port', type=int, default=5005)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    dec = Decoder(a.model, a.device, a.window, a.warmup, a.smooth_ms)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if a.udp_host else None
    print('Ready. Expected features: ' + ', '.join(dec.features), file=sys.stderr)
    for line in sys.stdin:
        try:
            msg = json.loads(line)
            if msg.get('reset') is True:
                dec.reset()
                result = {'valid': False, 'reason': 'reset'}
            else:
                features = msg['features']
                result = dec.push(msg['timestamp_s'], [features[k] for k in dec.features], msg.get('valid', True))
        except (ValueError, TypeError, KeyError) as exc:
            dec.reset()
            result = {'valid': False, 'reason': 'bad_input', 'detail': str(exc)}
        data = json.dumps(result, allow_nan=False)
        print(data, flush=True)
        if sock:
            sock.sendto(data.encode(), (a.udp_host, a.udp_port))
    if sock:
        sock.close()

if __name__ == '__main__':
    main()
