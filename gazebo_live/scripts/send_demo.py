"""Explicit synthetic DEMO test, without sensors/model. Receiver must allow_demo."""
import argparse,json,socket,time,math,uuid,os
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--duration',type=float,default=15)
a=p.parse_args()
mode = os.environ.get('EXPERIMENT_MODE', 'shoulder_elbow')
mapping_ids = {
    'single_elbow': 'single_display',
    'shoulder_elbow': 'combined_model_zero_relative',
    'spatial_shoulder_elbow': 'spatial_imu_forward_reference_model_zero',
}
if mode not in mapping_ids:
    p.error('Unknown EXPERIMENT_MODE')
s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);session=uuid.uuid4().hex
start=time.monotonic();sequence=0
print('SYNTHETIC DEMO ONLY; not a sensor prediction',flush=True)
while time.monotonic()-start<a.duration:
    now=time.monotonic();angle=45*(1-math.cos(2*math.pi*(now-start)/10))
    packet=dict(schema='semg-gazebo-angles/v1',mode='DEMO',session=session,sequence=sequence,
                sent_monotonic_s=now,timestamp_s=now,valid=True,phase='running',
                filtered_shoulder_deg=angle,filtered_elbow_deg=angle,model_elbow_deg=angle,
                experiment_mode=mode,mapping_ready=True,mapping_id=mapping_ids[mode],
                mapping_shoulder_deg=angle,mapping_elbow_deg=angle)
    if mode == 'spatial_shoulder_elbow':
        phase = 2 * math.pi * (now - start) / 8
        amplitude = min((now - start) / 2, 1)
        raw = (amplitude * .25 * math.sin(phase),
               amplitude * (.55 - .25 * math.cos(phase)), -1.)
        norm = math.hypot(*raw)
        packet['mapping_upper_arm_xyz'] = [coordinate / norm for coordinate in raw]
    s.sendto(json.dumps(packet).encode(),('127.0.0.1',50150));sequence+=1;time.sleep(.025)
s.close()
