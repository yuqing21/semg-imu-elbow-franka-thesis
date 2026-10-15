"""Decode one complete, chronologically ordered 40 Hz trial from CSV."""
import argparse
import pandas as pd
import torch
from runtime.decoder import Decoder

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--input',required=True,help='CSV containing the model feature columns; one trial, max 1024 frames')
p.add_argument('--output',default='predictions.csv')
p.add_argument('--model',choices=['fusion','imu_only','semg_only'],default='fusion')
p.add_argument('--device',default='cpu')
p.add_argument('--threads',type=int,default=2)
a=p.parse_args()
torch.set_num_threads(a.threads)
dec=Decoder(a.model,a.device)
f=pd.read_csv(a.input)
y,v=dec.predict_sequence(f[dec.features].to_numpy())
out=pd.DataFrame(y,columns=['shoulder_deg','elbow_deg','wrist_rel_x_m','wrist_rel_y_m','wrist_rel_z_m'])
if 'timestamp_s' in f:out.insert(0,'timestamp_s',f.timestamp_s.to_numpy())
out.to_csv(a.output,index=False)
print(a.output)
