"""Package two motion sets; no ROS dependency and no hardware publishing."""
import bisect
import hashlib
import json
import math
import shutil
import sys
import zipfile
from pathlib import Path

BASE=Path(__file__).resolve().parent
ROOT=BASE.parent
sys.path.insert(0,str(ROOT/'realtime_device_package'))
from control_target import ElbowControlTarget
PREFIX='realtime_20261013_044011_922864Z'
SOURCE=ROOT/'.artifact_build/viewer_before_session_logging_20261007/logs'

def read(path):return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]
def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def main():
    previous=ROOT/'gazebo_offline_quzhou_20261013'
    for src,dest in [(previous/'trajectories',BASE/'elbow'),(previous/'source_logs',BASE/'source_logs/elbow')]:
        shutil.copytree(src,dest,dirs_exist_ok=True)
    original=BASE/'source_logs/combined';original.mkdir(parents=True,exist_ok=True)
    for suffix in ('.inputs.jsonl','.jsonl','.display.jsonl','.comparison.jsonl','.session.json','.display.calibration.json'):
        src=SOURCE/(PREFIX+suffix)
        if src.exists():shutil.copy2(src,original/src.name)
    displays=read(original/(PREFIX+'.display.jsonl'))
    calibration=next(r['timestamp_s'] for r in displays if r.get('event')=='elbow_two_point_calibration')
    rows=[r for r in displays if r.get('valid') and 'filtered_shoulder_deg' in r and r['timestamp_s']>=calibration]
    chunks=[];start=None;low=None
    for i,r in enumerate(rows):
        if start is None and r['filtered_shoulder_deg']>=20:start=i;low=None
        if start is None:continue
        if r['filtered_shoulder_deg']<=10:
            if low is None:low=i
        else:low=None
        done=low is not None and r['timestamp_s']-rows[low]['timestamp_s']>=.5
        if done:
            chunk=rows[start:i+1]
            if max(x['filtered_shoulder_deg'] for x in chunk)>=45: chunks.append(chunk)
            start=None;low=None
    if len(chunks)!=8:raise ValueError('Unexpected combined candidate count')
    combined=[]; metadata=[];offset=0.
    for number,chunk in enumerate(chunks,1):
        begin,end=chunk[0]['timestamp_s'],chunk[-1]['timestamp_s']
        lead=[r for r in rows if begin-1<=r['timestamp_s']<begin]
        chosen=lead+chunk; times=[r['timestamp_s'] for r in chosen]
        begin=times[0]; maxgap=max(b-a for a,b in zip(times,times[1:]))
        if maxgap>.15+1e-8:raise ValueError('Combined source gap exceeds150ms')
        desired=[]
        first=chosen[0]; ramp_duration=1.
        for i in range(41):
            u=i/40;blend=10*u**3-15*u**4+6*u**5
            desired.append((i*.025,first['filtered_shoulder_deg']*blend,first['model_elbow_deg']*blend,None,'synthetic_start_bridge'))
        count=math.ceil((end-begin)*40-1e-7)
        for i in range(1,count+1):
            t=begin+min(i*.025,end-begin); j=min(max(1,bisect.bisect_left(times,t)),len(times)-1)
            a,b=chosen[j-1:j+1];w=(t-a['timestamp_s'])/(b['timestamp_s']-a['timestamp_s'])
            shoulder=a['filtered_shoulder_deg']+w*(b['filtered_shoulder_deg']-a['filtered_shoulder_deg'])
            elbow=a['model_elbow_deg']+w*(b['model_elbow_deg']-a['model_elbow_deg'])
            desired.append((ramp_duration+t-begin,max(0.,shoulder),max(0.,elbow),t,'linear_resample_IMU_shoulder_model_elbow'))
        actual_end=desired[-1][0];s,e=desired[-1][1:3]
        for i in range(1,121):
            u=i/120;blend=10*u**3-15*u**4+6*u**5
            desired.append((actual_end+i*.025,s*(1-blend),e*(1-blend),None,'synthetic_return_to_neutral'))
        for i in range(1,81):desired.append((desired[-1][0]+.025,0.,0.,None,'synthetic_neutral_settle'))
        shoulder_filter=ElbowControlTarget();elbow_filter=ElbowControlTarget();points=[]
        for t,s,e,source_t,process in desired:
            shoulder=shoulder_filter.update(t,s);elbow=elbow_filter.update(t,e)
            points.append({'time_s':t,'source_timestamp_s':source_t,'human_shoulder_target_rad':math.radians(shoulder),
                'human_elbow_target_rad':math.radians(elbow),'segment_id':number,'processing':process,
                'source_IMU_shoulder_deg':s if source_t is not None else None,
                'source_model_elbow_deg':e if source_t is not None else None})
        if max(points[-1]['human_shoulder_target_rad'],points[-1]['human_elbow_target_rad'])>math.radians(.05):raise ValueError('Neutral settle failed')
        points[-1]['human_shoulder_target_rad']=points[-1]['human_elbow_target_rad']=0.
        name=f'jianzhou2_{number:02d}'
        save(BASE/'combined'/(name+'.json'),{'schema_version':1,'kind':'unmapped_human_angles','simulation_only':True,
            'robot_commands_ready':False,'units':{'angle':'radian','time':'second'},'points':points})
        with (BASE/'combined'/(name+'.source_display.jsonl')).open('w',encoding='utf-8') as f:
            for r in chosen:f.write(json.dumps(r,ensure_ascii=False)+'\n')
        for point in points:combined.append({**point,'time_s':offset+point['time_s']})
        metadata.append({'segment_id':number,'file':f'combined/{name}.json','source_begin_s':begin,'source_end_s':end,
            'playback_begin_s':offset,'playback_end_s':combined[-1]['time_s'],'max_source_gap_s':maxgap})
        offset=combined[-1]['time_s']+.025
    save(BASE/'combined/jianzhou2_all.json',{'schema_version':1,'kind':'unmapped_human_angles','simulation_only':True,
        'robot_commands_ready':False,'units':{'angle':'radian','time':'second'},'points':combined})
    elbow=json.loads((BASE/'elbow/quzhou_all.json').read_text(encoding='utf-8'))['points']
    allpoints=[{**p,'action':'elbow'} for p in elbow];offset=allpoints[-1]['time_s']+3
    allpoints.extend({**p,'time_s':p['time_s']+offset,'action':'combined'} for p in combined)
    save(BASE/'all_actions.json',{'schema_version':1,'kind':'unmapped_human_angles','simulation_only':True,
        'robot_commands_ready':False,'units':{'angle':'radian','time':'second'},'points':allpoints})
    save(BASE/'playlist.json',{'elbow':[f'elbow/quzhou_{i:02d}.json' for i in range(1,8)],
        'combined':[f'combined/jianzhou2_{i:02d}.json' for i in range(1,9)],'all':'all_actions.json'})
    manifest={'elbow_candidates':7,'combined_candidates':8,'combined_source':PREFIX,
        'elbow_source':'realtime_20261013_040324_188156Z','combined_angle_source':'IMU shoulder + original model elbow',
        'combined_segments':metadata,'robot_mapping_complete':False,'simulation_only':True,
        'total_playback_seconds':allpoints[-1]['time_s'],
        'processing':['elbow set unchanged from previous package',
            'combined model elbow uncalibrated, no subtract20deg, no force90deg',
            'combined1s synthetic start bridge +3s synthetic return +2s settle',
            'combined two axes smoothed with60deg/s and180deg/s2 limits before sampled export',
            'no GT used to build commands; GT comparisons are for offline assessment only'],
        'sha256':{str(p.relative_to(BASE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (BASE/'source_logs').rglob('*') if p.is_file()}}
    save(BASE/'manifest.json',manifest)
    archive=BASE.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in BASE.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:z.write(p,p.relative_to(ROOT))
    print(json.dumps({'elbow':7,'combined':8,'seconds':manifest['total_playback_seconds'],'zip':str(archive)},indent=2))

if __name__=='__main__':main()
