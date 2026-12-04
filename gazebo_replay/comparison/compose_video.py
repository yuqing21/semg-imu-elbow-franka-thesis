#!/usr/bin/env python3
import json,math,sys,csv
from pathlib import Path
import cv2,numpy as np
BASE=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent
FPS=30;W,H=1600,900
BG=(24,20,16);WHITE=(240,241,244);MUTED=(161,157,150);CYAN=(225,203,74);ORANGE=(89,165,246)
def put(im,text,pos,scale=.7,color=WHITE,thick=1):
 cv2.putText(im,text,pos,cv2.FONT_HERSHEY_SIMPLEX,scale,color,thick,cv2.LINE_AA)
def loadframes(path):
 v=cv2.VideoCapture(str(path));frames=[]
 while True:
  ok,f=v.read()
  if not ok:break
  frames.append(f)
 v.release()
 if not frames:raise RuntimeError(f'No video frames: {path}')
 return frames
def closest(ts,t):
 i=int(np.searchsorted(ts,t));options=[max(0,min(len(ts)-1,i)),max(0,min(len(ts)-1,i-1))];return min(options,key=lambda x:abs(ts[x]-t))
def fit(canvas,img,x,y,w,h):
 scale=min(w/img.shape[1],h/img.shape[0]);ww=int(img.shape[1]*scale);hh=int(img.shape[0]*scale);res=cv2.resize(img,(ww,hh),interpolation=cv2.INTER_LANCZOS4);xx=x+(w-ww)//2;yy=y+(h-hh)//2;canvas[yy:yy+hh,xx:xx+ww]=res
align={g:json.load(open(BASE/'video'/folder/'alignment.json')) for g,folder in [('elbow','quzhou_depth_segments'),('combined','depth_dataset_segments')]}
ANGLE_ERRORS='--angle-errors' in sys.argv
references={}
if ANGLE_ERRORS:
 for group,session in [('elbow','realtime_20261013_040324_188156Z'),('combined','realtime_20261013_044011_922864Z')]:
  refs={}
  for line in (BASE/'source_logs'/group/(session+'.comparison.jsonl')).read_text().splitlines():
   r=json.loads(line)
   if r.get('reference_valid') and all(isinstance(r.get(k),(int,float)) and math.isfinite(r[k]) for k in ['gt_timestamp_s','gt_shoulder_deg','gt_elbow_deg']):
    ts=r['gt_timestamp_s']
    if ts not in refs or abs(r.get('alignment_delta_s',1)) < abs(refs[ts].get('alignment_delta_s',1)):
     refs[ts]=r
  times=np.array(sorted(refs));references[group]=(times,[refs[t] for t in times])
entries=[('elbow','quzhou',i) for i in range(1,6)]+[('combined','jianzhou2',i) for i in range(1,6)]
if '--sample' in sys.argv:entries=entries[:1]
stem='franka_depth_comparison_10_actions'+('_angle_errors' if ANGLE_ERRORS else '')
output=OUT/((stem+'_sample.mp4') if '--sample' in sys.argv else stem+'.mp4')
writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'avc1'),FPS,(W,H))
if not writer.isOpened():raise RuntimeError('H264 encoder unavailable')
chapters=[];global_frame=0;qa=[];error_rows=[]
for ordinal,(group,prefix,index) in enumerate(entries,1):
 name=f'{prefix}_{index:02d}';meta=json.load(open(OUT/'raw'/f'{name}.json'));raw=loadframes(OUT/'raw'/f'{name}.mp4')
 if len(raw)!=len(meta['frames']):raise RuntimeError('Recorded timestamps/frame count mismatch')
 seg=align[group]['segments'][index-1];folder='quzhou_depth_segments' if group=='elbow' else 'depth_dataset_segments';depth=loadframes(BASE/'video'/folder/seg['file'])
 timestamps=np.array(seg['frame_log_timestamps_s'])
 if len(depth)!=len(timestamps):raise RuntimeError('Depth frame/timestamp count mismatch')
 doc=json.load(open(meta['trajectory_file']));p=doc['points'];offset=np.median([q['source_timestamp_s']-q['time_s'] for q in p if q.get('source_timestamp_s') is not None]);sim_times=np.array([f['time_s'] for f in meta['frames']])
 begin,end=float(timestamps[0]),float(timestamps[-1]);duration=end-begin;count=round(duration*FPS)+1
 mapped_t=np.array([q['time_s'] for q in p]);shoulder=np.array([q['human_shoulder_target_rad'] for q in p]);elbow=np.array([q['human_elbow_target_rad'] for q in p]);peak_t=mapped_t[np.argmax(elbow if group=='elbow' else shoulder)]
 errors=[];clipframes=[]
 def render(source_time,save_error=False):
  sim_t=source_time-offset;si=closest(sim_times,sim_t);di=closest(timestamps,source_time);record=meta['frames'][si];errors.append(abs(sim_times[si]-sim_t))
  canvas=np.full((H,W,3),BG,np.uint8)
  cv2.rectangle(canvas,(34,32),(45,73),ORANGE,-1)
  title='QUZHOU' if group=='elbow' else 'JIANZHOU'
  put(canvas,f'{ordinal:02d} / 10   {title}  {index:02d}',(65,66),1.13,WHITE,2)
  if not ANGLE_ERRORS:
   put(canvas,'ELBOW FLEXION' if group=='elbow' else 'SHOULDER + ELBOW',(1070,61),.74,MUTED)
  cv2.line(canvas,(34,95),(1566,95),(65,59,49),1)
  put(canvas,'DEPTH CAMERA',(46,134),.85,CYAN,2);put(canvas,'GAZEBO  /  FRANKA',(826,134),.85,ORANGE,2)
  cv2.rectangle(canvas,(34,155),(790,802),(12,12,12),-1);cv2.rectangle(canvas,(810,155),(1566,802),(12,12,12),-1)
  fit(canvas,depth[di],42,163,740,631)
  scene=raw[si][140:670,280:780]
  fit(canvas,scene,818,163,740,631)
  shoulder_deg=math.degrees(math.pi/2-record['joint2']);elbow_deg=math.degrees(record['joint4'])
  if ANGLE_ERRORS:
   ref_times,ref_rows=references[group];ri=closest(ref_times,float(timestamps[di]));ref=ref_rows[ri]
   match_delta=float(ref_times[ri]-timestamps[di]);valid=abs(match_delta)<=.075
   ds=ref['gt_shoulder_deg'] if valid else None;de=ref['gt_elbow_deg'] if valid else None
   es=shoulder_deg-ds if valid else None;ee=elbow_deg-de if valid else None
   put(canvas,'ANGLE ERROR  =  SIMULATION - DEPTH LOG',(870,35),.56,MUTED)
   label=f'SHOULDER {es:+6.1f} deg    ELBOW {ee:+6.1f} deg' if valid else 'SHOULDER  N/A        ELBOW  N/A'
   put(canvas,label,(870,69),.76,ORANGE,2)
   camera_label=f'DEPTH LOG: S {ds:5.1f} deg   E {de:5.1f} deg' if valid else 'DEPTH LOG REFERENCE: N/A'
   put(canvas,camera_label,(44,785),.64,CYAN,2)
   if save_error:
    error_rows.append({'action':name,'video_time_s':global_frame/FPS,'source_time_s':source_time,'displayed_depth_frame_time_s':float(timestamps[di]),'depth_reference_time_s':float(ref_times[ri]) if valid else None,'depth_reference_delta_s':match_delta if valid else None,'sim_frame_time_s':float(sim_times[si]),'reference_valid':valid,'sim_shoulder_deg':shoulder_deg,'sim_elbow_deg':elbow_deg,'depth_shoulder_deg':ds,'depth_elbow_deg':de,'shoulder_error_deg':es,'elbow_error_deg':ee})
  put(canvas,f'TIME  {source_time-begin:05.2f} / {duration:.2f} s',(44,840),.68,MUTED)
  put(canvas,f'SHOULDER  {shoulder_deg:5.1f} deg    ELBOW  {elbow_deg:5.1f} deg',(826,840),.67,WHITE)
  cv2.rectangle(canvas,(34,864),(1566,870),(60,54,44),-1);ratio=(source_time-begin)/duration;cv2.rectangle(canvas,(34,864),(34+int(1532*ratio),870),ORANGE,-1)
  return canvas
 # A short hold at each boundary separates the ten actions without changing motion speed.
 first=render(begin)
 for _ in range(15):writer.write(first);global_frame+=1
 chapter_start=global_frame/FPS-.5
 for i in range(count):
  st=min(end,begin+i/FPS);im=render(st,save_error=ANGLE_ERRORS);writer.write(im);global_frame+=1
  if i in [0,count//2,count-1] or abs(st-offset-peak_t)<1/FPS:
   if i in [0,count//2,count-1]:cv2.imwrite(str(OUT/f'qa_{"errors_" if ANGLE_ERRORS else ""}{name}_{i:04d}.jpg'),im)
 last=render(end)
 for _ in range(15):writer.write(last);global_frame+=1
 chapters.append({'action':name,'start_s':chapter_start,'end_s':global_frame/FPS,'source_log_begin_s':begin,'source_log_end_s':end,'trajectory_source_offset_s':float(offset),'max_sim_frame_alignment_error_s':max(errors),'depth_frames':len(depth),'gazebo_frames':len(raw),'controller_error_code':meta['controller_error_code']})
 qa.append(cv2.resize(render(min(end,max(begin,offset+peak_t))),(640,360)))
 print('COMPOSED',name,'source seconds',round(duration,3),'max sim timing error',round(max(errors),4),flush=True)
writer.release();(OUT/(stem+('_sample_chapters.json' if '--sample' in sys.argv else '_chapters.json'))).write_text(json.dumps(chapters,indent=2))
if error_rows:
 with (OUT/(stem+('_sample.csv' if '--sample' in sys.argv else '.csv'))).open('w',newline='') as stream:
  writer_csv=csv.DictWriter(stream,fieldnames=list(error_rows[0]));writer_csv.writeheader();writer_csv.writerows(error_rows)
if qa:
 rows=[]
 for i in range(0,len(qa),2):rows.append(np.hstack(qa[i:i+2]) if len(qa[i:i+2])==2 else np.hstack([qa[i],np.zeros_like(qa[i])]))
 cv2.imwrite(str(OUT/(stem+('_sample_contact.jpg' if '--sample' in sys.argv else '_contact.jpg'))),np.vstack(rows))
print('OUTPUT',output,'duration',global_frame/FPS,flush=True)
