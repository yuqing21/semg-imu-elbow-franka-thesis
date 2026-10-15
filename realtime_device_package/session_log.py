"""Auditable session logging and UNSMOOTHED offline trajectory candidates."""
import csv
import json
import math
from pathlib import Path


def clean(value):
    if isinstance(value,float) and not math.isfinite(value): return None
    if isinstance(value,dict): return {k:clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [clean(v) for v in value]
    return value


class SessionLog:
    def __init__(self, output, metadata):
        self.output=Path(output)
        self.prefix=self.output.with_suffix('')
        self.id=self.output.stem
        self.frames_path=self.output.with_suffix('.frames.jsonl')
        self.comparison_path=self.output.with_suffix('.comparison.jsonl')
        self.manifest_path=self.output.with_suffix('.session.json')
        self.events_path=self.output.with_suffix('.events.jsonl')
        self.metadata=clean(metadata)
        self.segment=None
        self.segments=[]
        self.frame_count=0
        self.closed=False
        for path in (self.frames_path,self.comparison_path,self.manifest_path,self.events_path):
            if path.exists(): raise FileExistsError(str(path))
        self._manifest('recording')

    def _append(self,path,row):
        with path.open('a',encoding='utf-8') as f:
            f.write(json.dumps(clean(row),ensure_ascii=False,allow_nan=False)+'\n')

    def event(self,row):
        if not self.closed:self._append(self.events_path,dict(row,session_id=self.id))

    def begin_segment(self,action,timestamp,automatic=False):
        if self.segment is not None:self.end_segment(timestamp,'next_segment')
        self.segment={'id':len(self.segments)+1,'action':action,'start_s':timestamp,'end_s':None,'stage':'outbound'}
        self.segments.append(self.segment)
        self.event(dict(event='segment_start',timestamp_s=timestamp,segment_id=self.segment['id'],action=action,automatic=automatic))

    def end_segment(self,timestamp,reason='user'):
        if self.segment is not None:
            self.segment['end_s']=timestamp
            self.event(dict(event='segment_end',timestamp_s=timestamp,segment_id=self.segment['id'],action=self.segment['action'],reason=reason))
            self.segment=None

    def mark_stage(self,stage,timestamp):
        if self.segment is not None:self.segment['stage']=stage
        self.event(dict(event='user_'+stage,timestamp_s=timestamp,
            segment_id=None if self.segment is None else self.segment['id'],source='user_button'))

    def frame(self,message,displayed,phase,calibration_revision,display_reason=None,current_filter=None):
        t=message['timestamp_s']; result=message.get('result',{})
        segment=self.segment if self.segment and t>=self.segment['start_s'] else None
        row=dict(timestamp_s=t,session_id=self.id,frame_index=message.get('frame_index'),phase=phase,
            segment_id=None if segment is None else segment['id'],action=None if segment is None else segment['action'],
            segment_time_s=None if segment is None else t-segment['start_s'],
            motion_stage=None if segment is None else segment['stage'],display_reason=display_reason,filter=current_filter,
            input_valid=bool(message.get('input_valid',False)),model_valid=bool(result.get('valid',False)),
            display_valid=displayed is not None,model_reason=result.get('reason'),buffer_frames=result.get('buffer_frames'),
            calibration_revision=calibration_revision,features=message.get('features'),
            imu_orientation_wxyz=message.get('imu_orientation_wxyz'),result_latency_ms=message.get('result_latency_ms'),
            inference_ms=result.get('inference_ms'),model_shoulder_deg=result.get('shoulder_deg'),model_elbow_deg=result.get('elbow_deg'),
            model_wrist_xyz_m=result.get('wrist_rel_xyz_m'),model_velocity=result.get('velocity_raw'),
            display_shoulder_deg=None if displayed is None else displayed.get('shoulder_deg'),
            display_elbow_deg=None if displayed is None else displayed.get('elbow_deg'),
            control_elbow_deg=None if displayed is None else displayed.get('control_elbow_deg'),
            display_wrist_xyz_m=None if displayed is None else displayed.get('wrist_rel_xyz_m'),
            dropped_packets=message.get('dropped_packets'))
        self._append(self.frames_path,row);self.frame_count+=1

    def comparison(self,row):
        if not self.closed:self._append(self.comparison_path,dict(row,session_id=self.id))

    def _manifest(self,status,exit_code=None):
        data=dict(schema_version=1,session_id=self.id,status=status,exit_code=exit_code,
            metadata=self.metadata,segments=self.segments,model_output_frames=self.frame_count,
            files={k:str(v) for k,v in {'raw_results':self.output,'inputs_40hz':self.output.with_suffix('.inputs.jsonl'),
                'display':self.output.with_suffix('.display.jsonl'),'frames':self.frames_path,
                'comparisons':self.comparison_path,'events':self.events_path,
                'calibration':self.output.with_suffix('.display.calibration.json'),
                'offline_csv':self.output.with_suffix('.offline.csv')}.items()},
            clock='same-host time.monotonic seconds; NOT UTC',units={'angles':'degrees','position':'metres'},
            trajectory_ready=False,joint_mapping={},
            limitations=['No interpolation, filtering, angle scaling or joint mapping applied during CSV export.',
                'Missing/invalid data are blank, never zero. CSV cadence follows model outputs, not fixed 40Hz.',
                'Display XYZ is an IMU/angle-based schematic, not robot end-effector ground truth.',
                'segment labels and hold/return/home markers are user annotations, not verified detections.'])
        self.manifest_path.write_text(json.dumps(clean(data),ensure_ascii=False,indent=2),encoding='utf-8')

    def close(self,timestamp,exit_code=0):
        self.end_segment(timestamp,'session_stop')
        self.closed=True
        rows=[json.loads(l) for l in self.frames_path.read_text(encoding='utf-8').splitlines()] if self.frames_path.exists() else []
        comparison={}
        if self.comparison_path.exists():
            comparison={round(r['timestamp_s'],6):r for r in (json.loads(l) for l in self.comparison_path.read_text(encoding='utf-8').splitlines())}
        fields=['session_id','frame_index','timestamp_s','phase','segment_id','action','segment_time_s','motion_stage','filter','display_reason',
            'input_valid','model_valid','display_valid','model_reason','buffer_frames','calibration_revision',
            'inference_ms','result_latency_ms','model_shoulder_deg','model_elbow_deg','display_shoulder_deg','display_elbow_deg','control_elbow_deg',
            'gt_valid','gt_reason','gt_timestamp_s','alignment_delta_s','gt_shoulder_deg','gt_elbow_deg',
            'model_shoulder_error_deg','model_elbow_error_deg','display_shoulder_error_deg','display_elbow_error_deg']
        fields += [f'{source}_wrist_{a}_m' for source in ('model','display','gt') for a in 'xyz']
        with self.output.with_suffix('.offline.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader()
            for row in rows:
                reference=comparison.get(round(row['timestamp_s'],6))
                row['gt_valid']=bool(reference and reference.get('reference_valid',reference.get('valid')))
                row['gt_reason']='no_reference' if reference is None else reference.get('reason')
                if reference is not None:
                    row['gt_wrist_xyz_m']=reference.get('gt_wrist_xyz_m')
                    for k in fields:
                        if k.startswith('gt_') or k.endswith('_error_deg') or k=='alignment_delta_s':
                            if k in reference:row[k]=reference[k]
                for source in ('model','display','gt'):
                    xyz=row.get(source+'_wrist_xyz_m')
                    for i,a in enumerate('xyz'):row[source+'_wrist_'+a+'_m']=None if xyz is None else xyz[i]
                writer.writerow(row)
        self._manifest('stopped' if exit_code==0 else 'failed',exit_code)
