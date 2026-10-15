import csv
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
from session_log import SessionLog


def frame(t,i=0):
    return dict(timestamp_s=t,frame_index=i,input_valid=True,
        result=dict(valid=True,shoulder_deg=20,elbow_deg=50,wrist_rel_xyz_m=[.1,.2,.3],buffer_frames=200),
        features={'emg_1':337},imu_orientation_wxyz=[1,0,0,0])


def test_segments_csv_missing_is_blank_and_sources_separate(tmp_path):
    output=tmp_path/'session.jsonl'
    logger=SessionLog(output,{'mode':'LIVE'})
    logger.frame(frame(9),None,'capture_zero',0)
    logger.begin_segment('elbow_flexion_down',10)
    logger.frame(frame(10,1),dict(shoulder_deg=0,elbow_deg=90,wrist_rel_xyz_m=[0,.23,-.27]),'running',1)
    logger.comparison(dict(timestamp_s=10,valid=True,reference_valid=True,reason='ok',gt_elbow_deg=89,
        gt_shoulder_deg=1,gt_wrist_xyz_m=[.01,.22,-.28],model_elbow_error_deg=-39,display_elbow_error_deg=1))
    logger.mark_stage('return',10.2)
    logger.frame(frame(10.3,2),None,'running',1)
    logger.end_segment(10.5)
    logger.begin_segment('circle_xyz',11)
    logger.frame(frame(11,3),None,'running',1)
    logger.close(12)
    rows=list(csv.DictReader(output.with_suffix('.offline.csv').open(encoding='utf-8-sig')))
    assert len(rows)==4
    assert rows[0]['segment_id']=='' and rows[0]['gt_elbow_deg']==''
    assert rows[1]['model_elbow_deg']=='50' and rows[1]['display_elbow_deg']=='90' and rows[1]['gt_elbow_deg']=='89'
    assert rows[1]['gt_wrist_x_m']=='0.01'
    assert rows[2]['motion_stage']=='return' and rows[2]['display_elbow_deg']==''
    assert rows[3]['action']=='circle_xyz' and rows[3]['segment_time_s']=='0'
    manifest=json.loads(logger.manifest_path.read_text())
    assert manifest['trajectory_ready'] is False and manifest['joint_mapping']=={}
    assert manifest['segments'][0]['end_s']==10.5 and manifest['segments'][1]['end_s']==12
    assert manifest['model_output_frames']==4
    with pytest.raises(FileExistsError):SessionLog(output,{})


def test_invalid_numbers_never_written_as_nan_and_reference_not_model_valid(tmp_path):
    output=tmp_path/'bad.jsonl'; logger=SessionLog(output,{})
    record=frame(10);record['result']['elbow_deg']=float('nan');record['result']['valid']=False
    logger.frame(record,None,'running',0)
    logger.comparison(dict(timestamp_s=10,valid=False,reference_valid=True,reason='model_invalid',gt_elbow_deg=90))
    logger.close(11,2)
    rows=list(csv.DictReader(output.with_suffix('.offline.csv').open(encoding='utf-8-sig')))
    assert rows[0]['model_elbow_deg']=='' and rows[0]['gt_elbow_deg']=='90' and rows[0]['gt_valid']=='True'
    assert json.loads(logger.manifest_path.read_text())['status']=='failed'
