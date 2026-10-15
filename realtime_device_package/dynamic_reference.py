"""Disclosed dynamic peak selected ONLY within camera-confirmed 90-degree poses."""
import math
from elbow_calibration import CalibrationAnchor


def select_dynamic_ninety(records):
    eligible = [r for r in records if r.get('valid')
        and all(isinstance(r.get(k),(int,float)) and math.isfinite(r[k]) for k in ('timestamp_s','model_elbow_deg','gt_elbow_deg','gt_shoulder_deg'))
        and 85 <= r.get('gt_elbow_deg', -999) <= 95
        and 0 <= r.get('gt_shoulder_deg',999) <= 10
        and abs(r.get('alignment_delta_s',0)) <= .075]
    if not eligible:
        raise ValueError('未找到相机确认85～95°的有效输出；请检查遮挡、延迟和完整历史后重新屈肘')
    selected=max(eligible,key=lambda r:r['model_elbow_deg'])
    peak=selected['model_elbow_deg']
    anchor=CalibrationAnchor(peak,1,0.,0.,selected['timestamp_s'])
    evidence={'method':'camera_confirmed_dynamic_single_frame_max',
        'gt_elbow_band_deg':[85,95],'gt_shoulder_max_deg':10,
        'eligible_frame_count':len(eligible),
        'selected_frames':[selected],'selected_model_deg':peak,
        'single_frame_reference':True,
        'limitation':'Single-frame maximum may be a model spike. Display calibration only; does not prevent hold-angle decay.'}
    return anchor,evidence
