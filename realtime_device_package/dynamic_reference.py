"""Disclosed dynamic peak selected ONLY within camera-confirmed 90-degree poses."""
import math
from elbow_calibration import CalibrationAnchor


def select_dynamic_ninety(records,shoulder_field='gt_shoulder_deg',elbow_field='gt_elbow_deg'):
    if shoulder_field not in (None,'gt_shoulder_deg','imu_shoulder_deg'):
        raise ValueError('Unknown upper-arm reference source')
    if elbow_field not in ('gt_elbow_deg','gt_elbow_relative_deg'):
        raise ValueError('Unknown camera elbow reference source')
    required=('timestamp_s','model_elbow_deg',elbow_field)+((shoulder_field,) if shoulder_field else ())
    eligible = [r for r in records if r.get('valid')
        and all(type(r.get(k)) in (int,float) and math.isfinite(r[k]) for k in required)
        and 85 <= r.get(elbow_field, -999) <= 95
        and (shoulder_field is None or abs(r.get(shoulder_field,999)) <= 10)
        and abs(r.get('alignment_delta_s',0)) <= .075]
    if not eligible:
        basis='相对起点' if elbow_field=='gt_elbow_relative_deg' else '原始'
        raise ValueError(f'未找到相机{basis}肘角85～95°的有效输出；请检查遮挡、延迟和完整历史后重新屈肘')
    selected=max(eligible,key=lambda r:r['model_elbow_deg'])
    peak=selected['model_elbow_deg']
    anchor=CalibrationAnchor(peak,1,0.,0.,selected['timestamp_s'])
    evidence={'method':'camera_confirmed_dynamic_single_frame_max',
        'gt_elbow_band_deg':[85,95],'upper_arm_reference_field':shoulder_field,
        'camera_elbow_reference_field':elbow_field,
        'anatomical_angle_accuracy_verified':False,
        'upper_arm_max_deg':10 if shoulder_field else None,
        'upper_arm_policy':'quality_gate' if shoulder_field else 'record_only_fixed_robot_shoulder',
        'eligible_frame_count':len(eligible),
        'selected_frames':[selected],'selected_model_deg':peak,
        'single_frame_reference':True,
        'limitation':'Single-frame maximum may be a model spike. Display calibration only; does not prevent hold-angle decay.'}
    return anchor,evidence
