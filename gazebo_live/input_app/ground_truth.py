"""Time pairing only; reference never feeds model inference or calibration."""
from collections import deque
import math


class GroundTruthMatcher:
    def __init__(self, tolerance_s=.075):
        self.samples = deque(maxlen=300)
        self.tolerance_s = tolerance_s

    def add(self, sample):
        t = sample.get('timestamp_s')
        if not isinstance(t, (int,float)) or not math.isfinite(t):
            return
        if self.samples and t <= self.samples[-1]['timestamp_s']:
            return
        self.samples.append(dict(sample))

    def compare(self, timestamp, model, displayed=None):
        out = {'event':'gt_comparison', 'timestamp_s':timestamp,
               'model_shoulder_deg':model.get('shoulder_deg'), 'model_elbow_deg':model.get('elbow_deg'),
               'display_shoulder_deg':None if displayed is None else displayed.get('shoulder_deg'),
               'display_elbow_deg':None if displayed is None else displayed.get('elbow_deg'),
               'valid':False, 'reason':'no_reference'}
        if not self.samples:
            return out
        # Include invalid samples: never bridge occlusion by choosing an older good frame.
        sample = min(self.samples,key=lambda s:abs(s['timestamp_s']-timestamp))
        dt = sample['timestamp_s']-timestamp
        out.update(gt_timestamp_s=sample['timestamp_s'],alignment_delta_s=dt,
                   reference=sample.get('reference'),gt_quality_reason=sample.get('quality_reason'))
        if abs(dt)>self.tolerance_s:
            out['reason']='reference_time_mismatch'
            return out
        if not sample.get('valid') or any(not isinstance(sample.get(k),(int,float)) or not math.isfinite(sample[k]) for k in ('shoulder_deg','elbow_deg')):
            out['reason']='reference_invalid'
            return out
        out.update(reference_valid=True,gt_shoulder_deg=sample['shoulder_deg'],gt_elbow_deg=sample['elbow_deg'],gt_wrist_xyz_m=sample.get('wrist_rel_xyz_m'))
        if not model.get('valid') or any(not isinstance(model.get(k),(int,float)) or not math.isfinite(model[k]) for k in ('shoulder_deg','elbow_deg')):
            out['reason']='model_invalid'
            return out
        out.update(valid=True,reason='ok',gt_shoulder_deg=sample['shoulder_deg'],gt_elbow_deg=sample['elbow_deg'])
        for joint in ('shoulder','elbow'):
            out['model_'+joint+'_error_deg']=model[joint+'_deg']-sample[joint+'_deg']
            value=None if displayed is None else displayed.get(joint+'_deg')
            out['display_'+joint+'_error_deg']=value-sample[joint+'_deg'] if isinstance(value,(int,float)) and math.isfinite(value) else None
        return out
