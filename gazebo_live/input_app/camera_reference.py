"""Camera start-relative reference. Original geometry and samples stay intact."""
from dataclasses import dataclass,asdict
import math
import statistics


def finite(value):return type(value) in (int,float) and math.isfinite(value)


@dataclass(frozen=True)
class CameraStartReference:
    shoulder_deg:float
    elbow_deg:float
    sample_count:int
    start_s:float
    end_s:float
    shoulder_spread_deg:float
    elbow_spread_deg:float

    def as_record(self):
        return dict(schema='camera-start-relative/v1',**asdict(self),
                    definition='current_camera_angle - stationary_start_camera_angle',
                    anatomical_angle_accuracy_verified=False)


def capture_start_reference(samples,start_s,now_s,*,min_samples=12,max_gap=.15,max_age=.5):
    """Use a fresh, consecutive stationary suffix, never bridge invalid frames."""
    run=[]
    for sample in samples:
        timestamp=sample.get('timestamp_s')
        if not finite(timestamp) or timestamp<max(start_s,now_s-2.5) or timestamp>now_s:continue
        if not sample.get('valid') or any(not finite(sample.get(k)) for k in ('shoulder_deg','elbow_deg')):
            run=[];continue
        if run and not 0<timestamp-run[-1]['timestamp_s']<=max_gap:run=[]
        run.append(sample)
    if len(run)<min_samples or now_s-run[-1]['timestamp_s']>max_age or run[-1]['timestamp_s']-run[0]['timestamp_s']<1.:
        return None
    angles=[]
    for key in ('shoulder_deg','elbow_deg'):
        values=sorted(sample[key] for sample in run)
        spread=values[int(.9*(len(values)-1))]-values[int(.1*(len(values)-1))]
        if spread>6.:return None
        angles.append((float(statistics.median(values)),float(spread)))
    return CameraStartReference(angles[0][0],angles[1][0],len(run),run[0]['timestamp_s'],
                               run[-1]['timestamp_s'],angles[0][1],angles[1][1])


def capture_display_start_reference(samples, pose_confirmed_s, pose_end_s):
    """A display baseline from the confirmed 0° hold, even on a slower camera."""
    return capture_start_reference(samples, pose_confirmed_s, pose_end_s,
                                   min_samples=4, max_gap=1., max_age=.8)


def relative_comparison(record,reference):
    out=dict(record)
    if reference is None:return out
    out.update(camera_zero_shoulder_deg=reference.shoulder_deg,camera_zero_elbow_deg=reference.elbow_deg,
               camera_reference_basis='camera_start_relative',anatomical_angle_accuracy_verified=False)
    for joint in ('shoulder','elbow'):
        original=out.get('gt_'+joint+'_deg')
        out['gt_'+joint+'_relative_deg']=(original-getattr(reference,joint+'_deg')) if finite(original) else None
    selected=out.get('selected_elbow_deg');relative=out.get('gt_elbow_relative_deg')
    out['mapped_minus_camera_relative_deg']=selected-relative if finite(selected) and finite(relative) else None
    return out
