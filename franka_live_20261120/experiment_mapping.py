"""Explicit per-experiment angle sources. Does not change model outputs."""
from dataclasses import dataclass
import math

SINGLE='single_elbow'
COMBINED='shoulder_elbow'
DIRECT='direct'
RELATIVE='zero_relative'


def number(value):
    if type(value) not in (int,float) or not math.isfinite(value):
        raise ValueError('映射输入或本次0°参考无效')
    return float(value)


@dataclass(frozen=True)
class ExperimentMapping:
    mode: str = SINGLE
    combined_zero: str = DIRECT

    def __post_init__(self):
        if self.mode not in (SINGLE,COMBINED) or self.combined_zero not in (DIRECT,RELATIVE):
            raise ValueError('Unknown experiment mapping')

    @property
    def identity(self):
        return 'single_display' if self.mode==SINGLE else 'combined_model_'+self.combined_zero

    @property
    def formula(self):
        if self.mode==SINGLE:return 'elbow_target_deg = filtered_two_point_display_elbow_deg'
        if self.combined_zero==DIRECT:return 'elbow_target_deg = model_elbow_deg; no offset or gain'
        return 'elbow_target_deg = max(0, model_elbow_deg - this_session_zero_model_deg); gain=1'

    def describe(self):
        return dict(experiment_mode=self.mode,mapping_id=self.identity,mapping_formula=self.formula,
                    combined_zero_policy=self.combined_zero if self.mode==COMBINED else 'two_point',
                    mapping_source='display' if self.mode==SINGLE else 'model_raw')

    def apply(self,record,zero_model_deg):
        out=self.describe()
        out.update(mapping_valid=False,mapping_elbow_deg=None,mapping_shoulder_deg=None,
                   mapping_zero_model_deg=zero_model_deg)
        if record.get('valid') is not True:return out
        try:
            shoulder=number(record.get('filtered_shoulder_deg'));zero=number(zero_model_deg)
            raw=number(record.get('model_elbow_deg'))
            if self.mode==SINGLE:elbow=number(record.get('filtered_elbow_deg'))
            elif self.combined_zero==DIRECT:elbow=raw
            else:elbow=max(0.,raw-zero)
        except ValueError as exc:
            out['mapping_reason']=str(exc);return out
        out.update(mapping_valid=True,mapping_elbow_deg=elbow,mapping_shoulder_deg=0. if self.mode==SINGLE else shoulder,
                   human_shoulder_deg=shoulder,
                   shoulder_control_policy='fixed_robot_zero' if self.mode==SINGLE else 'imu_increment',
                   mapping_zero_model_deg=zero,mapping_reason='ok')
        return out


class MappingComparison:
    """Preserve original GT matching while adding selected-mapping errors."""
    def __init__(self,base,cache):self.base=base;self.cache=cache;self.last=None;self.camera_zero=None
    @property
    def samples(self):return self.base.samples
    def add(self,sample):return self.base.add(sample)
    def compare(self,timestamp,model,displayed=None):
        out=self.base.compare(timestamp,model,displayed)
        mapped=self.cache.get(timestamp)
        out.update(selected_elbow_deg=None,selected_elbow_error_deg=None)
        if mapped:
            upper=mapped.get('raw_shoulder_deg')
            out['imu_shoulder_deg']=upper if type(upper) in (int,float) and math.isfinite(upper) else None
            for key in ('experiment_mode','mapping_id','mapping_formula','mapping_zero_model_deg','mapping_reference_mode'):
                out[key]=mapped.get(key)
            value=mapped.get('mapping_elbow_deg')
            if mapped.get('mapping_valid') and type(value) in (float,int) and math.isfinite(value):
                out['selected_elbow_deg']=value
                if out.get('valid'):out['selected_elbow_error_deg']=value-out['gt_elbow_deg']
        if self.camera_zero is not None:
            from camera_reference import relative_comparison
            out=relative_comparison(out,self.camera_zero)
        self.last=out
        return out
