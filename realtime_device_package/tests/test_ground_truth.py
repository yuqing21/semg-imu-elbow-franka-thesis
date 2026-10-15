from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ground_truth import GroundTruthMatcher


def sample(t,valid=True):
    return dict(timestamp_s=t,valid=valid,shoulder_deg=20,elbow_deg=90,quality_reason='ok')


def test_raw_display_separate_and_input_unchanged():
    gt=GroundTruthMatcher();gt.add(sample(10.025))
    model=dict(valid=True,shoulder_deg=25,elbow_deg=50)
    record=gt.compare(10,model,dict(shoulder_deg=22,elbow_deg=88))
    assert record['valid']
    assert record['model_elbow_error_deg']==-40
    assert record['display_elbow_error_deg']==-2
    assert model['elbow_deg']==50


def test_no_bridge_over_invalid_reference():
    gt=GroundTruthMatcher();gt.add(sample(10));gt.add(sample(10.03,False))
    assert gt.compare(10.03,dict(valid=True,shoulder_deg=20,elbow_deg=90))['reason']=='reference_invalid'


def test_stale_nonfinite_missing_and_model_invalid():
    gt=GroundTruthMatcher()
    assert not gt.compare(10,{})['valid']
    gt.add(sample(10))
    assert gt.compare(11,{})['reason']=='reference_time_mismatch'
    assert gt.compare(10,dict(valid=False))['reason']=='model_invalid'
    bad=sample(10.025);bad['elbow_deg']=float('nan');gt.add(bad)
    assert not gt.compare(10.025,dict(valid=True,shoulder_deg=20,elbow_deg=90))['valid']


def test_monotonic_bounded_reference_and_missing_display():
    gt=GroundTruthMatcher()
    for i in range(400):gt.add(sample(i/30))
    assert len(gt.samples)==300
    gt.add(sample(0));assert len(gt.samples)==300
    record=gt.compare(399/30,dict(valid=True,shoulder_deg=20,elbow_deg=90))
    assert record['valid'] and record['display_elbow_error_deg'] is None
