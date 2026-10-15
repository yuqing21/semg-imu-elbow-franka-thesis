from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
from dynamic_reference import select_dynamic_ninety


def sample(t,m=60,gt=90,valid=True,shoulder=0,dt=0):
    return dict(timestamp_s=t,model_elbow_deg=m,gt_elbow_deg=gt,gt_shoulder_deg=shoulder,valid=valid,alignment_delta_s=dt)


def test_select_camera_confirmed_dynamic_peak_not_later_decay():
    rows=[sample(i*.05,m) for i,m in enumerate([45,58,60,61,60,40,30])]
    a,e=select_dynamic_ninety(rows)
    assert a.model_deg==61
    assert a.count==1 and a.span_s==0
    assert len(e['selected_frames'])==1


@pytest.mark.parametrize('rows',[
    [sample(i*.05,gt=60) for i in range(5)],
    [sample(i*.05,dt=.1) for i in range(5)],
    [sample(i*.05,shoulder=30) for i in range(5)],
    [sample(0,valid=False)],
    [sample(0,m=float('nan'))],
])
def test_reject_unconfirmed_spike_missing_misaligned_reference(rows):
    with pytest.raises(ValueError):select_dynamic_ninety(rows)


def test_single_valid_frame_accepted_and_non_gt_peak_excluded():
    a,e=select_dynamic_ninety([sample(0,200,gt=60),sample(.2,50)])
    assert a.model_deg==50 and a.count==1
    assert e['method']=='camera_confirmed_dynamic_single_frame_max'


def test_single_frame_model_spike_is_selected_as_requested():
    a,_=select_dynamic_ninety([sample(0,60),sample(.05,150),sample(.1,60)])
    assert a.model_deg==150
