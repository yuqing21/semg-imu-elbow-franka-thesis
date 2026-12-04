from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
from runtime.decoder import Decoder, FEATURES
from elbow_calibration import summarize_anchor


def decoder():
    d=Decoder.__new__(Decoder)
    d.features=FEATURES
    d.window=200
    d.warmup=12
    d.smooth_ms=0
    d.model_name='fusion'
    d.reset()
    def predict(raw):
        a=np.zeros((len(raw),5));a[:,1]=raw[:,0]
        return a,np.zeros_like(a)
    d.predict_sequence=predict
    return d


def test_batched_inference_preserves_every_input_and_full_context():
    d=decoder()
    calls=[]
    old=d.predict_sequence
    d.predict_sequence=lambda x:(calls.append(x.copy()) or old(x))
    for i in range(0,240,3):
        result=d.push_batch([(j*.025,np.full(10,j),True) for j in range(i,i+3)])
    assert result['buffer_frames']==200
    assert result['elbow_deg']==239
    assert np.asarray(d.history)[:,0].tolist()==list(range(40,240))
    assert len(calls)<240
    assert all(len(x)<=200 for x in calls)


def test_short_invalid_gap_inside_batch_is_marked_in_history():
    d=decoder()
    d.push_batch([(j*.025,np.zeros(10),True) for j in range(200)])
    result=d.push_batch([(5.,np.zeros(10),False),(5.025,np.ones(10),True)])
    assert result['valid'] and result['buffer_frames']==200
    assert result['history_held_frames']==1


def test_long_invalid_gap_inside_batch_resets_history():
    d=decoder()
    d.push_batch([(j*.025,np.zeros(10),True) for j in range(200)])
    result=d.push_batch([(5.+j*.025,np.zeros(10),False) for j in range(5)]
                        + [(5.125,np.ones(10),True)])
    assert not result['valid'] and result['buffer_frames']==1


def test_output_gap_is_not_input_gap_but_real_grid_gap_still_resets():
    d=decoder()
    d.push_batch([(j*.025,np.zeros(10),True) for j in range(200)])
    result=d.push_batch([(j*.025,np.zeros(10),True) for j in range(200,204)])
    assert result['valid'] and result['buffer_frames']==200
    result=d.push_batch([(5.2,np.zeros(10),True)])
    assert not result['valid'] and result['reason']=='timing_gap_reset'


def test_twenty_hz_calibration_accepts_stable_outputs_without_lowering_spread_gate():
    samples=[(i*.05,40.) for i in range(31)]
    assert summarize_anchor(samples,min_samples=20,min_duration_s=1.5,max_gap_s=.1).count==31
    with pytest.raises(ValueError,match='不稳定'):
        summarize_anchor([(t,30 if i%2 else 50) for i,(t,_) in enumerate(samples)],min_samples=20,min_duration_s=1.5,max_gap_s=.1)
