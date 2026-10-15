from collections import deque
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.decoder import Decoder
from runtime.preprocess import FrameBuilder

def fake_decoder():
    d=Decoder.__new__(Decoder)
    d.features=['x']; d.window=200; d.warmup=12; d.reset()
    for i in range(200): d.ingest(i*.025,[1.],True)
    return d

def test_short_gap_keeps_history_but_rejects_prediction():
    d=fake_decoder()
    for i in range(4):
        r=d.ingest(5+i*.025,[1.],False)
        assert not r['valid'] and r['reason']=='short_input_gap_hold'
        assert len(d.history)==200
    assert d.ingest(5.1,[1.],True) is None
    assert len(d.history)==200 and sum(d.imputed_history)==4

def test_long_gap_resets():
    d=fake_decoder()
    for i in range(5): r=d.ingest(5+i*.025,[1.],False)
    assert r['reason']=='missing_or_stale_input' and len(d.history)==0

def test_stationary_packets_remain_fresh():
    b=FrameBuilder(0)
    for i in range(1,250):
        t=i*.025
        b.add('emg',t,[1,1,1,1]); b.add('imu',t,[0,0,9.80665,0,0,0])
        assert b.emit(t)[2]
        assert b.last_quality['imu_valid']
