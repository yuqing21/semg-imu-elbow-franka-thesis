import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from control_target import ElbowControlTarget

def test_step_and_return():
    f=ElbowControlTarget(); f.update(0,90)
    previous=0.; oldv=0.
    for i in range(1,401):
        angle=f.update(i*.025,90 if i<200 else 0)
        assert angle>=0
        assert abs(angle-previous)<=60*.025+1e-9
        assert abs(f.velocity-oldv)<=180*.025+1e-8
        previous=angle; oldv=f.velocity
    assert f.angle<.1

def test_gap_does_not_jump():
    f=ElbowControlTarget(); f.update(0,90)
    assert f.update(30,90)<=6

def test_negative_target():
    f=ElbowControlTarget(); f.update(0,-30)
    assert f.update(.025,-30)==0
