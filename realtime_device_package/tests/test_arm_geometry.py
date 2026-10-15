import math
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from arm_geometry import arm_points
from runtime.hardware import FrameParser


def test_sideways_motion_and_segment_lengths():
    q=(math.cos(math.pi/4),0,math.sin(math.pi/4),0)
    elbow,wrist=arm_points((1,0,0,0),q,40)
    assert abs(elbow[0])>.26
    assert abs(math.sqrt(sum(v*v for v in elbow))-.27)<1e-9
    assert abs(math.sqrt(sum((wrist[i]-elbow[i])**2 for i in range(3)))-.23)<1e-9


def test_neutral_is_down_and_quaternion_sign_is_equivalent():
    e,w=arm_points((1,0,0,0),(-1,0,0,0),0)
    assert e==(0.,0.,-.27)
    assert abs(w[2]+.5)<1e-9


def test_fragmented_register_response():
    parser=FrameParser()
    packet=bytes((0x55,0x71,0x51,0))+bytes(16)
    assert parser.feed(packet[:7])==[]
    assert parser.feed(packet[7:])==[packet]
