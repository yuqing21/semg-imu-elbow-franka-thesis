"""Portable source/tests/checksums verification; no ROS/Gazebo/hardware required."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET

root=Path(__file__).resolve().parents[1]
pkg=root/'src/semg_gazebo_realtime'
for p in root.rglob('*.py'):
    if any(part in ('.venv','.venv-camera','build','install','log') for part in p.parts):continue
    ast.parse(p.read_text(encoding='utf-8'),filename=str(p))
ET.parse(pkg/'package.xml')
ET.parse(pkg/'config/empty.world')
sys.path.insert(0,str(pkg))
result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover(str(pkg/'tests')))
if not result.wasSuccessful():raise SystemExit(1)
report=dict(portable_tests=result.testsRun,passed=True,python=sys.version,
            scope='Windows portable core tests, real local loopback UDP, source syntax, XML; no Ubuntu/ROS2/Gazebo/sensor execution',
            fusion_weight_sha256=hashlib.sha256((root/'input_app/weights/fusion/model.pt').read_bytes()).hexdigest())
(root/'verification').mkdir(exist_ok=True)
(root/'verification/portable_tests.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
