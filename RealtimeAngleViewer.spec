# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path

root = Path(SPECPATH) / "realtime_device_package"

a = Analysis(
    [str(root / "realtime_viewer.py")],
    pathex=[str(root)],
    binaries=[],
    datas=[],
    hiddenimports=[],
    hookspath=[],
    runtime_hooks=[],
    excludes=[
        "torch", "numpy", "matplotlib", "cv2", "pandas", "scipy", "sklearn",
        "pytest", "torchvision", "torchaudio", "h5py", "PIL", "IPython",
        "jupyter", "serial", "bleak",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="RealtimeAngleViewer",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    name="RealtimeAngleViewer",
)
