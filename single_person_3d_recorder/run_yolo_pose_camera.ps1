$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path $PSScriptRoot -Parent
$Python = Join-Path $ProjectRoot "NNtrain\.venv\Scripts\python.exe"
Push-Location $ProjectRoot
try {
    & $Python -m single_person_3d_recorder.yolo_pose_realsense_preview
}
finally {
    Pop-Location
}
