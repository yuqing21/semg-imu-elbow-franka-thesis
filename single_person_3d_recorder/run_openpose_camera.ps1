$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path $PSScriptRoot -Parent
$Python = Join-Path $ProjectRoot "NNtrain\.venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Project Python environment not found: $Python"
}

Push-Location $ProjectRoot
try {
    & $Python -m single_person_3d_recorder.openpose_realsense_preview
}
finally {
    Pop-Location
}
