$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path $PSScriptRoot -Parent
Set-Location $ProjectRoot
$Python = ".\NNtrain\.venv\Scripts\python.exe"

& $Python -m PyInstaller `
    --noconfirm `
    --clean `
    --onedir `
    --windowed `
    --name DepthGroundTruthValidator `
    --paths ".\cali\src" `
    --collect-all "pyrealsense2" `
    --hidden-import "cv2" `
    --exclude-module "torch" `
    --exclude-module "torchvision" `
    --exclude-module "ultralytics" `
    --exclude-module "tensorflow" `
    --exclude-module "mediapipe" `
    --exclude-module "pandas" `
    --exclude-module "matplotlib" `
    --exclude-module "scipy" `
    --exclude-module "pytest" `
    depth_ground_truth_validator\launcher.py

if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller打包失败。"
}

Copy-Item -LiteralPath "$PSScriptRoot\config.yaml" `
    -Destination "$ProjectRoot\dist\DepthGroundTruthValidator\config.yaml" -Force
Write-Host "完成：$ProjectRoot\dist\DepthGroundTruthValidator\DepthGroundTruthValidator.exe"
