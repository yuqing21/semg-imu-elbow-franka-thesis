$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path $PSScriptRoot -Parent
Set-Location $ProjectRoot
$Python = ".\NNtrain\.venv\Scripts\python.exe"
$env:PYTHONNOUSERSITE = "1"
$RecorderBuildUserBase = Join-Path $ProjectRoot ".pyinstaller-userbase"
New-Item -ItemType Directory -Force -Path $RecorderBuildUserBase | Out-Null
$env:PYTHONUSERBASE = $RecorderBuildUserBase

& $Python -m pip show pyinstaller *> $null
if ($LASTEXITCODE -ne 0) {
    throw "NNtrain环境尚未安装PyInstaller。请先执行：$Python -m pip install pyinstaller"
}

& $Python -m PyInstaller `
    --noconfirm `
    --clean `
    --onedir `
    --windowed `
    --name SinglePerson3DRecorder `
    single_person_3d_recorder\launcher.py

if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller打包失败，未生成可执行程序。"
}

Copy-Item `
    -LiteralPath "$PSScriptRoot\config.hardware.yaml" `
    -Destination "$ProjectRoot\dist\SinglePerson3DRecorder\config.yaml" `
    -Force

Write-Host "完成：$ProjectRoot\dist\SinglePerson3DRecorder\SinglePerson3DRecorder.exe"
