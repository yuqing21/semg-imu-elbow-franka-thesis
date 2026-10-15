$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
& .\NNtrain\.venv\Scripts\python.exe -m single_person_3d_recorder.app --demo
