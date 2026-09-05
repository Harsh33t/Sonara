#!/usr/bin/env pwsh
# PowerShell shim so `make` targets work without installing GNU make.
#   .\make.ps1 doctor
#   .\make.ps1 test
#   .\make.ps1 demo-degrade -Args "input.wav"
param(
    [Parameter(Position = 0)][string]$Target = "help",
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Args
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

switch ($Target) {
    "help" {
        Write-Host "doctor        - environment report (CUDA, ffmpeg codecs, disk)"
        Write-Host "setup         - create venv and install deps"
        Write-Host "test          - run pytest"
        Write-Host "lint          - ruff check"
        Write-Host "train         - train the spoof detector (phase 2)"
        Write-Host "serve         - run the FastAPI server (phase 5)"
        Write-Host "tunnel        - create public HTTPS tunnel for mobile calls on any network"
        Write-Host "demo-degrade  - before/after codec degradation demo (phase 1)"
    }
    "doctor"       { uv run python scripts/doctor.py }
    "setup"        { uv sync --extra dev }
    "test"         { uv run pytest @Args }
    "lint"         { uv run ruff check src scripts tests }
    "train"        { uv run python scripts/train.py @Args }
    "serve"        { uv run uvicorn kavach.serving.app:app --host 0.0.0.0 --port 8100 --reload }
    "tunnel"       { & "C:\Program Files (x86)\cloudflared\cloudflared.exe" tunnel --url http://127.0.0.1:8100 }
    "demo-degrade" { uv run python scripts/demo_degrade.py @Args }
    "clean"        { Get-ChildItem -Recurse -Directory -Filter __pycache__ | Remove-Item -Recurse -Force }
    default        { Write-Error "unknown target: $Target" }
}
