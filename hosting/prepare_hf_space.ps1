# Builds a folder ready to push to a Hugging Face Space (Docker SDK). See HOSTING.md.
# Usage (from the repository root):  powershell -File hosting\prepare_hf_space.ps1 -Out ..\forgeai-space
param([string]$Out = "..\forgeai-space")
$ErrorActionPreference = "Stop"
$zip = Join-Path $env:TEMP "forgeai-space.zip"
git archive --format=zip -o $zip HEAD            # committed files only: no .venv, cache or scratch runs
if (Test-Path $Out) { Remove-Item -Recurse -Force $Out }
Expand-Archive -Path $zip -DestinationPath $Out
Copy-Item hosting\huggingface\README.md (Join-Path $Out "README.md") -Force   # Space card (front matter)
Remove-Item $zip
Write-Host "Space folder ready: $((Resolve-Path $Out).Path)"
