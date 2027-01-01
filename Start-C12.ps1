#Requires -Version 7.0
[CmdletBinding()]
param([switch]$CheckOnly, [switch]$Preflight)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$entry = Join-Path $root 'conversion/fireworks_c12.py'
function Invoke-C12Command([string]$Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "C12 command failed with exit code $LASTEXITCODE" }
}
Push-Location $root
$previous = $env:FIREWORKS_API_KEY
$oldWslEnv = $env:WSLENV
try {
    Invoke-C12Command 'python' @('-I','-X','utf8',$entry,'check')
    if ($CheckOnly) { return }
    $secret = $previous
    if (!$secret) { $secret = [Environment]::GetEnvironmentVariable('FIREWORKS_API_KEY','User') }
    if ([string]::IsNullOrWhiteSpace($secret)) { throw 'FIREWORKS_API_KEY is missing in this PowerShell session.' }
    $env:FIREWORKS_API_KEY = $secret.Trim()
    $forward = @($oldWslEnv -split ':' | Where-Object { $_ -and $_ -notmatch '^FIREWORKS_(API_KEY|ACCOUNT_ID)(/|$)' })
    $env:WSLENV = ($forward + 'FIREWORKS_API_KEY/u' + 'FIREWORKS_ACCOUNT_ID/u') -join ':'
    $mode = if ($Preflight) { 'preflight' } else { 'launch' }
    $linux = @'
set -euo pipefail
cd /mnt/d/Jamit
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
export HF_HOME="/mnt/d/AI/hf_cache"
entry=conversion/fireworks_c12.py
# Isolate imports so Jamit's fireworks.py cannot shadow the Fireworks SDK.
python3 -I -u "$entry" auth
venv="$HOME/.venvs/fw-glm"
py="$venv/bin/python"
rev=31ac78c5da08eeeff5c67f6911cc799b8845b539
marker="$venv/ready-$rev-1.2.49"
(
    unset FIREWORKS_API_KEY
    if [[ ! -x "$py" ]]; then
        mkdir -p "$HOME/.venvs"
        uv venv --python 3.12 "$venv"
    fi
    if [[ ! -f "$marker" ]]; then
        uv pip install --python "$py" --torch-backend cpu 'fireworks-ai==1.2.49' "fireworks-training-cookbook @ git+https://github.com/fw-ai-external/cookbook.git@$rev#subdirectory=training"
        "$py" -I -c 'import resource; from training.recipes import sft_loop'
        touch "$marker"
    fi
)
exec "$py" -I -u "$entry" "$1"
'@
    Invoke-C12Command 'wsl.exe' @('-d','Ubuntu-24.04','--exec','bash','-c',$linux.Replace("`r",""),'fw-glm',$mode)
} finally {
    $env:WSLENV = $oldWslEnv
    $env:FIREWORKS_API_KEY = $previous
    $secret = $null
    Pop-Location
}
