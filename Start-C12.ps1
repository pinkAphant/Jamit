#Requires -Version 7.0
[CmdletBinding()]
param([switch]$CheckOnly, [switch]$Preflight)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$entry = Join-Path $root 'conversion/fireworks_c12.py'
$work = Join-Path $root 'exports/catalog/fw-glm'
$py = Join-Path $work 'env/Scripts/python.exe'
$uv = (Get-Command uv -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
function Invoke-C12Command([string]$Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "C12 command failed with exit code $LASTEXITCODE" }
}
Push-Location $root
$previous = $env:FIREWORKS_API_KEY
try {
    Invoke-C12Command 'python' @('-X','utf8',$entry,'check')
    if ($CheckOnly) { return }
    $secret = $previous
    if (!$secret) { $secret = [Environment]::GetEnvironmentVariable('FIREWORKS_API_KEY','User') }
    if ([string]::IsNullOrWhiteSpace($secret)) { throw 'FIREWORKS_API_KEY is missing in this PowerShell session.' }
    $env:FIREWORKS_API_KEY = $secret.Trim()
    Invoke-C12Command 'python' @('-X','utf8',$entry,'auth')
    # Dependency setup does not need an account credential.
    Remove-Item Env:FIREWORKS_API_KEY -ErrorAction SilentlyContinue
    if (!(Test-Path -LiteralPath $py)) {
        Invoke-C12Command $uv @('venv','--python','3.12',"$work/env")
    }
    $rev = '31ac78c5da08eeeff5c67f6911cc799b8845b539'
    $package = "fireworks-training-cookbook @ git+https://github.com/fw-ai-external/cookbook.git@$rev#subdirectory=training"
    $marker = Join-Path $work "env/ready-$rev-1.2.49"
    if (!(Test-Path -LiteralPath $marker)) {
        Invoke-C12Command $uv @('pip','install','--python',$py,'fireworks-ai==1.2.49',$package)
        New-Item -ItemType File -Path $marker | Out-Null
    }
    $env:FIREWORKS_API_KEY = $secret.Trim()
    $mode = if ($Preflight) { 'preflight' } else { 'launch' }
    Invoke-C12Command $py @('-X','utf8','-u',$entry,$mode)
} finally {
    $env:FIREWORKS_API_KEY = $previous
    $secret = $null
    Pop-Location
}
