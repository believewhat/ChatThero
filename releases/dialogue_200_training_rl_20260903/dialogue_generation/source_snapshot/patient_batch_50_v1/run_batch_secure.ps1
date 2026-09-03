param(
  [Parameter(Mandatory = $true)][ValidateSet('plan', 'status', 'run')][string]$Command,
  [Parameter(Mandatory = $true)][string]$Manifest,
  [Parameter(Mandatory = $true)][string]$OutputRoot,
  [ValidateRange(1, 10)][int]$MaxConcurrency = 10,
  [double]$TimeoutSeconds = 900
)

$ErrorActionPreference = 'Stop'
$scriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$workspace = [IO.Path]::GetFullPath((Join-Path $scriptRoot '..\..\..\..'))
$python = Join-Path $workspace 'work\runtime_v64_local_20260808\Scripts\python.exe'
$scheduler = Join-Path $scriptRoot 'scheduler.py'
$secret = Join-Path $env:LOCALAPPDATA 'CodexSecrets\openai_api_key.dpapi'
$resolvedManifest = [IO.Path]::GetFullPath($(if ([IO.Path]::IsPathRooted($Manifest)) {
  $Manifest
} else {
  Join-Path $workspace $Manifest
}))
$resolvedOutput = [IO.Path]::GetFullPath($(if ([IO.Path]::IsPathRooted($OutputRoot)) {
  $OutputRoot
} else {
  Join-Path $workspace $OutputRoot
}))

foreach ($required in @($python, $scheduler, $resolvedManifest)) {
  if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
    throw "Missing dependency: $required"
  }
}

$arguments = @(
  $scheduler, $Command,
  '--workspace-root', $workspace,
  '--manifest', $resolvedManifest,
  '--output-root', $resolvedOutput,
  '--max-concurrency', $MaxConcurrency,
  '--timeout', $TimeoutSeconds
)

if ($Command -ne 'run') {
  & $python @arguments
  exit $LASTEXITCODE
}
if (-not (Test-Path -LiteralPath $secret -PathType Leaf)) {
  throw "Missing dependency: $secret"
}

$encrypted = (Get-Content -LiteralPath $secret -Raw).Trim()
$secure = ConvertTo-SecureString $encrypted
$encrypted = $null
$pointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
try {
  $plain = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($pointer)
  if ([string]::IsNullOrWhiteSpace($plain)) {
    throw 'Decrypted API key is empty.'
  }
  $env:OPENAI_API_KEY = $plain
  & $python @arguments
  exit $LASTEXITCODE
} finally {
  Remove-Item Env:OPENAI_API_KEY -ErrorAction SilentlyContinue
  if ($null -ne $pointer) {
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($pointer)
  }
  $plain = $null
  $secure = $null
}
