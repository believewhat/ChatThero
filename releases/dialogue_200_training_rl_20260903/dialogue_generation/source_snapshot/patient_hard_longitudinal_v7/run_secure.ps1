$ErrorActionPreference = 'Stop'
$scriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$workspace = [IO.Path]::GetFullPath((Join-Path $scriptRoot '..\..\..\..'))
$python = Join-Path $workspace 'work\runtime_v64_local_20260808\Scripts\python.exe'
$generator = Join-Path $scriptRoot 'generate_visits_1_2.py'
$secret = Join-Path $env:LOCALAPPDATA 'CodexSecrets\openai_api_key_v3_2.dpapi'
if (-not (Test-Path -LiteralPath $secret -PathType Leaf)) { throw 'Dedicated credential missing.' }
Remove-Item Env:OPENAI_API_KEY -ErrorAction SilentlyContinue
$encrypted = (Get-Content -LiteralPath $secret -Raw).Trim()
$secure = ConvertTo-SecureString $encrypted
$encrypted = $null
$pointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
try {
    $plain = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($pointer)
    if ([string]::IsNullOrWhiteSpace($plain)) { throw 'Credential decrypted to an empty value.' }
    $env:OPENAI_API_KEY = $plain
    & $python -I -B $generator
    exit $LASTEXITCODE
} finally {
    Remove-Item Env:OPENAI_API_KEY -ErrorAction SilentlyContinue
    if ($null -ne $pointer) { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($pointer) }
    $plain = $null
    $secure = $null
}
