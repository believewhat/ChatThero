param(
    [ValidateSet('Verify', 'Prepare', 'Status', 'Run')]
    [string]$Mode = 'Verify',
    [string[]]$Patient = @()
)

$ErrorActionPreference = 'Stop'
$scriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$workspace = [IO.Path]::GetFullPath((Join-Path $scriptRoot '..\..\..\..'))
$python = Join-Path $workspace 'work\runtime_v64_local_20260808\Scripts\python.exe'
$entry = Join-Path $scriptRoot 'longitudinal_v10.py'
$secret = Join-Path $env:LOCALAPPDATA 'CodexSecrets\openai_api_key_v3_2.dpapi'

if ($Mode -eq 'Verify') {
    & $python -I -B -c "import ast,pathlib; ast.parse(pathlib.Path(r'$entry').read_text(encoding='utf-8')); print('VERIFY_OK')"
    exit $LASTEXITCODE
}
if ($Mode -eq 'Prepare' -or $Mode -eq 'Status') {
    & $python -I -B $entry $Mode.ToLowerInvariant()
    exit $LASTEXITCODE
}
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
    $arguments = @('-I', '-B', $entry, 'run')
    foreach ($id in $Patient) { $arguments += @('--patient', $id) }
    & $python @arguments
    exit $LASTEXITCODE
} finally {
    Remove-Item Env:OPENAI_API_KEY -ErrorAction SilentlyContinue
    if ($null -ne $pointer) { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($pointer) }
    $plain = $null
    $secure = $null
}
