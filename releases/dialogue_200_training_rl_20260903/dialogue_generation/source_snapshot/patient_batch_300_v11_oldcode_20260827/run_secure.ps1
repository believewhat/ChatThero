param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('status', 'run')]
    [string]$Mode,
    [string[]]$Patient = @(),
    [ValidateRange(1, 30)]
    [int]$Workers = 30
)

$ErrorActionPreference = 'Stop'
$scriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$workspace = [IO.Path]::GetFullPath((Join-Path $scriptRoot '..\..\..\..'))
$python = Join-Path $workspace 'work\runtime_v64_local_20260808\Scripts\python.exe'
$entry = Join-Path $scriptRoot 'run_batch.py'

if ($Mode -eq 'status') {
    & $python '-I' '-B' $entry 'status'
    exit $LASTEXITCODE
}

$secret = Join-Path $env:LOCALAPPDATA 'CodexSecrets\openai_api_key_v3_2.dpapi'
if (-not (Test-Path -LiteralPath $secret -PathType Leaf)) {
    throw 'Dedicated credential missing.'
}

Remove-Item Env:OPENAI_API_KEY -ErrorAction SilentlyContinue
$encrypted = (Get-Content -LiteralPath $secret -Raw).Trim()
$secure = ConvertTo-SecureString $encrypted
$encrypted = $null
$pointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
try {
    $plain = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($pointer)
    if ([string]::IsNullOrWhiteSpace($plain)) {
        throw 'Credential decrypted to an empty value.'
    }
    $env:OPENAI_API_KEY = $plain
    $arguments = @('-I', '-B', $entry, 'run', '--workers', $Workers)
    foreach ($id in $Patient) {
        $arguments += @('--patient', $id)
    }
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
