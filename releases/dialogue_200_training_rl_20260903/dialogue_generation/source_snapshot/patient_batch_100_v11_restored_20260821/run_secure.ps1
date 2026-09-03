param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('status', 'run')]
    [string]$Mode,
    [string[]]$Patient = @(),
    [int]$Workers = 50,
    [ValidateSet('all', 'first10', 'new90')]
    [string]$Group = 'all',
    [Nullable[int]]$VisitLimit = $null
)

$ErrorActionPreference = 'Stop'
$scriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$workspace = [IO.Path]::GetFullPath((Join-Path $scriptRoot '..\..\..\..'))
$python = Join-Path $workspace 'work\runtime_v64_local_20260808\Scripts\python.exe'
$entry = Join-Path $scriptRoot 'run_restored_v11.py'

if ($Mode -eq 'status') {
    $arguments = @('-I', '-B', $entry, 'status', '--group', $Group)
    if ($null -ne $VisitLimit) {
        $arguments += @('--visit-limit', [int]$VisitLimit)
    }
    & $python @arguments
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
    $arguments = @('-I', '-B', $entry, 'run', '--workers', $Workers, '--group', $Group)
    if ($null -ne $VisitLimit) {
        $arguments += @('--visit-limit', [int]$VisitLimit)
    }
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
