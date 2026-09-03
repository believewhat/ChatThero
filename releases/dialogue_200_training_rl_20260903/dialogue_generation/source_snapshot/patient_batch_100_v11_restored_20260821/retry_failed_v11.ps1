param(
    [int]$Workers = 20
)

$ErrorActionPreference = 'Stop'
$scriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$workspace = [IO.Path]::GetFullPath((Join-Path $scriptRoot '..\..\..\..'))
$failurePath = Join-Path $workspace 'work\patient_batch_90_v11_rephrase_group_02_outputs_20260821\_control\run_failures.json'
$secure = Join-Path $scriptRoot 'run_secure.ps1'

if (-not (Test-Path -LiteralPath $failurePath -PathType Leaf)) {
    throw 'No failed-patient ledger exists.'
}
$ids = @(
    Get-Content -LiteralPath $failurePath -Raw |
        ConvertFrom-Json |
        ForEach-Object { $_.patient_id } |
        Where-Object { -not [string]::IsNullOrWhiteSpace($_) } |
        Sort-Object -Unique
)
if ($ids.Count -eq 0) {
    throw 'The failed-patient ledger is empty.'
}

& $secure -Mode run -Group new90 -Workers $Workers -Patient $ids
exit $LASTEXITCODE
