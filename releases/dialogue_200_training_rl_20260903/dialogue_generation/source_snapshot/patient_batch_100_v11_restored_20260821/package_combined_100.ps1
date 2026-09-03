$ErrorActionPreference = 'Stop'

$scriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$workspace = [IO.Path]::GetFullPath((Join-Path $scriptRoot '..\..\..\..'))
$group1 = Join-Path $workspace 'work\patient_batch_10_v11_rephrase_group_01_outputs_20260821'
$group2 = Join-Path $workspace 'work\patient_batch_90_v11_rephrase_group_02_outputs_20260821'
$packageName = 'patient_batch_100_v11_rephrased_delivery_20260821'
$deliveryRoot = Join-Path $workspace (Join-Path 'work' $packageName)
$zipPath = "$deliveryRoot.zip"

if ((Test-Path -LiteralPath $deliveryRoot) -or (Test-Path -LiteralPath $zipPath)) {
    throw 'Delivery directory or ZIP already exists; refusing to overwrite it.'
}

$firstRows = @(Get-ChildItem -LiteralPath $group1 -Directory -Filter 'pt_*' | Sort-Object Name)
$newRows = @(Get-ChildItem -LiteralPath $group2 -Directory -Filter 'pt_*' | Sort-Object Name)
if ($firstRows.Count -ne 10 -or $newRows.Count -ne 90) {
    throw "Expected 10 revised and 90 new patient directories; found $($firstRows.Count) and $($newRows.Count)."
}
$overlap = @(Compare-Object $firstRows.Name $newRows.Name -IncludeEqual -ExcludeDifferent)
if ($overlap.Count -ne 0) {
    throw 'The revised-10 and new-90 patient sets overlap.'
}

New-Item -ItemType Directory -Path $deliveryRoot | Out-Null
$manifestPatients = [Collections.Generic.List[object]]::new()
$rootLinks = [Collections.Generic.List[string]]::new()
$totalVisits = 0

foreach ($group in @(
    @{ Name = 'revised_first10_visit1_visit2'; Rows = $firstRows },
    @{ Name = 'new90_complete_multivisit'; Rows = $newRows }
)) {
    foreach ($sourcePatient in $group.Rows) {
        $patientId = $sourcePatient.Name
        $statusPath = Join-Path $sourcePatient.FullName 'longitudinal_status.v11_restored.json'
        if (-not (Test-Path -LiteralPath $statusPath -PathType Leaf)) {
            throw "Missing completed status for $patientId."
        }
        $status = Get-Content -LiteralPath $statusPath -Raw | ConvertFrom-Json
        $visitCount = [int]$status.completed_visit_count
        if ($visitCount -le 0 -or [int]$status.target_visit_count -ne $visitCount) {
            throw "Incomplete patient status for $patientId."
        }

        $patientTarget = Join-Path $deliveryRoot $patientId
        New-Item -ItemType Directory -Path $patientTarget | Out-Null
        $patientIndex = [Collections.Generic.List[string]]::new()
        $patientIndex.Add("# $patientId")
        $patientIndex.Add('')
        $patientIndex.Add("Difficulty: ``$($status.difficulty)``")
        $patientIndex.Add('')

        for ($visitId = 1; $visitId -le $visitCount; $visitId++) {
            $visitSource = Join-Path $sourcePatient.FullName "visit_$visitId"
            $jsonSource = Join-Path $visitSource "visit_$visitId.deep_v10.final.json"
            $markdownSource = Join-Path $visitSource "visit_$visitId.md"
            if (-not (Test-Path -LiteralPath $jsonSource -PathType Leaf) -or
                -not (Test-Path -LiteralPath $markdownSource -PathType Leaf)) {
                throw "Missing finalized Visit $visitId artifact for $patientId."
            }
            Copy-Item -LiteralPath $jsonSource -Destination (Join-Path $patientTarget "visit_$visitId.final.json")
            Copy-Item -LiteralPath $markdownSource -Destination (Join-Path $patientTarget "visit_$visitId.final.md")
            Copy-Item -LiteralPath $markdownSource -Destination (Join-Path $patientTarget "visit_$visitId.md")
            $patientIndex.Add("- [Visit $visitId](visit_$visitId.md)")
        }
        [IO.File]::WriteAllText(
            (Join-Path $patientTarget 'index.md'),
            (($patientIndex -join "`n") + "`n"),
            [Text.UTF8Encoding]::new($false)
        )
        $totalVisits += $visitCount
        $manifestPatients.Add([ordered]@{
            patient_id = $patientId
            difficulty = $status.difficulty
            visit_count = $visitCount
            source_group = $group.Name
        })
        $rootLinks.Add("- [$patientId]($patientId/index.md) - ``$($status.difficulty)`` - $visitCount visits")
    }
}

if ($manifestPatients.Count -ne 100 -or $totalVisits -ne 449) {
    throw "Combined totals are wrong: $($manifestPatients.Count) patients and $totalVisits visits."
}

$manifest = [ordered]@{
    schema_version = 'chatthero.patient_batch100.v11_rephrased.delivery.v1'
    patient_count = 100
    completed_visit_count = 449
    revised_first10_patient_count = 10
    revised_first10_visit_count = 20
    new90_patient_count = 90
    new90_visit_count = 429
    patients = @($manifestPatients | Sort-Object patient_id)
}
$manifest | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $deliveryRoot 'manifest.json') -Encoding utf8

$index = @(
    '# Patient Batch 100 - V11 Rephrased Delivery',
    '',
    'This package combines the revised first 10 patients (Visit 1 and Visit 2) with 90 newly generated complete multi-visit patients.',
    '',
    'Patients: `100`  ',
    'Visits: `449`  ',
    'Revised first group: `10 patients / 20 visits`  ',
    'New group: `90 patients / 429 visits`',
    ''
) + @($rootLinks | Sort-Object)
[IO.File]::WriteAllText(
    (Join-Path $deliveryRoot 'index.md'),
    (($index -join "`n") + "`n"),
    [Text.UTF8Encoding]::new($false)
)

Compress-Archive -LiteralPath $deliveryRoot -DestinationPath $zipPath -CompressionLevel Optimal
[pscustomobject]@{
    delivery_root = $deliveryRoot
    zip_path = $zipPath
    patients = $manifestPatients.Count
    visits = $totalVisits
    files = (Get-ChildItem -LiteralPath $deliveryRoot -Recurse -File).Count
    zip_bytes = (Get-Item -LiteralPath $zipPath).Length
}
