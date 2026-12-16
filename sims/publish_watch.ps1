# Publish each example to the Drive folder as soon as the batch has nothing left to run for it.
param(
    [string]$Out = 'G:\내 드라이브\crashtral-study\data_v1',
    [string]$Commit = '59140b7',
    [string[]]$Order = @('E01','E05','E06','E07','E02','E03','E04','E08','E09','E10'),
    [int]$EverySec = 600
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$py = Join-Path $root '.venv\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
Set-Location $root
while ($true) {
    $pending = @($Order | Where-Object { -not (Test-Path (Join-Path $Out "DONE_$_")) })
    if ($pending.Count -eq 0) { break }
    foreach ($code in $pending) {
        $last = & $py -B sims\batch.py --dry-run --examples $code | Select-Object -Last 1
        if ($last -match ' 0 to run,') {
            $final = ($pending.Count -eq 1)
            $args_ = @('-B', 'sims\publish_example.py', $Out, $code, '--commit', $Commit)
            if ($final) { $args_ += '--final' }
            "$(Get-Date -Format s) publishing $code (final=$final)"
            & $py @args_
            if ($LASTEXITCODE -ne 0) { throw "publish $code failed" }
        }
    }
    if (@($Order | Where-Object { -not (Test-Path (Join-Path $Out "DONE_$_")) }).Count -eq 0) { break }
    Start-Sleep $EverySec
}
"$(Get-Date -Format s) all examples published"
