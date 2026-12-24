# Run an OpenCourant job: starter -> engine -> anim_to_vtk + th_to_csv.
# Usage: .\run_opencourant.ps1 -Deck C:\path\model.k [-Threads 4] [-Sp]
param(
    [Parameter(Mandatory = $true)][string]$Deck,
    [int]$Threads = 4,
    [switch]$Sp,
    [switch]$Json,
    [string]$OcRoot = $env:OPENCOURANT
)
$ErrorActionPreference = 'Stop'
$deckItem = Get-Item -LiteralPath $Deck
$work = $deckItem.DirectoryName
$suffix = if ($Sp) { '_sp' } else { '' }
$exec = Join-Path $OcRoot 'exec'
$env:PYTHONUTF8 = '1'
$python = Join-Path $PSScriptRoot '..\..\.venv\Scripts\python.exe'
$available = & $python -B -c 'import psutil; print(psutil.virtual_memory().available)'
$minFreeGb = if ($env:CRASH_MIN_FREE_GB) { [double]$env:CRASH_MIN_FREE_GB } else { 1.0 }
if ($LASTEXITCODE -ne 0 -or [long]$available -le $minFreeGb * 1GB) {
    throw "RAM check blocked launch: need > $minFreeGb GiB available, measured $available bytes"
}
$env:TEMP = $work
$env:TMP = $work

$env:RAD_CFG_PATH = Join-Path $OcRoot 'hm_cfg_files'
$env:RAD_H3D_PATH = Join-Path $OcRoot 'extlib\h3d\lib\win64'
$env:OMP_NUM_THREADS = "$Threads"
$env:KMP_STACKSIZE = '400m'
$env:PATH = @(
    (Join-Path $OcRoot 'extlib\hm_reader\win64'),
    (Join-Path $OcRoot 'extlib\h3d\lib\win64'),
    (Join-Path $OcRoot 'extlib\intelOneAPI_runtime\win64'),
    $env:PATH) -join ';'

function Convert-AnimationToVtk([string]$name) {
    # Windows PowerShell's native stdout redirection writes UTF-16. Preserve
    # the converter's original ASCII bytes so VTK can read them directly.
    $info = [System.Diagnostics.ProcessStartInfo]::new()
    $info.FileName = Join-Path $exec 'anim_to_vtk_win64.exe'
    $info.Arguments = '"' + $name + '"'
    $info.WorkingDirectory = $work
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $info.RedirectStandardOutput = $true
    $file = [IO.File]::Create((Join-Path $work "$name.vtk"))
    try {
        $proc = [System.Diagnostics.Process]::Start($info)
        $proc.StandardOutput.BaseStream.CopyTo($file)
        $proc.WaitForExit()
        if ($proc.ExitCode -ne 0 -or $file.Length -eq 0) { throw "VTK conversion failed for $name" }
    } finally {
        $file.Dispose()
        if ($proc) { $proc.Dispose() }
    }
}

Push-Location -LiteralPath $work
try {
    $t0 = Get-Date
    & (Join-Path $exec "starter_win64$suffix.exe") -i $deckItem.Name -np 1 -nt $Threads *> starter.log
    if ($LASTEXITCODE -ne 0) { throw "Starter failed ($LASTEXITCODE), see starter.log" }
    $t1 = Get-Date
    $base = [IO.Path]::GetFileNameWithoutExtension($deckItem.Name) -replace '_0000$', ''
    $engineDeck = Get-ChildItem "$base*_0001.rad" | Select-Object -First 1
    if (-not $engineDeck) { throw "starter produced no engine deck (see starter.log)" }
    & (Join-Path $exec "engine_win64$suffix.exe") -i $engineDeck.Name -nt $Threads *> engine.log
    if ($LASTEXITCODE -ne 0) { throw "Engine failed ($LASTEXITCODE), see engine.log" }
    $t2 = Get-Date
    $history = Get-Item -LiteralPath "${base}T01" -ErrorAction SilentlyContinue
    if ($history) {
        & (Join-Path $exec 'th_to_csv_win64.exe') $history.Name *> th_to_csv.log
        if ($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath "$($history.Name).csv")) {
            throw 'History conversion failed, see th_to_csv.log'
        }
    }
    $anims = @(Get-ChildItem "$base*A[0-9][0-9][0-9]*" | Where-Object { $_.Extension -ne '.vtk' })
    foreach ($a in $anims) {
        Convert-AnimationToVtk $a.Name
    }
    $t3 = Get-Date
    $times = [pscustomobject]@{
        starter_s = [math]::Round(($t1 - $t0).TotalSeconds, 1)
        engine_s  = [math]::Round(($t2 - $t1).TotalSeconds, 1)
        vtk_s     = [math]::Round(($t3 - $t2).TotalSeconds, 1)
        total_s   = [math]::Round(($t3 - $t0).TotalSeconds, 1)
        anim_files = $anims.Count
        vtk_files = (Get-ChildItem '*.vtk').Count
    }
    if ($Json) { $times | ConvertTo-Json -Compress } else { $times }
} finally { Pop-Location }
