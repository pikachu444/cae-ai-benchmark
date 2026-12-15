# Run an OpenCourant (OpenRadioss-based) job: starter -> engine -> anim_to_vtk.
# Usage: .\run_opencourant.ps1 -Deck C:\path\model.k [-Threads 4] [-Sp]
param(
    [Parameter(Mandatory = $true)][string]$Deck,
    [int]$Threads = 4,
    [switch]$Sp,
    [string]$OcRoot = 'C:\SourceCodes\.tools\opencourant-20261011\win64\OpenCourant'
)
$ErrorActionPreference = 'Stop'
$deckItem = Get-Item $Deck
$work = $deckItem.DirectoryName
$suffix = if ($Sp) { '_sp' } else { '' }
$exec = Join-Path $OcRoot 'exec'

$env:RAD_CFG_PATH = Join-Path $OcRoot 'hm_cfg_files'
$env:RAD_H3D_PATH = Join-Path $OcRoot 'extlib\h3d\lib\win64'
$env:OMP_NUM_THREADS = "$Threads"
$env:KMP_STACKSIZE = '400m'
$env:PATH = @(
    (Join-Path $OcRoot 'extlib\hm_reader\win64'),
    (Join-Path $OcRoot 'extlib\h3d\lib\win64'),
    (Join-Path $OcRoot 'extlib\intelOneAPI_runtime\win64'),
    $env:PATH) -join ';'

Push-Location $work
try {
    $t0 = Get-Date
    & (Join-Path $exec "starter_win64$suffix.exe") -i $deckItem.Name -np 1 -nt $Threads *> starter.log
    $t1 = Get-Date
    $base = [IO.Path]::GetFileNameWithoutExtension($deckItem.Name) -replace '_0000$', ''
    $engineDeck = Get-ChildItem "$base*_0001.rad" | Select-Object -First 1
    if (-not $engineDeck) { throw "starter produced no engine deck (see starter.log)" }
    & (Join-Path $exec "engine_win64$suffix.exe") -i $engineDeck.Name -nt $Threads *> engine.log
    $t2 = Get-Date
    $anims = Get-ChildItem "$base*A[0-9][0-9][0-9]*" | Where-Object { $_.Extension -ne '.vtk' }
    foreach ($a in $anims) {
        & (Join-Path $exec 'anim_to_vtk_win64.exe') $a.Name > "$($a.Name).vtk"
    }
    $t3 = Get-Date
    [pscustomobject]@{
        starter_s = [math]::Round(($t1 - $t0).TotalSeconds, 1)
        engine_s  = [math]::Round(($t2 - $t1).TotalSeconds, 1)
        vtk_s     = [math]::Round(($t3 - $t2).TotalSeconds, 1)
        anim_files = $anims.Count
        vtk_files = (Get-ChildItem '*.vtk').Count
    }
} finally { Pop-Location }
