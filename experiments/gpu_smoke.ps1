# GPU smoke training: 10 min per model on the E01 runs available so far.
# Uses a snapshot index where the last 3 E01 train runs act as validation (smoke only).
$ErrorActionPreference = 'Continue'
Set-Location C:\SourceCodes\crashtral-study
$env:PYTHONUTF8 = '1'; $env:OMP_NUM_THREADS = '2'; $env:MKL_NUM_THREADS = '2'
$py = '.venv\Scripts\python.exe'
$ix = Import-Csv data\index.csv | Where-Object { $_.example -match 'E01' }
$n = $ix.Count
for ($i = 0; $i -lt $n; $i++) { if ($i -ge $n - 3) { $ix[$i].split = 'val' } else { $ix[$i].split = 'train' } }
$ix | Export-Csv data\smoke_index_E01.csv -NoTypeInformation -Encoding utf8
foreach ($m in 'crashtral_s','crashtral_m','meshgraphnet','meshgraphnet_ar','transolver','geotransolver','figconvunet') {
    $free = [int](nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
    if ($free -lt 4608) { "SKIP $m : only $free MiB GPU free"; continue }
    "=== $m start $(Get-Date -Format s) (GPU free $free MiB)"
    & $py -m train.train experiments/configs/specialist.yaml --model $m --example E01 --index data/smoke_index_E01.csv --name "smoke_E01_$m" --device cuda 2>&1 | Select-Object -Last 15
    "=== $m end $(Get-Date -Format s)"
}
