# Start the laptop watcher detached (survives closing this window). Does nothing if it is already running.
$root = 'C:\SourceCodes\crashtral-study'
$pidFile = Join-Path $root 'logs\handoff_watch.pid'
if ((Test-Path $pidFile) -and (Get-Process -Id (Get-Content $pidFile) -ErrorAction SilentlyContinue)) {
    "watcher already running (pid $(Get-Content $pidFile))"; exit 0
}
# After a reboot, wait up to 5 minutes for Google Drive (G:) to mount.
for ($i = 0; $i -lt 30 -and -not (Test-Path 'G:\'); $i++) { Start-Sleep 10 }
$env:PYTHONUTF8 = '1'
$p = Start-Process -FilePath (Join-Path $root '.venv\Scripts\python.exe') `
    -ArgumentList '-B', (Join-Path $root 'experiments\laptop\watcher.py') `
    -WorkingDirectory $root -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $root 'logs\handoff_watch.out.log') `
    -RedirectStandardError (Join-Path $root 'logs\handoff_watch.err.log')
"watcher started (pid $($p.Id))"
