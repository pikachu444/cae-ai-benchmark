# Start the laptop watcher detached (survives closing this window). Does nothing if it is already running.
$root = 'C:\SourceCodes\crashtral-study'
$pidFile = Join-Path $root 'logs\handoff_watch.pid'
if ((Test-Path $pidFile) -and (Get-Process -Id (Get-Content $pidFile) -ErrorAction SilentlyContinue)) {
    "watcher already running (pid $(Get-Content $pidFile))"; exit 0
}
$env:PYTHONUTF8 = '1'
$p = Start-Process -FilePath (Join-Path $root '.venv\Scripts\python.exe') `
    -ArgumentList '-B', (Join-Path $root 'experiments\laptop\watcher.py') `
    -WorkingDirectory $root -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $root 'logs\handoff_watch.out.log') `
    -RedirectStandardError (Join-Path $root 'logs\handoff_watch.err.log')
"watcher started (pid $($p.Id))"
