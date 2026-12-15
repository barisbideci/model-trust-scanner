<#
  Model Trust Scanner -- launcher
  Double-click or run:  .\start-demo.ps1
  Starts the local server and opens the UI in your browser.
  Close this window (or press Ctrl+C) to stop.
#>

$py     = "E:\comp-sec\embedding-backdoor\venv\Scripts\python.exe"
$server = "E:\comp-sec\demo-ui\server.py"
$url     = "http://127.0.0.1:8000"   # not localhost: it tries IPv6 first and the server listens on 127.0.0.1 only

if (-not (Test-Path $py))     { Write-Host "[!] venv Python not found: $py" -ForegroundColor Red; exit 1 }
if (-not (Test-Path $server)) { Write-Host "[!] server.py not found: $server" -ForegroundColor Red; exit 1 }

Write-Host "Starting Model Trust Scanner..." -ForegroundColor Cyan
$proc = Start-Process -FilePath $py -ArgumentList @($server) -PassThru -NoNewWindow

$ready = $false
for ($i = 0; $i -lt 40; $i++) {
    Start-Sleep -Milliseconds 400
    try {
        $r = Invoke-WebRequest -UseBasicParsing "$url/health" -TimeoutSec 2
        if ($r.StatusCode -eq 200) { $ready = $true; break }
    } catch { }
}

if ($ready) {
    Start-Process $url
    Write-Host "Ready -> $url" -ForegroundColor Green
    Write-Host "(close this window or press Ctrl+C to stop)" -ForegroundColor DarkGray
} else {
    Write-Host "[!] Server did not become ready in time." -ForegroundColor Red
}

try { Wait-Process -Id $proc.Id }
finally { if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force } }
