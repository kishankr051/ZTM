# ZTM — keep_warm.ps1
# Pings the Render API every 10 minutes to prevent free tier sleep
# Run: .\keep_warm.ps1

$url = "https://ztm-api-21qy.onrender.com/health"

Write-Host "ZTM keep-warm started. Pinging every 10 minutes. Ctrl+C to stop."

while ($true) {
    try {
        Invoke-WebRequest -Uri $url -UseBasicParsing | Out-Null
        Write-Host "$(Get-Date -Format 'HH:mm:ss') pinged OK"
    } catch {
        Write-Host "$(Get-Date -Format 'HH:mm:ss') ping failed — Render may be waking up"
    }
    Start-Sleep -Seconds 600
}