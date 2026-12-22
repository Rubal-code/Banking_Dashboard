# Start FastAPI backend and Streamlit frontend for Bank Term Deposit ML Platform
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

Write-Host "Starting FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$backendProc = Start-Process -FilePath ".\.venv\Scripts\python.exe" `
    -ArgumentList "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000" `
    -PassThru

Start-Sleep -Seconds 3
Write-Host "Starting Streamlit frontend on http://localhost:8501 ..." -ForegroundColor Green
try {
    & .\.venv\Scripts\python.exe -m streamlit run frontend\app.py --server.port 8501
}
finally {
    if ($backendProc -and -not $backendProc.HasExited) {
        Write-Host "Stopping FastAPI backend..." -ForegroundColor Yellow
        Stop-Process -Id $backendProc.Id -Force
    }
}
