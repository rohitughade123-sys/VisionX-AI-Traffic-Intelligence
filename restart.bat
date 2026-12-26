@echo off
cd /d %~dp0
echo Stopping any running VISION-X API on port 8000...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8000" ^| findstr LISTENING') do taskkill /F /PID %%a >nul 2>&1
echo Starting VISION-X...
set FLAGS_use_mkldnn=0
start "VISION-X API" cmd /k "call .venv\Scripts\activate && cd backend && uvicorn main:app --host 127.0.0.1 --port 8000"
start "VISION-X UI" cmd /k "cd frontend && npm run dev -- --open"
echo.
echo VISION-X started. Frontend: http://localhost:5173  API: http://127.0.0.1:8000
pause
