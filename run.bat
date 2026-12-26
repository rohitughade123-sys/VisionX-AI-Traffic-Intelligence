@echo off
cd /d %~dp0
set FLAGS_use_mkldnn=0
start "VISION-X API" cmd /k "call .venv\Scripts\activate && cd backend && uvicorn main:app --host 127.0.0.1 --port 8000"
start "VISION-X UI" cmd /k "cd frontend && npm run dev -- --open"
