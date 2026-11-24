@echo off
echo ========================================================
echo Starting Plant Disease AI System (Development Mode)
echo ========================================================

REM Start Backend
start "Plant Disease Backend" cmd /k "cd ..\backend && uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload"

REM Start Frontend
start "Plant Disease Frontend" cmd /k "cd ..\frontend && npm run dev"

echo.
echo Services launched:
echo - Backend API & Docs: http://localhost:8000/docs
echo - Frontend Interface: http://localhost:5173
echo ========================================================
