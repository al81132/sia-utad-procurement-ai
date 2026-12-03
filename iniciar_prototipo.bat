@echo off
REM Arranca a API (Terminal 1) e o dashboard Streamlit (Terminal 2) do SIA Procurement AI
cd /d "%~dp0"
if not exist .venv (
  echo Ambiente .venv em falta. Ver README: python -m venv .venv e pip install -r backend\requirements.txt
  pause
  exit /b 1
)
start "SIA - API (FastAPI)" cmd /k "cd /d "%~dp0" && call .venv\Scripts\activate.bat && uvicorn backend.app.main:app --reload"
timeout /t 5 >nul
start "SIA - Dashboard (Streamlit)" cmd /k "cd /d "%~dp0" && call .venv\Scripts\activate.bat && streamlit run frontend/app.py --server.headless true"
