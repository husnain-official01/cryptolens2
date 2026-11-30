@echo off
cd /d %~dp0
where py >nul 2>nul || (echo Python 3.9+ not found. Install from https://www.python.org/downloads/ and tick "Add to PATH". & pause & exit /b 1)
if not exist .venv\Scripts\python.exe py -3 -m venv .venv
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
pause
