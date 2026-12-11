
@echo off
cd /d D:\TruthGuard

call venv\Scripts\activate.bat

echo Starting TruthGuard...
start "" http://127.0.0.1:5000

python app.py

pause
