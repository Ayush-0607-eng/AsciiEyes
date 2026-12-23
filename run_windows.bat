@echo off
cd /d "%~dp0"
python -m pip install -r requirements.txt || goto end
python eyes.py
:end
pause
