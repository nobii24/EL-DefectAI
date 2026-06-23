@echo off
setlocal
cd /d "%~dp0"

py -3 -m venv venv
if errorlevel 1 (
  echo Python 3 was not found. Install Python 3.10+ first.
  exit /b 1
)

call venv\Scripts\activate.bat
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt

echo.
echo Setup complete.
echo Run the app with:
echo   venv\Scripts\python server.py
echo.
echo Then open:
echo   http://127.0.0.1:5000
