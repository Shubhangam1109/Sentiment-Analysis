@echo off
REM Setup script for SentimentAI Deployment
echo.
echo =============================================
echo  SentimentAI - Production Deployment Setup
echo =============================================
echo.

echo [1/3] Installing required Python packages...
python -m pip install -r requirements.txt -q

echo [2/3] Verifying Flask CORS...
python -m pip install flask-cors -q

echo [3/3] Testing application...
python -m py_compile app.py

if %ERRORLEVEL% EQU 0 (
    echo.
    echo =============================================
    echo  ✅ Setup Complete!
    echo =============================================
    echo.
    echo Frontend: http://localhost:3000
    echo Backend:  http://localhost:5000
    echo.
    echo To start the backend:
    echo   python app.py
    echo.
    echo To deploy:
    echo   1. Read DEPLOYMENT.md for full instructions
    echo   2. Push to GitHub
    echo   3. Connect to Netlify (frontend) and Railway (backend)
    echo.
) else (
    echo.
    echo ❌ Setup failed. Check error messages above.
    echo.
)

pause
