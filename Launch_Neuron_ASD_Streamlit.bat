@echo off
title Neuron ASD Explorer v1.0 (Streamlit Python Web App)
cd /d "%~dp0"
echo ========================================================================
echo   Neuron ASD Explorer v1.0.0 — Streamlit Python Web App
echo   401-pt Response Grid + Pure-NumPy ComboNet AI + MNE/FOOOF Raw EEG
echo ========================================================================
echo.

python -c "import streamlit" >nul 2>&1
if errorlevel 1 (
    echo [!] Streamlit is not installed in this Python environment yet.
    echo     Installing dependencies from requirements.txt ...
    echo.
    python -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo [ERROR] Could not install dependencies. Please verify Python 3.10+ and internet access.
        pause
        exit /b 1
    )
)

echo [*] Starting local server on http://localhost:8501 ...
echo     Keep this window open while using the app. Press Ctrl+C to stop.
echo.
python -m streamlit run streamlit_app.py --server.port 8501
if errorlevel 1 (
    echo.
    echo [ERROR] Streamlit exited with an error.
    pause
)
