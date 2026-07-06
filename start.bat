@echo off
title Rising Waters: Flood Prediction System
color 0B

echo =====================================================================
echo           Rising Waters: Flood Prediction System - Startup
echo =====================================================================
echo.

cd /d "%~dp0"
echo [INFO] Switched to project directory: %CD%
echo.

:: Check for Python virtual environment
if not exist ".venv" (
    echo [INFO] Virtual environment (.venv) not found. Creating it...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment. Ensure Python is installed.
        pause
        exit /b 1
    )
)

:: Activate the virtual environment
echo [INFO] Activating virtual environment...
call .venv\Scripts\activate
if errorlevel 1 (
    echo [ERROR] Failed to activate virtual environment.
    pause
    exit /b 1
)

:: Install dependencies
echo [INFO] Checking / installing dependencies from requirements.txt...
pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Failed to install dependencies.
    pause
    exit /b 1
)

:: Generate dataset if it does not exist
if not exist "dataset\flood_data.csv" (
    echo [INFO] Flood dataset not found. Generating synthetic dataset...
    python dataset\generate_dataset.py
    if errorlevel 1 (
        echo [ERROR] Failed to generate dataset.
        pause
        exit /b 1
    )
)

:: Train the machine learning models if the champion model is missing
if not exist "models\best_model.pkl" (
    echo [INFO] Trained machine learning models not found. Running training pipeline...
    python model_training.py
    if errorlevel 1 (
        echo [ERROR] Failed to train models.
        pause
        exit /b 1
    )
)

:: Launch browser and start the Flask web server
echo.
echo [SUCCESS] System initialized successfully!
echo [INFO] Starting Flask server...
echo [INFO] Automatically opening http://127.0.0.1:5000 in your browser...
echo.

start http://127.0.0.1:5000
python app.py

pause
