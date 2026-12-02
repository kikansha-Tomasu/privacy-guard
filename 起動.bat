@echo off
chcp 65001 >nul
cd /d "%~dp0"

if exist "venv\Scripts\python.exe" goto RUN

echo Creating virtual environment...
py -3.11 -m venv venv
if errorlevel 1 (
    echo Error: Python 3.11 not found. Please install Python 3.11.
    pause
    exit /b 1
)

echo Installing packages...
venv\Scripts\python.exe -m pip install --upgrade pip
venv\Scripts\python.exe -m pip install insightface onnxruntime opencv-python numpy pillow torch torchvision huggingface_hub safetensors transformers timm einops omegaconf
if errorlevel 1 (
    echo Error: Failed to install required packages.
    pause
    exit /b 1
)

:RUN
echo Starting Privacy Guard...
set "PYTHONUTF8=1"
set "PRIVACY_GUARD_FROM_BAT=1"
venv\Scripts\python.exe -m privacy_guard %*

if errorlevel 1 (
    echo Application exited with an error.
    pause
    exit /b 1
)
