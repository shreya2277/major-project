@echo off
echo Starting Attention Monitor Setup...

:: Check if virtual environment exists
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
    call venv\Scripts\activate.bat
    python -m pip install --upgrade pip
    
    echo Installing required packages...
    pip install opencv-python==4.8.0
    pip install mediapipe==0.10.0
    pip install numpy==1.24.3
    pip install PyAudio==0.2.13
    pip install playsound==1.3.0
    pip install scipy==1.10.1
    pip install tensorflow==2.13.0
) else (
    echo Virtual environment already exists, activating...
    call venv\Scripts\activate.bat
)

echo.
echo Starting Attention Monitor...
echo - Press 'q' to quit the program
echo - Make sure your webcam is accessible
echo - Position yourself in front of the camera
echo.

:: Run the program
python attention_monitor.py

:: If program exits, keep window open
pause 