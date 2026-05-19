@echo off
echo Installing required packages...

:: Create and activate virtual environment
python -m venv venv
call venv\Scripts\activate.bat

:: Upgrade pip
python -m pip install --upgrade pip

:: Install packages in specific order to avoid conflicts
pip install numpy==1.23.5
pip install tensorflow==2.12.0
pip install opencv-python==4.8.0.76
pip install mediapipe==0.10.8
pip install PyAudio==0.2.13
pip install playsound==1.3.0
pip install scipy==1.10.1
pip install pyttsx3==2.90
pip install joblib==1.3.2

echo.
echo Installation complete!
echo To run the program:
echo 1. Run 'venv\Scripts\activate.bat'
echo 2. Run 'python attention_monitor.py'
echo.
pause 

pip show tensorflow 