@echo off
echo Setting up Python Virtual Environment for Attention Monitor...

:: Create virtual environment
python -m venv venv

:: Activate virtual environment
call venv\Scripts\activate.bat

:: Upgrade pip
python -m pip install --upgrade pip

:: Install required packages
pip install opencv-python==4.8.0
pip install mediapipe==0.10.0
pip install numpy==1.24.3
pip install PyAudio==0.2.13
pip install playsound==1.3.0
pip install scipy==1.10.1
pip install tensorflow==2.13.0

echo Setup complete! To run the program:
echo 1. Run 'venv\Scripts\activate.bat'
echo 2. Run 'python attention_monitor.py'

pause 