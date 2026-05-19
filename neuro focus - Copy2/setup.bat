@echo off
echo Setting up Attention Monitor Environment...

:: Activate base conda environment
call C:\Users\SHREYA AGGARWAL\anaconda3\Scripts\activate.bat

:: Create new environment
conda create -n attention_monitor python=3.8 -y

:: Activate the new environment
call conda activate attention_monitor

:: Install packages
conda install -c conda-forge opencv numpy scipy tensorflow pyaudio -y
pip install mediapipe==0.10.0 playsound==1.3.0

echo Setup complete! You can now run the program using:
echo python attention_monitor.py

pause 