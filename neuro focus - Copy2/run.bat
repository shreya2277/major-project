@echo off
echo Starting Attention Monitor...

:: Activate virtual environment
call venv\Scripts\activate.bat

:: Run the program
python attention_monitor.py

pause 