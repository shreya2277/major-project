# PowerShell script to set up and run attention monitor

# Initialize conda for PowerShell
$condaPath = "C:\Users\SHREYA AGGARWAL\anaconda3"
$condaInitScript = "$condaPath\shell\condabin\conda-hook.ps1"

if (Test-Path $condaInitScript) {
    . $condaInitScript
} else {
    Write-Host "Error: Conda initialization script not found at $condaInitScript"
    Write-Host "Please make sure Anaconda is installed correctly"
    exit 1
}

# Initialize conda
conda init powershell

# Create new environment if it doesn't exist
$envExists = conda env list | Select-String "attention_monitor"
if (-not $envExists) {
    Write-Host "Creating new conda environment..."
    conda create -n attention_monitor python=3.8 -y
}

# Activate environment and install packages
Write-Host "Activating environment and installing packages..."
conda activate attention_monitor

# Install required packages
conda install -c conda-forge opencv numpy scipy tensorflow pyaudio -y
pip install mediapipe==0.10.0 playsound==1.3.0

# Run the program
Write-Host "Starting Attention Monitor..."
python attention_monitor.py

# Keep the window open
Read-Host "Press Enter to exit" 